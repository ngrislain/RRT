"""Exercise corpus selection, configuration precedence, and event logging."""

import bz2
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha1, sha256
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch

# TensorBoard does not ship type information for its event reader.
from tensorboard.backend.event_processing import event_accumulator  # type: ignore[import-untyped]

from rrt.cli import main
from rrt.data import _Corpus, load_corpus


def _rrt(cwd: Path, *args: str, **settings: str) -> subprocess.CompletedProcess[str]:
    env = {name: value for name, value in os.environ.items() if not name.startswith("RRT_")}
    result = subprocess.run(
        [sys.executable, "-c", "from rrt.cli import main; raise SystemExit(main())", *args],
        cwd=cwd,
        env={**env, **settings},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return result


class TestCli(unittest.TestCase):
    def test_s12_heldout_metrics_do_not_change_online_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train.txt").write_bytes(b"abcdefghij")
            (root / "val.txt").write_bytes(b"\x01\x03\x07\xff")
            (root / "test.txt").write_bytes(b"\x00\xff\x00\x00")
            (root / "rrt.toml").write_text(
                '[online]\nvalidation_file = "val.txt"\neval_targets = 2\n',
                encoding="utf-8",
            )
            options = (
                "online", "--input", "train.txt", "--width", "3", "--lanes", "2",
                "--block-size", "3", "--device", "cpu", "--backend", "eager",
            )
            _rrt(
                root, *options, "--test-file", "test.txt", "--eval-every", "4",
                "--output", "observed.pt", "--log-dir", "observed",
            )
            (run,) = (root / "observed").iterdir()
            events = event_accumulator.EventAccumulator(str(run)).Reload()
            for name, copy_loss in (("validation", 1), ("test", 8)):
                self.assertEqual([e.step for e in events.Scalars(f"{name}/loss")], [0, 4, 8, 9])
                self.assertEqual([e.value for e in events.Scalars(f"{name}/copy_loss")], [copy_loss] * 4)
                self.assertEqual(len(events.Scalars(f"{name}/coverage")), 4)

            config = root / "no-eval.toml"
            config.write_text("[online]\n", encoding="utf-8")
            _rrt(root, *options, "--config", config.name, "--output", "control.pt")
            observed = torch.load(root / "observed.pt", weights_only=True)
            control = torch.load(root / "control.pt", weights_only=True)
            for name, tensor in control["model"].items():
                torch.testing.assert_close(observed["model"][name], tensor, rtol=0, atol=0)
            for name in ("state", "generator"):
                torch.testing.assert_close(
                    observed["trainer"][name], control["trainer"][name], rtol=0, atol=0,
                )

    def test_s9_resume_preserves_partial_block_rng_and_stream_position(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            corpus.write_bytes(b"abcdefghijklm")
            options = (
                "online", "--input", str(corpus), "--backend", "eager", "--device", "cpu",
                "--width", "3", "--lanes", "2", "--block-size", "3",
                "--learning-rate", "0.01",
                "--checkpoint-every", "2", "--restart-probability", "0:1,3:0.25",
            )
            _rrt(root, *options, "--output", "whole.pt")
            start = root / "prefix.resume.pt"
            _rrt(root, *options, "--max-bytes", "6", "--output", start.name)
            saved = torch.load(start, weights_only=True)
            self.assertEqual(saved["trainer"]["scored"], 5)
            self.assertEqual(saved["trainer"]["block_ticks"], 2)
            self.assertEqual(saved["width"], 3)
            self.assertEqual(saved["stop"], saved["settings"]["stop"])

            # Earlier checkpoints lack top-level metadata and may carry retired settings.
            del saved["width"], saved["stop"]
            saved["settings"].update(history_depth=0, eps_history=0.02)
            torch.save(saved, start)
            starting_bytes = start.read_bytes()
            for output, limit, scored in (("prefix.pt", "0", 12), ("short.pt", "9", 8)):
                with self.subTest(output=output):
                    result = _rrt(
                        root, "online", "--resume", start.name, "--backend", "eager",
                        "--output", output, "--max-bytes", limit,
                    )
                    self.assertEqual(result.stdout.strip(), output)
                    self.assertIn(f"Scored {scored} next bytes", result.stderr)
                    branch = torch.load(root / output, weights_only=True)
                    self.assertEqual(branch["trainer"]["scored"], scored)
                    self.assertEqual(branch["optimizer"]["param_groups"][0]["lr"], 0.01)
                    self.assertNotIn("history_depth", branch["settings"])
                    self.assertNotIn("eps_history", branch["settings"])
                    self.assertEqual(start.read_bytes(), starting_bytes)

            self.assertEqual(
                {path.name for path in root.glob("*.pt")},
                {"whole.pt", start.name, "prefix.pt", "short.pt"},
            )
            whole = torch.load(root / "whole.pt", weights_only=True)["model"]
            continued = torch.load(root / "prefix.pt", weights_only=True)["model"]
            for name, tensor in whole.items():
                torch.testing.assert_close(continued[name], tensor, rtol=0, atol=0)

            args = ["rrt", "online", "--resume", str(start), "--output", str(start)]
            with patch.object(sys, "argv", args), redirect_stderr(StringIO()) as err:
                self.assertEqual(main(), 2)
            self.assertIn("already exists; choose a new --output path", err.getvalue())
            self.assertEqual(start.read_bytes(), starting_bytes)

    def test_s9_readout_only_checkpoint_cannot_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "readout.pt"
            destination = root / "continued.pt"
            torch.save(
                {"format": "rrt-online-v1", "model": {"logits.v": torch.zeros(4, 8)}}, source,
            )
            args = ["rrt", "online", "--resume", str(source), "--output", str(destination)]
            with patch.object(sys, "argv", args), redirect_stderr(StringIO()) as err:
                self.assertEqual(main(), 2)
            self.assertIn("does not contain matrix logits", " ".join(err.getvalue().split()))
            self.assertFalse(destination.exists())

    def test_s8_online_stream_uses_both_schedules_and_scores_the_final_byte(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rrt.toml").write_text(
                '[online]\nmax_updates = "0:0,2:3"\n'
                'restart_probability = "0:1,1:0.5,3:0.125"\n'
                'lanes = 2\nblock_size = 3\nbackend = "eager"\n',
                encoding="utf-8",
            )
            env = {key: value for key, value in os.environ.items() if not key.startswith("RRT_")}
            command = [
                sys.executable, "-c", "from rrt.cli import main; raise SystemExit(main())",
                "--config", "rrt.toml", "--input", "-", "--max-bytes", "5", "--log-every", "1",
            ]
            result = subprocess.run(
                command, cwd=root, env=env, input=b"abcdef", capture_output=True, timeout=30,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertIn(b"Scored 4 next bytes", result.stderr)
            saved = torch.load(root / "output" / "rrt-online.pt", weights_only=True)
            self.assertEqual(saved["optimizer"]["param_groups"][0]["lr"], 0.1)
            (run_dir,) = (root / "output" / "tensorboard").iterdir()
            events = event_accumulator.EventAccumulator(str(run_dir)).Reload()
            self.assertEqual([point.step for point in events.Scalars("online/mean_reward")], [1, 2, 3, 4])
            self.assertEqual([point.value for point in events.Scalars("online/max_updates")], [0, 0, 3, 3])
            self.assertEqual(
                [point.value for point in events.Scalars("online/restart_probability")],
                [1, 0.5, 0.5, 0.125],
            )

    def test_s5_config_precedence_and_tensorboard_scalars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "corpus text.txt").write_text("a café in the rain\n" * 5, encoding="utf-8")
            (root / "rrt.toml").write_text(
                '[train]\ninput = "corpus text.txt"\noutput = "model.pt"\n'
                'steps = 5\nbatch_size = 2\nsequence_length = 4\nbackend = "eager"\n'
                '[monitor]\nlog_dir = "metrics"\nport = 6011\n',
                encoding="utf-8",
            )
            help_text = _rrt(root, "train", "--help", RRT_STEPS="3").stdout
            self.assertIn("usage: rrt", _rrt(root).stdout)
            self.assertIn("[RRT_STEPS]", help_text)
            self.assertIn("(default: 3)", help_text)
            self.assertIn("[rrt.toml]", help_text)
            self.assertIn("Adam learning rate [built-in] (default: 0.1)", help_text)
            self.assertIn("default: 6011", _rrt(root, "monitor", "--help").stdout)
            training = _rrt(root, "train", "--steps", "2", RRT_STEPS="3")
            self.assertEqual(training.stdout.strip(), "model.pt")
            self.assertTrue((root / "model.pt").is_file())
            self.assertIn("corpus text.txt", training.stderr)
            self.assertIn("reward/byte", training.stderr)
            self.assertIn("sequence return", training.stderr)
            self.assertNotIn("\x1b", training.stderr)
            (run_dir,) = (root / "metrics").iterdir()
            events = event_accumulator.EventAccumulator(str(run_dir)).Reload()
            for tag in ("sequence_loss", "timeout_rate", "completed_predictions", "matrix_draws"):
                self.assertEqual([event.step for event in events.Scalars(f"train/{tag}")], [1, 2])
            losses = events.Scalars("train/sequence_loss")
            returns = events.Scalars("train/sequence_return")
            self.assertEqual([event.step for event in returns], [1, 2])
            for loss, sequence_return in zip(losses, returns, strict=True):
                self.assertAlmostEqual(sequence_return.value, 24 - loss.value)
            errors = events.Scalars("train/hamming_bits_per_byte")
            rewards = events.Scalars("train/reward_per_predicted_byte")
            for error, reward in zip(errors, rewards, strict=True):
                self.assertEqual(reward.step, error.step)
                self.assertAlmostEqual(reward.value, 8 - error.value, places=6)

    def test_s5_redirected_input_uses_demo_without_prompting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            training = _rrt(
                Path(tmp), "train", "--steps", "1", "--batch-size", "1", "--backend", "eager"
            )
            self.assertIn("built-in demo", training.stderr)
            self.assertNotIn("Text corpus path", training.stderr)

    def test_s6_data_downloads_utf8_and_reuses_cache(self) -> None:
        french = "Un café à côté.\n".encode()
        archive = BytesIO()
        with ZipFile(archive, "w") as source:
            source.writestr("Wikipedia.en-fr.fr", french)
        raw = archive.getvalue()
        corpus = _Corpus("Wikipedia", "v1.0", sha256(raw).hexdigest(), 0, len(french))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("rrt.data._CORPORA", {"wikipedia-opus": corpus}),
            patch("rrt.data.urlopen", return_value=BytesIO(raw)) as download,
            patch.dict(os.environ, {"RRT_LANGUAGE": "en", "RRT_CORPUS": "wikipedia-opus"}, clear=True),
        ):
            data_dir = Path(tmp) / "data"
            config = Path(tmp) / "rrt.toml"
            config.write_text('[data]\nlanguage = "en"\n', encoding="utf-8")
            args = [
                "rrt", "data", "--language", "fr", "--data-dir", str(data_dir),
                "--config", str(config),
            ]
            path = data_dir / "wikipedia-v1.0-fr.txt"
            for _ in range(2):
                with patch.object(sys, "argv", args), redirect_stdout(StringIO()) as stdout:
                    self.assertEqual(main(), 0)
                    self.assertEqual(stdout.getvalue().strip(), str(path))
                self.assertEqual(path.read_bytes(), french)
            download.assert_called_once_with(corpus.url, timeout=30)

            download.return_value = BytesIO(b"corrupt")
            with patch.object(sys, "argv", [*args, "--refresh"]), redirect_stderr(StringIO()) as err:
                self.assertEqual(main(), 2)
            self.assertIn("SHA-256 mismatch", err.getvalue())
            self.assertEqual(list(data_dir.iterdir()), [path])
            self.assertEqual(path.read_bytes(), french)

            download.return_value = BytesIO(raw)
            stream = BytesIO()
            unused_cache = Path(tmp) / "unused"
            self.assertIsNone(load_corpus("wikipedia-opus", "fr", unused_cache, stream=stream))
            self.assertEqual(stream.getvalue(), french)
            self.assertFalse(unused_cache.exists())

    def test_s6_wikipedia_streams_only_articles_and_checks_complete_download(self) -> None:
        xml = """<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">
            <page><ns>0</ns><revision><text>Un café &amp; [[Paris]]</text></revision></page>
            <page><ns>0</ns><redirect /><revision><text>Skip redirect</text></revision></page>
            <page><ns>1</ns><revision><text>Skip talk page</text></revision></page>
            </mediawiki>"""
        archive = bz2.compress(xml.encode("utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            for checksum in (sha1(archive).hexdigest(), "wrong"):
                files = {
                    "frwiki-20261201-pages-articles.xml.bz2": {"size": len(archive), "sha1": checksum}
                }
                job = {"status": "done", "files": files}
                manifest = json.dumps({"jobs": {"articlesdumprecombine": job}}).encode()
                with patch("rrt.data.urlopen", side_effect=[BytesIO(manifest), BytesIO(archive)]):
                    if checksum == "wrong":
                        with self.assertRaisesRegex(ValueError, "SHA-1 mismatch"):
                            load_corpus("wikipedia", "fr", data_dir)
                        self.assertEqual(list(data_dir.iterdir()), [])
                    else:
                        stream = BytesIO()
                        self.assertIsNone(load_corpus("wikipedia", "fr", data_dir, stream=stream))
                        self.assertEqual(stream.getvalue(), "Un café & [[Paris]]\n\n".encode())
                        self.assertFalse(data_dir.exists())

    def test_s5_training_reads_sequential_batches_from_stdin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            command = [
                sys.executable, "-c", "from rrt.cli import main; raise SystemExit(main())",
                "train", "--input", "-", "--steps", "2", "--batch-size", "1",
                "--sequence-length", "4", "--backend", "eager",
            ]
            env = {name: value for name, value in os.environ.items() if not name.startswith("RRT_")}
            result = subprocess.run(
                command, cwd=tmp, env=env, input=b"abcdefgh", capture_output=True, timeout=30,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertIn(b"stdin stream", result.stderr)
            self.assertTrue((Path(tmp) / "output" / "rrt.pt").is_file())
            short = subprocess.run(
                [*command, "--output", "short.pt"], cwd=tmp, env=env,
                input=b"abcde", capture_output=True, timeout=30, check=False,
            )
            self.assertEqual(short.returncode, 2, short.stderr.decode())
            self.assertIn(b"stdin ended before batch 2/2", short.stderr)
            self.assertFalse((Path(tmp) / "short.pt").exists())

            whole = subprocess.run(
                [
                    *command, "--steps", "1", "--batch-size", "2", "--until-eof",
                    "--output", "whole.pt", "--log-dir", "whole-logs",
                ],
                cwd=tmp, env=env, input=b"abcdefghijklm", capture_output=True, timeout=30,
                check=False,
            )
            self.assertEqual(whole.returncode, 0, whole.stderr.decode())
            self.assertIn(b"Read 13 bytes from stdin.", whole.stderr)
            self.assertTrue((Path(tmp) / "whole.pt").is_file())
            (run_dir,) = (Path(tmp) / "whole-logs").iterdir()
            events = event_accumulator.EventAccumulator(str(run_dir)).Reload()
            self.assertEqual([e.step for e in events.Scalars("train/sequence_return")], [1, 2])
