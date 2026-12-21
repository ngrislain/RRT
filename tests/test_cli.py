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
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch

# TensorBoard does not ship type information for its event reader.
from tensorboard.backend.event_processing import event_accumulator  # type: ignore[import-untyped]

from rrt.cli import _training_device, main
from rrt.data import _Corpus, load_corpus

# Run the CLI I/O and checkpoint tests on CPU-only hosts. The production
# device policy is tested separately, and these tests still capture graphs.
_REFERENCE_CLI = """\
from functools import partial
from unittest.mock import patch

import torch

from rrt.cli import main

compile_reference = partial(torch.compile, backend="aot_eager")
with (
    patch("rrt.cli._training_device", return_value=torch.device("cpu")),
    patch("torch.compile", compile_reference),
):
    raise SystemExit(main())
"""


def _rrt(cwd: Path, *args: str, **settings: str) -> subprocess.CompletedProcess[str]:
    env = {name: value for name, value in os.environ.items() if not name.startswith("RRT_")}
    result = subprocess.run(
        [sys.executable, "-c", _REFERENCE_CLI, *args],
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
    def test_s4_auto_selects_a_gpu_and_never_falls_back_to_cpu(self) -> None:
        with patch.dict(os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}):
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.backends.mps.is_available", return_value=True),
            ):
                self.assertEqual(_training_device().type, "cuda")
            with (
                patch("torch.cuda.is_available", return_value=False),
                patch("torch.backends.mps.is_available", return_value=True),
            ):
                self.assertEqual(_training_device().type, "mps")
            with (
                patch("torch.cuda.is_available", return_value=False),
                patch("torch.backends.mps.is_available", return_value=False),
                self.assertRaisesRegex(ValueError, "no supported GPU"),
            ):
                _training_device()
        with (
            patch.dict(os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}),
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps.is_available", return_value=True),
            self.assertRaisesRegex(ValueError, "unset PYTORCH_ENABLE_MPS_FALLBACK"),
        ):
            _training_device()

    def test_s4_cli_rejects_disabling_compilation(self) -> None:
        for name in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "model.pt"
                args = ["rrt", "online", "--non-interactive", "--output", str(output)]
                settings = {"TORCH_COMPILE_DISABLE": "0", "TORCHDYNAMO_DISABLE": "0", name: "1"}
                with (
                    patch.object(sys, "argv", args),
                    patch.dict(os.environ, settings),
                    redirect_stderr(StringIO()) as err,
                ):
                    self.assertEqual(main(), 2)
                self.assertIn(f"unset {name}", " ".join(err.getvalue().split()))
                self.assertFalse(output.exists())

    def test_s5_cli_has_no_alternative_training_modes_or_controls(self) -> None:
        for args, rejected in (
            (["train"], "invalid choice"),
            (["online", "--device", "auto"], "--device"),
            (["online", "--backend", "torch"], "--backend"),
            (["online", "--deadline-grace", "32"], "--deadline-grace"),
        ):
            with (
                self.subTest(args=args),
                patch.object(sys, "argv", ["rrt", *args]),
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit) as error,
            ):
                main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn(rejected, err.getvalue())

    def test_s13_buffered_online_resumes_identically_at_block_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stream.bin").write_bytes(b"aaaaabaaaaabaa")
            options = (
                "online", "--input", "stream.bin", "--width", "2", "--lanes", "4",
                "--block-size", "4", "--max-updates", "2",
            )
            _rrt(root, *options, "--output", "whole.pt")
            _rrt(root, *options, "--output", "prefix.pt", "--max-bytes", "9")
            _rrt(root, "online", "--resume", "prefix.pt", "--output", "resumed.pt")
            prefix = torch.load(root / "prefix.pt", weights_only=True)
            self.assertEqual(prefix["trainer"]["scored"], 8)
            whole = torch.load(root / "whole.pt", weights_only=True)
            resumed = torch.load(root / "resumed.pt", weights_only=True)
            self.assertEqual(resumed["format"], "rrt-online-v2")
            self.assertEqual((whole["trainer"]["scored"], resumed["trainer"]["scored"]), (13, 13))
            torch.testing.assert_close(whole["model"], resumed["model"], rtol=0, atol=0)
            torch.testing.assert_close(whole["optimizer"], resumed["optimizer"], rtol=0, atol=0)
            for name in ("state", "generator", "alive", "feedback_byte", "baseline"):
                torch.testing.assert_close(whole["trainer"][name], resumed["trainer"][name], rtol=0, atol=0)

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
                "--block-size", "3",
            )
            _rrt(
                root, *options, "--test-file", "test.txt", "--eval-every", "4",
                "--output", "observed.pt", "--log-dir", "observed",
            )
            (run,) = (root / "observed").iterdir()
            events = event_accumulator.EventAccumulator(str(run)).Reload()
            for name, copy_loss in (("validation", 1), ("test", 8)):
                self.assertEqual([e.step for e in events.Scalars(f"{name}/loss")], [0, 6, 9])
                self.assertEqual([e.value for e in events.Scalars(f"{name}/copy_loss")], [copy_loss] * 3)
                self.assertEqual(len(events.Scalars(f"{name}/coverage")), 3)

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

    def test_s9_legacy_resume_keeps_stream_position_and_reports_pending_credit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            corpus.write_bytes(b"abcdefghijklm")
            options = (
                "online", "--input", str(corpus),
                "--width", "3", "--lanes", "2", "--block-size", "3",
                "--learning-rate", "0.01",
                "--checkpoint-every", "2", "--restart-probability", "0:1,3:0.25",
            )
            start = root / "prefix.resume.pt"
            _rrt(root, *options, "--max-bytes", "6", "--output", start.name)
            saved = torch.load(start, weights_only=True)
            self.assertEqual(saved["trainer"]["scored"], 5)
            self.assertEqual(saved["width"], 3)
            self.assertEqual(saved["stop"], saved["settings"]["stop"])

            # A legacy snapshot may carry pending credit and retired settings.
            del saved["width"], saved["stop"]
            saved["format"] = "rrt-online-v1"
            saved["settings"].update(deadline_grace=-1, history_depth=0, eps_history=0.02)
            saved["trainer"]["block_ticks"] = 2
            torch.save(saved, start)
            starting_bytes = start.read_bytes()
            result = _rrt(
                root, "online", "--resume", start.name,
                "--output", "resumed.pt", "--max-bytes", "9",
            )
            self.assertEqual(result.stdout.strip(), "resumed.pt")
            self.assertIn("2 bytes of pending legacy credit", " ".join(result.stderr.split()))
            self.assertIn("Scored 8 next bytes", result.stderr)
            branch = torch.load(root / "resumed.pt", weights_only=True)
            self.assertEqual(branch["trainer"]["scored"], 8)
            self.assertEqual(branch["last_byte"], ord("i"))
            self.assertEqual(branch["optimizer"]["param_groups"][0]["lr"], 0.01)
            self.assertNotIn("block_ticks", branch["trainer"])
            for key in ("deadline_grace", "history_depth", "eps_history"):
                self.assertNotIn(key, branch["settings"])
            self.assertEqual(start.read_bytes(), starting_bytes)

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
                'width = 2\nlanes = 2\nblock_size = 3\n',
                encoding="utf-8",
            )
            env = {key: value for key, value in os.environ.items() if not key.startswith("RRT_")}
            command = [
                sys.executable, "-c", _REFERENCE_CLI,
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
            self.assertEqual([point.step for point in events.Scalars("online/matrix_rounds_per_block")], [3, 4])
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
                '[online]\ninput = "corpus text.txt"\noutput = "model.pt"\n'
                'max_bytes = 12\nwidth = 2\nlanes = 2\nblock_size = 3\n'
                '[monitor]\nlog_dir = "metrics"\nport = 6011\n',
                encoding="utf-8",
            )
            help_text = _rrt(root, "online", "--help", RRT_MAX_BYTES="10").stdout
            self.assertIn("usage: rrt", _rrt(root).stdout)
            self.assertIn("[RRT_MAX_BYTES]", help_text)
            self.assertIn("(default: 10)", help_text)
            self.assertIn("32 matrix rounds", " ".join(help_text.split()))
            self.assertIn("[rrt.toml]", help_text)
            self.assertIn("Adam learning rate [built-in] (default: 0.1)", help_text)
            self.assertIn("default: 6011", _rrt(root, "monitor", "--help").stdout)
            training = _rrt(root, "online", "--max-bytes", "8", "--log-every", "3", RRT_MAX_BYTES="10")
            self.assertEqual(training.stdout.strip(), "model.pt")
            self.assertTrue((root / "model.pt").is_file())
            self.assertIn("corpus text.txt", training.stderr)
            self.assertIn("Scored 7 next bytes", training.stderr)
            self.assertNotIn("\x1b", training.stderr)
            (run_dir,) = (root / "metrics").iterdir()
            events = event_accumulator.EventAccumulator(str(run_dir)).Reload()
            for tag in ("mean_reward", "timeout_rate", "stop_rate", "matrix_draws"):
                self.assertEqual([event.step for event in events.Scalars(f"online/{tag}")], [1, 3, 6, 7])

    def test_s5_redirected_input_uses_demo_without_prompting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            training = _rrt(
                Path(tmp), "online", "--max-bytes", "2", "--width", "2", "--lanes", "1",
            )
            self.assertIn("built-in demo", training.stderr)
            self.assertNotIn("Text corpus path", training.stderr)

    def test_s6_cyclic_corpus_streams_and_caches_the_same_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("rrt.data.urlopen") as download:
            data_dir = Path(tmp) / "data"
            args = ["rrt", "data", "--corpus", "cyclic", "--data-dir", str(data_dir)]
            raw = BytesIO()
            with (
                TextIOWrapper(raw, encoding="utf-8") as text,
                redirect_stdout(text),
                patch.object(sys, "argv", [*args, "--no-cache", "--language", "fr"]),
            ):
                self.assertEqual(main(), 0)
                contents = raw.getvalue()
            self.assertFalse(data_dir.exists())

            path = data_dir / "cyclic-v1.txt"
            for _ in range(2):
                with patch.object(sys, "argv", args), redirect_stdout(StringIO()) as stdout:
                    self.assertEqual(main(), 0)
                self.assertEqual(stdout.getvalue().strip(), str(path))
                self.assertEqual(path.read_bytes(), contents)
            download.assert_not_called()

            rows = contents.split(b"\n")
            self.assertEqual(rows.pop(), b"")
            self.assertEqual(len(rows), 1024)
            patterns = (b"ab", b"abc", b"aabb", b"aaaaab")
            for index, row in enumerate(rows):
                pattern = patterns[index % len(patterns)]
                phase = (index // len(patterns)) % len(pattern)
                repeated = pattern * (72 // len(pattern) + 1)
                self.assertEqual(row, repeated[phase:phase + 72])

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
