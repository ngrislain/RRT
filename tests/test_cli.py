"""Exercise corpus selection, configuration precedence, and event logging."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# TensorBoard does not ship type information for its event reader.
from tensorboard.backend.event_processing import event_accumulator  # type: ignore[import-untyped]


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
            self.assertIn("[RRT_STEPS]", help_text)
            self.assertIn("(default: 3)", help_text)
            self.assertIn("[rrt.toml]", help_text)
            self.assertIn("default: 6011", _rrt(root, "monitor", "--help").stdout)
            training = _rrt(root, "train", "--steps", "2", RRT_STEPS="3")
            self.assertEqual(training.stdout.strip(), "model.pt")
            self.assertTrue((root / "model.pt").is_file())
            self.assertIn("corpus text.txt", training.stderr)
            self.assertNotIn("\x1b", training.stderr)
            (run_dir,) = (root / "metrics").iterdir()
            events = event_accumulator.EventAccumulator(str(run_dir)).Reload()
            for tag in ("sequence_loss", "timeout_rate", "completed_predictions", "matrix_draws"):
                self.assertEqual([event.step for event in events.Scalars(f"train/{tag}")], [1, 2])

    def test_s5_redirected_input_uses_demo_without_prompting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            training = _rrt(
                Path(tmp), "train", "--steps", "1", "--batch-size", "1", "--backend", "eager"
            )
            self.assertIn("built-in demo", training.stderr)
            self.assertNotIn("Text corpus path", training.stderr)
