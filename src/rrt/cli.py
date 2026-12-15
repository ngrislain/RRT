"""Fetch corpora, configure training, and monitor its metrics from one command."""

from __future__ import annotations

import argparse
import math
import mmap
import os
import shlex
import signal
import sys
import tempfile
import tomllib
from contextlib import AbstractContextManager, nullcontext
from importlib.resources import files
from io import BytesIO
from itertools import count
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, BinaryIO, NoReturn, TextIO

from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
)
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from .data import load_corpus

if TYPE_CHECKING:
    import torch
    from torch.utils.tensorboard import SummaryWriter

    from .online import OnlineReport, OnlineTrainer
    from .training import RRT


def _epsilon(value: str) -> float | None:
    return None if value == "auto" else float(value)


_MODEL_OPTIONS = (
    ("input", Path, "Corpus file or - for stdin; otherwise prompt or use the demo"),
    ("width", int, "Number of bytes in the model state"),
    ("stop", int, "Designated stop byte"),
    ("eps_s0", _epsilon, "Initial bit flip probability for S0; auto is 0.1/(8*width)"),
    ("eps_a", _epsilon, "Initial bit flip probability for A; auto is min(0.01, 1/(8*width^2))"),
    ("eps_b", _epsilon, "Initial bit flip probability for b; auto is 0.1/(8*width)"),
    ("eps_c", _epsilon, "Initial bit flip probability for c; auto is 0.1/(8*width)"),
    ("eps_u", _epsilon, "Initial bit flip probability for u; auto is 0.01/(8*width)"),
    ("eps_v", _epsilon, "Initial bit flip probability for v; auto is 0.1/(8*width)"),
    ("learning_rate", float, "Adam learning rate"),
    ("timeout_penalty", float, "Extra cost of timing out beyond the missed-byte cost"),
    ("feedback", str, "Reward source: none or hamming"),
    ("seed", int, "Random seed"),
    ("device", str, "Training device: auto (CUDA or CPU), cpu, cuda, or mps (Apple GPU)"),
    ("output", Path, "Destination for the new checkpoint"),
)
_TRAIN_OPTIONS = (
    *_MODEL_OPTIONS,
    ("backend", str, "PyTorch execution mode: torch (compiled) or eager"),
    ("steps", int, "Number of optimizer updates"),
    ("batch_size", int, "Number of independently sampled windows per update"),
    ("sequence_length", int, "Bytes per window, including the last target byte"),
    ("max_updates", int, "Maximum matrix draws per input byte"),
)
_ONLINE_OPTIONS = (
    *_MODEL_OPTIONS,
    ("backend", str, "Execution mode: torch (compiled) or eager"),
    ("lanes", int, "Number of independent lanes observing the same byte stream"),
    ("block_size", int, "Scored bytes per optimizer update"),
    ("max_updates", str, "Per-lane matrix cap: scalar or milestones like 0:4,1000:8"),
    ("restart_probability", str, "Independent reboot rate: scalar or 0:0.125,1000:0.015625"),
    ("discount", float, "Per-byte reward discount within a credit segment"),
    ("baseline_decay", float, "Decay of each lane's past-reward baseline"),
    ("max_bytes", int, "Stop after this many input bytes, or 0 for EOF"),
    ("log_every", int, "Scored bytes between monitoring samples"),
    ("checkpoint_every", int, "Scored bytes between resume snapshots; 0 saves only at exit"),
    ("resume", Path, "Read-only online checkpoint to continue from"),
    ("validation_file", Path, "Held-out validation byte file"),
    ("test_file", Path, "Held-out test byte file"),
    ("eval_every", int, "Scored bytes between held-out evaluations; 0 evaluates at start and end only"),
    ("eval_targets", int, "Maximum next-byte targets to score per held-out file"),
)
_RESUME_SETTINGS = (
    "width", "stop", "learning_rate", "timeout_penalty", "feedback", "seed", "lanes",
    "block_size", "max_updates", "restart_probability", "discount", "baseline_decay",
)
_LOG_DIR = ("log_dir", Path, "TensorBoard directory containing all runs")
_MONITOR_OPTIONS = (_LOG_DIR, ("port", int, "Local TensorBoard port"))
_DATA_OPTIONS = (
    ("corpus", str, "Corpus: wikipedia (full dump), wikipedia-opus, or tatoeba"),
    ("language", str, "Corpus language: en (English) or fr (French)"),
    ("data_dir", Path, "Directory for cached UTF-8 files"),
    ("snapshot", str, "Wikimedia dump date (YYYYMMDD) for full Wikipedia"),
)


def _color_terminal(stream: TextIO) -> bool:
    return (
        stream.isatty() and "NO_COLOR" not in os.environ
        and os.environ.get("TERM") not in ("dumb", "unknown")
    )


class _ArgumentParser(argparse.ArgumentParser):
    def format_help(self) -> str:
        help_text = super().format_help()
        if not _color_terminal(sys.stdout):
            return help_text
        text = Text(help_text)
        text.highlight_regex(r"(?m)^[^\s].*:$", "bold cyan")
        text.highlight_regex(r"(?<![\w-])--[\w-]+", "bold green")
        console = Console()
        with console.capture() as capture:
            console.print(text, end="", soft_wrap=True)
        return capture.get()


def _config_option() -> _ArgumentParser:
    parser = _ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--config", type=Path, default=argparse.SUPPRESS,
        help="TOML config path (default: RRT_CONFIG or ./rrt.toml)",
    )
    return parser


def _read_config(path_option: Path | None) -> tuple[Path, dict[str, dict[str, object]]]:
    specified = path_option or os.environ.get("RRT_CONFIG")
    path = Path(specified or "rrt.toml").expanduser()
    try:
        with path.open("rb") as file:
            settings = tomllib.load(file)
    except FileNotFoundError:
        if specified is not None:
            raise ValueError(f"config file not found: {path}") from None
        return path, {}
    allowed = {
        "train": {name for name, _, _ in _TRAIN_OPTIONS},
        "online": {name for name, _, _ in _ONLINE_OPTIONS},
        "monitor": {name for name, _, _ in _MONITOR_OPTIONS},
        "data": {name for name, _, _ in _DATA_OPTIONS},
    }
    config: dict[str, dict[str, object]] = {}
    for section, values in settings.items():
        if section not in allowed or not isinstance(values, dict):
            raise ValueError(f"{path}: expected [train], [online], [monitor], or [data], got {section!r}")
        for key, value in values.items():
            if key not in allowed[section]:
                raise ValueError(f"{path}: unknown setting {section}.{key}")
            if type(value) not in (str, int, float):
                raise ValueError(f"{path}: {section}.{key} must be a string or number")
        config[section] = values
    return path, config


def _parser(config_path: Path, config: dict[str, dict[str, object]]) -> argparse.ArgumentParser:
    common = _config_option()
    parser = _ArgumentParser(
        prog="rrt",
        allow_abbrev=False,
        parents=[common],
        description="Fetch text corpora, train a byte predictor, and inspect its learning curves.",
        epilog=(
            "Online training is the default with training flags: 'uv run rrt --input corpus.txt'. "
            "Settings: flags > RRT_* environment > rrt.toml > built-in defaults."
        ),
    )
    commands = parser.add_subparsers(dest="command")
    train = commands.add_parser(
        "train",
        allow_abbrev=False,
        parents=[common],
        help="Train on a text corpus and log metrics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Example: uv run rrt train --input corpus.txt --output output/model.pt",
    )
    train.add_argument(
        "--non-interactive", action="store_true", help="Never prompt for a corpus"
    )
    train.add_argument(
        "--until-eof", action="store_true",
        help="With --input -, train until the stream ends instead of using --steps",
    )
    online = commands.add_parser(
        "online",
        allow_abbrev=False,
        parents=[common],
        help="Predict and train continuously on a byte stream",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Example: uv run rrt online --input corpus.txt --max-updates 0:4,1000:8",
    )
    online.add_argument("--non-interactive", action="store_true", help="Never prompt for a corpus")
    monitor = commands.add_parser(
        "monitor",
        allow_abbrev=False,
        parents=[common],
        help="Serve the TensorBoard dashboard on localhost",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Example: uv run rrt monitor --log-dir output/tensorboard --port 6006",
    )
    data = commands.add_parser(
        "data",
        allow_abbrev=False,
        parents=[common],
        help="Fetch a standard English or French UTF-8 corpus",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Example: uv run rrt data --corpus wikipedia --language fr",
    )
    cache_mode = data.add_mutually_exclusive_group()
    cache_mode.add_argument("--refresh", action="store_true", help="Download and replace the cache file")
    cache_mode.add_argument(
        "--no-cache", action="store_true", help="Write raw UTF-8 to stdout without using the cache",
    )
    with files("rrt").joinpath("defaults.toml").open("rb") as file:
        built_in = tomllib.load(file)
    for command, section, options in (
        (train, "train", _TRAIN_OPTIONS),
        (train, "monitor", (_LOG_DIR,)),
        (online, "online", _ONLINE_OPTIONS),
        (online, "monitor", (_LOG_DIR,)),
        (monitor, "monitor", _MONITOR_OPTIONS),
        (data, "data", _DATA_OPTIONS),
    ):
        local = config.get(section, {})
        for name, convert, help_text in options:
            env_name = f"RRT_{name.upper()}"
            default = os.environ.get(env_name)
            if default is not None:
                source = env_name
            elif name in local:
                default = str(local[name])
                source = str(config_path)
            else:
                value = built_in[section].get(name)
                if value is None and section == "online":
                    value = built_in["train"].get(name)
                default = str(value) if value is not None else None
                source = "built-in" if default is not None else "no default"
            # Argparse help interpolates percent signs.
            source_label = source.replace("%", "%%")
            command.add_argument(
                f"--{name.replace('_', '-')}",
                type=convert,
                default=default,
                help=f"{help_text} [{source_label}]",
            )
    return parser


def _training_device(requested: str) -> torch.device:
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu or a CUDA workspace")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable; use --device cpu or a compatible Mac")
    if requested not in ("cpu", "cuda", "mps"):
        raise ValueError("device must be auto, cpu, cuda, or mps")
    return torch.device(requested)


def _save(model: RRT, destination: Path) -> None:
    import torch

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent) as temporary:
        torch.save(
            {"width": model.width, "stop": model.stop, "model": model.state_dict()},
            temporary,
        )
        temporary.flush()
        os.link(temporary.name, destination)


def _corpus_path(args: argparse.Namespace, console: Console) -> Path | None:
    if args.input is not None:
        return Path(args.input).expanduser()
    if args.non_interactive or not (sys.stdin.isatty() and sys.stderr.isatty()):
        return None
    choice = Prompt.ask("Corpus", choices=["file", "demo"], default="file", console=console)
    if choice == "demo":
        return None
    path = Prompt.ask("Text corpus path", console=console).strip()
    if not path:
        raise ValueError("enter a corpus path, or select demo to use the example corpus")
    return Path(path).expanduser()


def _corpus_bytes(path: Path | None, sequence_length: int) -> torch.Tensor:
    import torch

    if path is None:
        buffer = bytearray((1, 2, 3, 4)) * 4096
        if len(buffer) >= sequence_length:
            return torch.frombuffer(buffer, dtype=torch.uint8)
    else:
        with path.open("rb") as file:
            if os.fstat(file.fileno()).st_size >= sequence_length:
                # PyTorch retains the mapping and needs a writable buffer. Private
                # access keeps any tensor writes from changing the corpus file.
                mapped = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY)
                return torch.frombuffer(mapped, dtype=torch.uint8)
    raise ValueError("the byte corpus must contain at least --sequence-length bytes")


def _validate_training_options(args: argparse.Namespace) -> None:
    if not 0 <= args.seed < 1 << 63:
        raise ValueError("seed must be between 0 and 2^63−1")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning rate must be finite and positive")
    if args.feedback not in ("none", "hamming"):
        raise ValueError("feedback must be none or hamming")
    if not math.isfinite(args.timeout_penalty) or args.timeout_penalty <= 0:
        raise ValueError("timeout penalty must be finite and positive")


def _training_model(
    args: argparse.Namespace,
) -> tuple[RRT, torch.optim.Optimizer, torch.Generator, str]:
    import torch

    from .training import RRT

    _validate_training_options(args)
    if args.backend not in ("auto", "torch", "eager"):
        raise ValueError("backend must be torch (compiled) or eager")
    device = _training_device(args.device)
    model = RRT(
        args.width, stop=args.stop, eps_s0=args.eps_s0, eps_a=args.eps_a,
        eps_b=args.eps_b, eps_c=args.eps_c, eps_u=args.eps_u, eps_v=args.eps_v,
    ).to(device)
    execution = "compiled Torch" if args.backend != "eager" else "eager Torch"
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rng = torch.Generator(device=device).manual_seed(args.seed ^ 0x525254)
    return model, optimizer, rng, f"{execution} ({device})"


def _checkpoint_path(path: Path) -> Path:
    destination = path.expanduser()
    if destination.exists():
        raise ValueError(f"{destination} already exists; choose a new --output path")
    return destination


def _announce_run(
    args: argparse.Namespace, console: Console, corpus: str, execution: str,
    destination: Path, *, colorful: bool,
) -> Path:
    log_root: Path = args.log_dir.expanduser().resolve()
    log_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=log_root))
    if colorful:
        plan = Table.grid(padding=(0, 2))
        plan.add_column(style="bold cyan")
        for label, value in (
            ("Corpus", corpus),
            ("Backend", execution),
            ("Checkpoint", str(destination)),
            ("TensorBoard run", str(run_dir)),
        ):
            plan.add_row(label, Text(value))
        console.print(Panel(plan, title="RRT training", border_style="cyan"))
    else:
        print(f"Training on {corpus} with {execution}", file=sys.stderr)
        print(f"TensorBoard run: {run_dir}", file=sys.stderr)
    monitor_args = ["uv", "run", "rrt", "monitor", "--log-dir", str(log_root)]
    if hasattr(args, "config"):
        monitor_args.extend(["--config", str(args.config)])
    console.print(Text(f"Monitor: {shlex.join(monitor_args)}"), soft_wrap=True)
    return run_dir


def _progress(console: Console, *, colorful: bool) -> Progress:
    return Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("[cyan]{task.fields[metrics]}"),
        TimeRemainingColumn(),
        console=console,
        disable=not colorful,
    )


def _train(args: argparse.Namespace, console: Console, *, colorful: bool) -> None:
    import torch
    from torch.utils.tensorboard import SummaryWriter

    from .training import train_batch

    if (not args.until_eof and args.steps < 1) or args.batch_size < 1 or args.sequence_length < 2:
        raise ValueError("steps and batch size must be positive; sequence length must be at least 2")
    if args.max_updates < 0:
        raise ValueError("max updates must be nonnegative")
    destination = _checkpoint_path(args.output)
    input_path = _corpus_path(args, console)
    streaming = input_path == Path("-")
    if args.until_eof and not streaming:
        raise ValueError("--until-eof requires --input -")
    if streaming and sys.stdin.isatty():
        raise ValueError("--input - requires corpus bytes on stdin")
    corpus = None if streaming else _corpus_bytes(input_path, args.sequence_length)
    corpus_size = corpus.numel() if corpus is not None else 0
    window = torch.arange(args.sequence_length)
    model, optimizer, rollout_rng, execution = _training_model(args)
    if args.backend != "eager":
        model.compile(fullgraph=True)
    device = model.bit_weights.device
    data_rng = torch.Generator(device="cpu").manual_seed(args.seed)
    corpus_label = str(input_path) if input_path is not None else "built-in demo"
    description = "stdin stream" if streaming else f"{corpus_label} ({corpus_size:,} bytes)"
    run_dir = _announce_run(args, console, description, execution, destination, colorful=colorful)
    bytes_read = 0
    total_steps = None if args.until_eof else args.steps
    with (
        SummaryWriter(log_dir=str(run_dir), flush_secs=2) as writer,
        _progress(console, colorful=colorful) as progress,
    ):
        task = progress.add_task("Training", total=total_steps, metrics="starting")
        batch_bytes = args.batch_size * args.sequence_length
        steps = count(1) if total_steps is None else range(1, total_steps + 1)
        for step in steps:
            if corpus is None:
                raw = bytearray(sys.stdin.buffer.read(batch_bytes))
                bytes_read += len(raw)
                if total_steps is None:
                    windows, trailing = divmod(len(raw), args.sequence_length)
                    if windows == 0:
                        if step == 1:
                            raise ValueError("stdin must contain at least --sequence-length bytes")
                        progress.update(task, total=step - 1)
                        break
                    if trailing:
                        del raw[-trailing:]
                elif len(raw) != batch_bytes:
                    raise ValueError(
                        f"stdin ended before batch {step}/{total_steps}; "
                        "provide more data or lower --steps, --batch-size, or --sequence-length"
                    )
                batch = torch.frombuffer(raw, dtype=torch.uint8).reshape(-1, args.sequence_length)
            else:
                offsets = torch.randint(
                    corpus_size - args.sequence_length + 1, (args.batch_size, 1), generator=data_rng
                )
                batch = corpus[offsets + window]
            estimate = train_batch(
                model,
                optimizer,
                batch.to(device),
                max_updates=args.max_updates,
                generator=rollout_rng,
                feedback=args.feedback == "hamming",
                timeout_penalty=args.timeout_penalty,
            )
            sequence_return = 8 * (args.sequence_length - 1) - estimate.loss
            writer.add_scalar("train/sequence_loss", estimate.loss, step)
            writer.add_scalar("train/sequence_return", sequence_return, step)
            writer.add_scalar("train/timeout_rate", estimate.timeouts / len(batch), step)
            writer.add_scalar("train/completed_predictions", estimate.predictions, step)
            writer.add_scalar("train/matrix_draws", estimate.matrix_draws, step)
            reward_label = "n/a"
            if estimate.mean_hamming is not None:
                reward = 8 - estimate.mean_hamming
                reward_label = f"{reward:.3f}/8"
                writer.add_scalar("train/hamming_bits_per_byte", estimate.mean_hamming, step)
                writer.add_scalar("train/reward_per_predicted_byte", reward, step)
            metrics = (
                f"reward/byte {reward_label}  sequence return {sequence_return:.3f}  "
                f"timeouts {estimate.timeouts}/{len(batch)}"
            )
            if streaming:
                metrics += f"  bytes read {bytes_read:,}"
            progress.update(task, completed=step, metrics=metrics)
            if not colorful and (step == 1 or step % 10 == 0 or step == total_steps):
                step_label = str(step) if total_steps is None else f"{step}/{total_steps}"
                print(f"step {step_label}  {metrics}", file=sys.stderr)
    if streaming:
        console.print(f"Read {bytes_read:,} bytes from stdin.", soft_wrap=True)
    _save(model, destination)
    console.print(Text("Checkpoint saved.", style="bold green" if colorful else ""))
    print(destination)


def _log_online(writer: SummaryWriter, report: OnlineReport, lanes: int) -> str:
    step = report.step
    writer.add_scalar("online/mean_reward", report.mean_reward, step)
    writer.add_scalar("online/stop_rate", report.stopped / lanes, step)
    writer.add_scalar("online/timeout_rate", report.timeouts / lanes, step)
    writer.add_scalar("online/idle_rate", (lanes - report.stopped - report.timeouts) / lanes, step)
    writer.add_scalar("online/matrix_draws", report.matrix_draws, step)
    writer.add_scalar("online/reboots", report.reboots, step)
    writer.add_scalar("online/max_updates", report.max_updates, step)
    writer.add_scalar("online/restart_probability", report.restart_probability, step)
    if report.mean_hamming is not None:
        writer.add_scalar("online/hamming_bits_per_byte", report.mean_hamming, step)
    if report.ensemble_hamming is not None:
        writer.add_scalar("online/ensemble_hamming_bits", report.ensemble_hamming, step)
    return (
        f"reward {report.mean_reward:.2f}  stopped {report.stopped}/{lanes}  "
        f"K {report.max_updates}  restart {report.restart_probability:g}"
    )


def _heldout_bytes(args: argparse.Namespace, input_path: Path | None) -> dict[str, bytes]:
    paths = [input_path] if input_path is not None and input_path != Path("-") else []
    splits = {}
    for name, source in (("validation", args.validation_file), ("test", args.test_file)):
        if source is None:
            continue
        path = source.expanduser()
        if not path.is_file():
            raise ValueError(f"--{name}-file must be a regular file: {path}")
        if any(path.samefile(other) for other in paths):
            raise ValueError(f"--{name}-file must differ from the training and other held-out files")
        with path.open("rb") as stream:
            data = stream.read(args.eval_targets + 1)
        if len(data) < 2:
            raise ValueError(f"--{name}-file must contain at least two bytes: {path}")
        paths.append(path)
        splits[name] = data
    return splits


def _log_heldout(
    writer: SummaryWriter, console: Console, trainer: OnlineTrainer,
    splits: dict[str, bytes], step: int, seed: int,
) -> None:
    for name, data in splits.items():
        report = trainer.evaluate(data, seed=seed)
        writer.add_scalar(f"{name}/loss", report.loss, step)
        writer.add_scalar(f"{name}/coverage", report.coverage, step)
        writer.add_scalar(f"{name}/copy_loss", report.copy_loss, step)
        console.print(Text(
            f"byte {step:,}  {name} loss {report.loss:.4f} bits/byte  "
            f"copy {report.copy_loss:.4f}  coverage {report.coverage:.1%}  "
            f"({report.targets:,} targets)"
        ))


class _OnlineInterrupt:
    requested = False
    can_interrupt = False

    def handle(self, _signum: int, _frame: FrameType | None) -> None:
        self.requested = True
        if self.can_interrupt:
            raise KeyboardInterrupt


def _resume_cursor(stream: BinaryIO, consumed: int, last_byte: int) -> None:
    if stream.seekable():
        stream.seek(consumed - 1)
        tail = stream.read(1)
    else:
        remaining = consumed
        tail = b""
        while remaining:
            chunk = stream.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError("stdin ended before the saved input position; replay from byte zero")
            remaining -= len(chunk)
            tail = chunk[-1:]
    if tail != bytes((last_byte,)):
        raise ValueError("the input does not match the checkpoint at its saved byte position")


def _online(args: argparse.Namespace, console: Console, *, colorful: bool) -> None:
    from torch.utils.tensorboard import SummaryWriter

    from .checkpoint import (
        OnlineCheckpoint,
        load_online_checkpoint,
        save_online_checkpoint,
    )
    from .online import OnlineTrainer, parse_schedule

    if args.max_bytes < 0 or args.max_bytes == 1 or args.log_every < 1 or args.checkpoint_every < 0:
        raise ValueError(
            "max bytes must be 0 or at least 2; log every positive; checkpoint every nonnegative"
        )
    if args.eval_every < 0 or args.eval_targets < 1:
        raise ValueError("eval every must be nonnegative and eval targets must be positive")
    destination = _checkpoint_path(args.output)
    saved = load_online_checkpoint(args.resume.expanduser()) if args.resume is not None else None
    if saved is not None:
        for name in _RESUME_SETTINGS:
            if name in saved["settings"]:
                setattr(args, name, saved["settings"][name])
        if args.device not in ("auto", saved["device"]):
            raise ValueError(f"resume requires the original training device: {saved['device']}")
        args.device = saved["device"]
        if args.input is None and saved["source"] is not None:
            args.input = Path(saved["source"])
    try:
        caps = parse_schedule(args.max_updates, int)
    except ValueError as exc:
        raise ValueError(f"--max-updates: {exc}") from exc
    try:
        rates = parse_schedule(args.restart_probability, float)
    except ValueError as exc:
        raise ValueError(f"--restart-probability: {exc}") from exc
    input_path = None if saved is not None and args.input is None else _corpus_path(args, console)
    streaming = input_path == Path("-")
    if streaming and sys.stdin.isatty():
        raise ValueError("--input - requires corpus bytes on stdin")
    heldout = _heldout_bytes(args, input_path)
    model, optimizer, rng, execution = _training_model(args)
    trainer = OnlineTrainer(
        model, optimizer, generator=rng, lanes=args.lanes, block_size=args.block_size,
        max_updates=caps, restart_probability=rates, discount=args.discount,
        baseline_decay=args.baseline_decay, timeout_penalty=args.timeout_penalty,
        feedback=args.feedback == "hamming", compiled=args.backend != "eager",
    )
    scored = 0
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        trainer.load_state_dict(saved["trainer"])
        scored, current = saved["trainer"]["scored"], saved["last_byte"]
        if args.max_bytes and args.max_bytes < scored + 1:
            raise ValueError("max bytes is smaller than the saved input position")
    source: AbstractContextManager[BinaryIO]
    if streaming:
        source = nullcontext(sys.stdin.buffer)
        description = "stdin stream"
    elif input_path is None:
        source = BytesIO(bytes((1, 2, 3, 4)) * 256)
        description = "built-in demo"
    else:
        source = input_path.open("rb")
        description = str(input_path)
    source_hint: str | None = None
    if input_path is not None:
        source_hint = "-" if streaming else str(input_path.resolve())
    last_checkpoint: int | None = None

    def checkpoint() -> None:
        nonlocal last_checkpoint
        snapshot = OnlineCheckpoint(
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            trainer=trainer.state_dict(), device=model.bit_weights.device.type,
            settings={name: getattr(args, name) for name in _RESUME_SETTINGS},
            source=source_hint, last_byte=current,
        )
        save_online_checkpoint(destination, snapshot, replace=last_checkpoint is not None)
        last_checkpoint = scored
        console.print(Text(f"Resume checkpoint at byte {scored:,}: {destination}"), soft_wrap=True)

    with source as stream:
        if saved is None:
            first = stream.read(1)
            if not first:
                raise ValueError("online training requires at least two bytes")
            current = first[0]
        else:
            _resume_cursor(stream, scored + 1, current)
            saved = None  # Release the CPU snapshot once the device buffers are restored.
        run_dir = _announce_run(
            args, console, description, execution, destination, colorful=colorful
        )
        with (
            SummaryWriter(log_dir=str(run_dir), flush_secs=2) as writer,
            _progress(console, colorful=colorful) as progress,
        ):
            total = args.max_bytes - 1 if args.max_bytes else None
            task = progress.add_task("Online training", total=total, completed=scored, metrics="starting")
            report: OnlineReport | None = None
            last_logged = scored
            metrics = "starting"
            interrupt = _OnlineInterrupt()
            original_sigint = signal.signal(signal.SIGINT, interrupt.handle)
            last_evaluated: int | None = None

            def evaluate() -> None:
                nonlocal last_evaluated
                if not heldout or scored == last_evaluated or interrupt.requested:
                    return
                try:
                    interrupt.can_interrupt = True
                    _log_heldout(writer, console, trainer, heldout, scored, args.seed ^ 0x4556414C)
                    last_evaluated = scored
                except KeyboardInterrupt:
                    interrupt.requested = True
                finally:
                    interrupt.can_interrupt = False

            try:
                evaluate()
                while not interrupt.requested and (total is None or scored < total):
                    try:
                        interrupt.can_interrupt = True
                        target = stream.read(1)
                    except KeyboardInterrupt:
                        break
                    finally:
                        interrupt.can_interrupt = False
                    if not target or interrupt.requested:
                        break
                    # Only the current byte is passed to prediction; the new byte is its target.
                    trainer.predict(current)
                    current = target[0]
                    report = trainer.score(current)
                    scored = report.step
                    if args.checkpoint_every and scored % args.checkpoint_every == 0:
                        checkpoint()
                    if scored == 1 or scored % args.log_every == 0:
                        metrics = _log_online(writer, report, args.lanes)
                        last_logged = scored
                        progress.update(task, completed=scored, metrics=metrics)
                        if not colorful:
                            print(f"byte {scored:,}  {metrics}", file=sys.stderr)
                    if args.eval_every and scored % args.eval_every == 0:
                        evaluate()
                if report is not None and scored != last_logged:
                    metrics = _log_online(writer, report, args.lanes)
                    if not colorful:
                        print(f"byte {scored:,}  {metrics}", file=sys.stderr)
                if scored and scored != last_checkpoint:
                    checkpoint()
                if interrupt.requested:
                    raise KeyboardInterrupt
                if not scored:
                    raise ValueError("online training requires at least two bytes")
                evaluate()
                if interrupt.requested:
                    raise KeyboardInterrupt
                progress.update(task, completed=scored, total=scored, metrics=metrics)
            finally:
                signal.signal(signal.SIGINT, original_sigint)
    console.print(Text(f"Scored {scored:,} next bytes. Checkpoint saved."))
    print(destination)


def _monitor(args: argparse.Namespace, console: Console) -> NoReturn:
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    log_root: Path = args.log_dir.expanduser().resolve()
    log_root.mkdir(parents=True, exist_ok=True)
    console.print(
        Text(f"TensorBoard: http://127.0.0.1:{args.port}  (logs: {log_root})"), soft_wrap=True
    )
    os.execv(
        sys.executable,
        [
            sys.executable, "-m", "tensorboard.main", "--logdir", str(log_root),
            "--host", "127.0.0.1", "--port", str(args.port),
        ],
    )


def main() -> int:
    """Run the requested RRT command, or show help when no command is given."""
    argv = sys.argv[1:]
    colorful = _color_terminal(sys.stderr)
    console = Console(stderr=True, force_terminal=colorful)
    try:
        config_args, command_args = _config_option().parse_known_args(argv)
        config_path, config = _read_config(getattr(config_args, "config", None))
        parser = _parser(config_path, config)
        if (
            command_args and command_args[0].startswith("--")
            and command_args[0] not in ("--", "--help")
        ):
            argv = ["online", *argv]
        args = parser.parse_args(argv)
        if args.command is None:
            parser.print_help()
        elif args.command == "train":
            _train(args, console, colorful=colorful)
        elif args.command == "online":
            _online(args, console, colorful=colorful)
        elif args.command == "data":
            destination = load_corpus(
                args.corpus, args.language, args.data_dir.expanduser(),
                refresh=args.refresh, stream=sys.stdout.buffer if args.no_cache else None,
                snapshot=args.snapshot,
            )
            if destination is not None:
                print(destination)
            else:
                sys.stdout.flush()
        else:
            _monitor(args, console)
    except BrokenPipeError:
        # A streaming consumer may intentionally stop after its final training batch.
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        return 0
    except (EOFError, KeyboardInterrupt):
        console.print("Interrupted.")
        return 130
    except (OSError, ValueError) as exc:
        console.print(Text(f"rrt: error: {exc}", style="bold red" if colorful else ""))
        return 2
    return 0
