"""Prepare corpora, configure training, and monitor its metrics from one command."""

from __future__ import annotations

import argparse
import math
import os
import shlex
import signal
import sys
import tempfile
import tomllib
from contextlib import AbstractContextManager, nullcontext
from importlib.resources import files
from io import BytesIO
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

from . import DEADLINE_GRACE_ROUNDS
from .data import load_corpus

if TYPE_CHECKING:
    import torch
    from torch.utils.tensorboard import SummaryWriter

    from .online import OnlineReport, OnlineTrainer
    from .training import RRT


def _epsilon(value: str) -> float | None:
    return None if value == "auto" else float(value)


_ONLINE_OPTIONS = (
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
    ("timeout_penalty", float, "One-time penalty for an unfinished lane at the block deadline"),
    ("feedback", str, "Reward source: none or hamming"),
    ("seed", int, "Random seed"),
    ("output", Path, "Destination for the new checkpoint"),
    ("lanes", int, "Number of independent lanes observing the same byte stream"),
    ("block_size", int, "Scored bytes per optimizer update"),
    ("max_updates", str, "Matrix budget per byte (summed within each block); e.g. 0:4,1000:8"),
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
    ("corpus", str, "Corpus: cyclic (simulated rows), wikipedia (full dump), wikipedia-opus, or tatoeba"),
    ("language", str, "Downloaded corpus language: en (English) or fr (French)"),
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
        "online": {name for name, _, _ in _ONLINE_OPTIONS},
        "monitor": {name for name, _, _ in _MONITOR_OPTIONS},
        "data": {name for name, _, _ in _DATA_OPTIONS},
    }
    config: dict[str, dict[str, object]] = {}
    for section, values in settings.items():
        if section not in allowed or not isinstance(values, dict):
            raise ValueError(f"{path}: expected [online], [monitor], or [data], got {section!r}")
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
        description="Prepare text corpora, train a byte predictor, and inspect its learning curves.",
        epilog=(
            "Online training is the default with training flags: 'uv run rrt --input corpus.txt'. "
            "Settings: flags > RRT_* environment > rrt.toml > built-in defaults."
        ),
    )
    commands = parser.add_subparsers(dest="command")
    online = commands.add_parser(
        "online",
        allow_abbrev=False,
        parents=[common],
        help="Predict and train continuously on a byte stream",
        description=(
            "Train buffered online with compiled PyTorch on CUDA or MPS, selected automatically. "
            f"Allow up to {DEADLINE_GRACE_ROUNDS} matrix rounds after the first lane finishes a block."
        ),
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
        help="Generate a cyclic corpus or fetch English or French text",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Example: uv run rrt data --corpus cyclic --no-cache",
    )
    cache_mode = data.add_mutually_exclusive_group()
    cache_mode.add_argument("--refresh", action="store_true", help="Rebuild and replace the cache file")
    cache_mode.add_argument(
        "--no-cache", action="store_true", help="Write raw UTF-8 to stdout without using the cache",
    )
    with files("rrt").joinpath("defaults.toml").open("rb") as file:
        built_in = tomllib.load(file)
    for command, section, options in (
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


def _training_device() -> torch.device:
    import torch

    for setting in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE"):
        if os.environ.get(setting) == "1":
            raise ValueError(f"unset {setting}; training requires compiled execution")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "").strip() not in ("", "0"):
            raise ValueError("unset PYTORCH_ENABLE_MPS_FALLBACK; MPS training requires GPU-only execution")
        return torch.device("mps")
    raise ValueError("training requires CUDA or MPS; no supported GPU is available")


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
    args: argparse.Namespace, device: torch.device,
) -> tuple[RRT, torch.optim.Optimizer, torch.Generator]:
    import torch

    from .training import RRT

    _validate_training_options(args)
    model = RRT(
        args.width, stop=args.stop, eps_s0=args.eps_s0, eps_a=args.eps_a,
        eps_b=args.eps_b, eps_c=args.eps_c, eps_u=args.eps_u, eps_v=args.eps_v,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rng = torch.Generator(device=device).manual_seed(args.seed ^ 0x525254)
    return model, optimizer, rng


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
    saved = None
    legacy_ticks = 0
    if args.resume is not None:
        saved, legacy_ticks = load_online_checkpoint(args.resume.expanduser())
        for name in _RESUME_SETTINGS:
            if name in saved["settings"]:
                setattr(args, name, saved["settings"][name])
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
    device = _training_device()
    if saved is not None and saved["device"] != device.type:
        raise ValueError(f"resume requires {saved['device']}; automatic GPU selection found {device.type}")
    model, optimizer, rng = _training_model(args, device)
    execution = f"compiled Torch ({device})"
    trainer = OnlineTrainer(
        model, optimizer, generator=rng, lanes=args.lanes, block_size=args.block_size,
        max_updates=caps, restart_probability=rates, discount=args.discount,
        baseline_decay=args.baseline_decay, timeout_penalty=args.timeout_penalty,
        feedback=args.feedback == "hamming",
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
            if legacy_ticks:
                console.print(Text(
                    f"Starting a new block at the saved input position; {legacy_ticks} "
                    "bytes of pending legacy credit are not carried over."
                ), soft_wrap=True)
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
                    size = args.block_size
                    if total is not None:
                        size = min(size, total - scored)
                    try:
                        interrupt.can_interrupt = True
                        target = stream.read(size)
                    except KeyboardInterrupt:
                        break
                    finally:
                        interrupt.can_interrupt = False
                    if not target or interrupt.requested:
                        break
                    previous = scored
                    reports = trainer.score_block(bytes((current,)) + target)
                    current, scored = target[-1], reports[-1].step
                    if args.checkpoint_every and scored // args.checkpoint_every > previous // args.checkpoint_every:
                        checkpoint()
                    for report in reports:
                        if report.block_rounds is not None:
                            writer.add_scalar("online/matrix_rounds_per_block", report.block_rounds, report.step)
                        if report.step == 1 or report.step % args.log_every == 0:
                            metrics = _log_online(writer, report, args.lanes)
                            last_logged = report.step
                            if not colorful:
                                print(f"byte {report.step:,}  {metrics}", file=sys.stderr)
                    if last_logged > previous:
                        progress.update(task, completed=scored, metrics=metrics)
                    if args.eval_every and scored // args.eval_every > previous // args.eval_every:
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
