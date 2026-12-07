"""Run the RRT trainer on byte windows from a file or a built-in example."""

import argparse
import importlib.util
import math
import os
import random
import sys
import tempfile
import tomllib
from importlib.resources import files
from pathlib import Path

import torch

from .training import RRT, Backend, train_batch


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rrt",
        description="Train a stochastic next-byte predictor.",
        epilog="Example: uv run rrt train --input corpus.bin --output output/model.pt",
    )
    commands = parser.add_subparsers(dest="command")
    train = commands.add_parser(
        "train",
        help="Train on raw bytes and write a checkpoint",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Example: uv run rrt train --backend torch --steps 5",
    )
    with files("rrt").joinpath("defaults.toml").open("rb") as config:
        defaults: dict[str, object] = tomllib.load(config)["train"]
    options = (
        ("input", Path, "Raw corpus path; omit to use a built-in repeating byte pattern"),
        ("width", int, "Number of bytes in the model state"),
        ("steps", int, "Number of optimizer updates"),
        ("batch_size", int, "Number of independently sampled windows per update"),
        ("sequence_length", int, "Bytes per window, including the last target byte"),
        ("max_updates", int, "Maximum matrix draws per input byte"),
        ("stop", int, "Designated stop byte"),
        ("learning_rate", float, "Adam learning rate"),
        ("timeout_penalty", float, "Extra cost of timing out beyond the missed-byte cost"),
        ("feedback", str, "Reward source: none or hamming"),
        ("seed", int, "Random seed"),
        ("backend", str, "Execution backend: auto, torch (CPU), or triton (CUDA)"),
        ("output", Path, "Destination for the new checkpoint"),
    )
    for name, convert, help_text in options:
        env_name = f"RRT_{name.upper()}"
        default = os.environ.get(env_name)
        if default is not None:
            source = env_name
        else:
            default_value = defaults.get(name)
            default = str(default_value) if default_value is not None else None
            source = "defaults.toml" if default is not None else "no default"
        train.add_argument(
            f"--{name.replace('_', '-')}",
            type=convert,
            default=default,
            help=f"{help_text} [{source}]",
        )
    return parser


def _execution_backend(requested: str) -> tuple[Backend, torch.device]:
    has_triton = torch.cuda.is_available() and importlib.util.find_spec("triton") is not None
    if requested == "triton" or (requested == "auto" and has_triton):
        if not has_triton:
            raise ValueError("Triton needs an available CUDA device and the Triton package")
        return "triton", torch.device("cuda")
    if requested in ("auto", "torch"):
        return "torch", torch.device("cpu")
    raise ValueError("backend must be auto, torch, or triton")


def _save(model: RRT, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent) as temporary:
        torch.save(
            {"width": model.width, "stop": model.stop, "model": model.state_dict()},
            temporary,
        )
        temporary.flush()
        os.link(temporary.name, destination)


def _train(args: argparse.Namespace) -> None:
    if min(args.steps, args.batch_size) < 1 or args.sequence_length < 2:
        raise ValueError("steps and batch size must be positive; sequence length must be at least 2")
    if not 0 <= args.seed < 1 << 63:
        raise ValueError("seed must be between 0 and 2^63−1")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning rate must be finite and positive")
    if args.feedback not in ("none", "hamming"):
        raise ValueError("feedback must be none or hamming")
    destination: Path = args.output
    if destination.exists():
        raise ValueError(f"{destination} already exists; choose a new --output path")

    raw = args.input.read_bytes() if args.input is not None else bytes((1, 2, 3, 4)) * 4096
    if len(raw) < args.sequence_length:
        raise ValueError("the byte corpus must contain at least --sequence-length bytes")
    corpus = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    window = torch.arange(args.sequence_length)
    backend, device = _execution_backend(args.backend)
    model = RRT(args.width, stop=args.stop).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    data_rng = torch.Generator(device="cpu").manual_seed(args.seed)
    rollout_rng = torch.Generator(device=device).manual_seed(args.seed ^ 0x525254)
    matrix_rng = random.Random(args.seed)
    print(f"Training on {len(raw)} bytes with the {backend} backend", file=sys.stderr)
    for step in range(1, args.steps + 1):
        offsets = torch.randint(
            len(raw) - args.sequence_length + 1, (args.batch_size, 1), generator=data_rng
        )
        batch = corpus[offsets + window].to(device)
        estimate = train_batch(
            model,
            optimizer,
            batch,
            max_updates=args.max_updates,
            generator=rollout_rng,
            backend=backend,
            matrix_seed=matrix_rng.getrandbits(63),
            feedback=args.feedback == "hamming",
            timeout_penalty=args.timeout_penalty,
        )
        if step == 1 or step % 10 == 0 or step == args.steps:
            hamming = f"{estimate.mean_hamming:.3f}" if estimate.mean_hamming is not None else "n/a"
            print(
                f"step {step}/{args.steps}  loss {estimate.loss:.3f}  "
                f"bit errors/byte {hamming}  timeouts {estimate.timeouts}/{args.batch_size}",
                file=sys.stderr,
            )
    _save(model, destination)
    print(destination)


def main() -> None:
    """Parse the single RRT CLI and report actionable input errors."""
    parser = _parser()
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    try:
        _train(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
