"""Atomic, resumable snapshots for the online CLI."""

import os
import tempfile
from pathlib import Path
from typing import TypedDict

import torch
from torch import Tensor

from .online import OnlineState

_FORMAT = "rrt-online-v2"


class OnlineCheckpoint(TypedDict):
    """Complete state and input position at a scored-byte boundary."""

    model: dict[str, Tensor]
    optimizer: dict[str, object]
    trainer: OnlineState
    settings: dict[str, int | float | str]
    device: str
    source: str | None
    last_byte: int


def load_online_checkpoint(path: Path) -> tuple[OnlineCheckpoint, int]:
    """Read a snapshot and count the targets with unapplied legacy credit."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") not in (_FORMAT, "rrt-online-v1"):
        raise ValueError(
            f"{path} is not a resumable online checkpoint; "
            "use a checkpoint produced by online training"
        )
    model = checkpoint["model"]
    if "logits.A" not in model:
        raise ValueError(f"{path} does not contain matrix logits; use a dense RRT checkpoint")
    trainer = checkpoint["trainer"]
    snapshot = OnlineCheckpoint(
        model=model, optimizer=checkpoint["optimizer"],
        trainer=trainer, settings=checkpoint["settings"],
        device=checkpoint["device"], source=checkpoint["source"], last_byte=checkpoint["last_byte"],
    )
    return snapshot, trainer.get("block_ticks", 0)


def save_online_checkpoint(
    path: Path, checkpoint: OnlineCheckpoint, *, replace: bool
) -> None:
    """Publish a complete snapshot, leaving the previous one intact if writing fails."""
    payload = {
        **checkpoint, "format": _FORMAT,
        "width": checkpoint["settings"]["width"], "stop": checkpoint["settings"]["stop"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "checkpoint.pt"
        with staged.open("wb") as file:
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        if replace:
            os.replace(staged, path)
        else:
            os.link(staged, path)
