"""Predict and update on one observed byte at a time with renewal traces."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

import torch
from torch import Tensor

from .training import RRT, _Rollout

_Number = TypeVar("_Number", int, float)


@dataclass(frozen=True)
class Schedule(Generic[_Number]):
    """A constant or piecewise constant value indexed by predictions already scored."""

    points: tuple[tuple[int, _Number], ...]

    def __post_init__(self) -> None:
        if not self.points or self.points[0][0] != 0:
            raise ValueError("the schedule must start at byte 0")
        for (left, _), (right, _) in zip(self.points, self.points[1:]):
            if right <= left:
                raise ValueError("schedule byte offsets must increase strictly")

    def at(self, scored: int) -> _Number:
        """Return the value in effect after scoring this many predictions."""
        for start, value in reversed(self.points):
            if start <= scored:
                return value
        raise ValueError("the scored byte count must be nonnegative")


def parse_schedule(text: str, convert: Callable[[str], _Number]) -> Schedule[_Number]:
    """Parse a scalar or `0:value,offset:value` milestones."""
    clauses = text.split(",")
    if len(clauses) == 1 and ":" not in text:
        return Schedule(((0, convert(text)),))
    points = []
    for clause in clauses:
        start, separator, value = clause.partition(":")
        if not separator:
            raise ValueError("expected a scalar or milestones such as 0:4,1000:8")
        points.append((int(start), convert(value)))
    return Schedule(tuple(points))


@dataclass(frozen=True)
class OnlineReport:
    """Scored predictions and schedules for one observed next byte."""

    step: int
    mean_reward: float
    mean_hamming: float | None
    ensemble_hamming: int | None
    stopped: int
    timeouts: int
    reboots: int
    matrix_draws: int
    max_updates: int
    restart_probability: float


@dataclass(frozen=True)
class _Pending:
    rollout: _Rollout
    stopped: Tensor
    count: int
    prediction: int | None
    reboots: int
    cap: int
    restart_probability: float


class OnlineTrainer:
    """Maintain independent lanes, updating shared logits after a block of targets."""

    def __init__(
        self,
        model: RRT,
        optimizer: torch.optim.Optimizer,
        *,
        generator: torch.Generator,
        lanes: int,
        block_size: int,
        max_updates: Schedule[int],
        restart_probability: Schedule[float],
        discount: float = 1.0,
        baseline_decay: float = 0.95,
        timeout_penalty: float = 1.0,
        feedback: bool = False,
    ) -> None:
        if lanes < 1 or block_size < 1:
            raise ValueError("lanes and block size must be positive")
        if any(cap < 0 for _, cap in max_updates.points):
            raise ValueError("the max-updates schedule must have nonnegative caps")
        if any(not 0 < rate <= 1 for _, rate in restart_probability.points):
            raise ValueError("restart probabilities must be in (0, 1]")
        if not 0 <= discount <= 1 or not 0 <= baseline_decay < 1:
            raise ValueError("discount must be in [0, 1] and baseline decay in [0, 1)")
        if not math.isfinite(timeout_penalty) or timeout_penalty <= 0:
            raise ValueError("timeout penalty must be finite and positive")
        self.model = model
        self.optimizer = optimizer
        self.lanes = lanes
        self.block_size = block_size
        self.max_updates = max_updates
        self.restart_probability = restart_probability
        self.discount = discount
        self.baseline_decay = baseline_decay
        self.timeout_penalty = timeout_penalty
        self.feedback = feedback
        self._generator = generator
        self._device = model.bit_weights.device
        self._probabilities = {name: p.detach().sigmoid() for name, p in model.logits.items()}
        self._scores = {
            name: p.new_zeros((lanes, *p.shape)) for name, p in self._probabilities.items()
        }
        self._traces = {name: torch.zeros_like(score) for name, score in self._scores.items()}
        self._gradients = {name: torch.zeros_like(p) for name, p in self._probabilities.items()}
        self._state = torch.zeros((lanes, model.width), dtype=torch.int32, device=self._device)
        self._alive = torch.zeros(lanes, dtype=torch.bool, device=self._device)
        self._feedback_byte = torch.zeros(lanes, dtype=torch.int32, device=self._device)
        self._baseline = torch.zeros(lanes, device=self._device)
        self._weight = torch.ones_like(self._baseline)
        self._pending: _Pending | None = None
        self._scored = 0
        self._block_ticks = 0
        self._closed = False

    @torch.no_grad()
    def predict(self, byte: int) -> int | None:
        """Consume an observed byte and predict the next; None means no lane stopped."""
        if self._closed or self._pending is not None:
            raise RuntimeError("predict requires an open stream with no unscored prediction")
        if not 0 <= byte <= 255:
            raise ValueError("the observed input must be a byte (0–255)")
        cap = self.max_updates.at(self._scored)
        rate = self.restart_probability.at(self._scored)
        if self._scored == 0:
            reset = torch.ones_like(self._alive)
        else:
            reset = torch.rand(
                self.lanes, device=self._device, generator=self._generator
            ) < rate
        self._alive |= reset
        self._weight = torch.where(reset, 1.0, self._weight)
        for name, score in self._scores.items():
            score.zero_()
            keep = (~reset).reshape((-1,) + (1,) * (score.ndim - 1))
            self._traces[name].mul_(keep)
        if bool(reset.any()):
            fresh = self.model._draw(
                self._probabilities["S0"], self._scores["S0"], reset, self._generator
            )
            self._state = torch.where(reset[:, None], fresh, self._state)
            self._feedback_byte = torch.where(reset, 0, self._feedback_byte)
        if bool(self._alive.any()):
            rollout = self.model._rollout_byte(
                self._state, byte, self._feedback_byte, self._alive,
                self._probabilities, self._scores, max_updates=cap, generator=self._generator,
            )
        else:
            empty = torch.zeros_like(self._feedback_byte)
            rollout = _Rollout(self._state, empty, self._alive, empty.sum())
        stopped = self._alive & ~rollout.timed_out
        count = int(stopped.sum().item())
        prediction = None
        if count:
            votes = ((rollout.output[:, None] & self.model.bit_weights) != 0) & stopped[:, None]
            prediction = int(((votes.sum(0) * 2 > count) * self.model.bit_weights).sum().item())
        self._state = torch.where(stopped[:, None], rollout.state, 0)
        self._alive = stopped
        self._pending = _Pending(
            rollout, stopped, count, prediction, int(reset.sum().item()), cap, rate,
        )
        for name, score in self._scores.items():
            self._traces[name].add_(score)
        return prediction

    @torch.no_grad()
    def score(self, target: int) -> OnlineReport:
        """Score the pending prediction once the actual next byte arrives."""
        pending = self._pending
        if pending is None:
            raise RuntimeError("score requires a pending prediction")
        if not 0 <= target <= 255:
            raise ValueError("the target must be a byte (0–255)")
        distance = self.model.bit_counts[(pending.rollout.output ^ target).to(torch.int64)]
        matched = (8 - distance) * pending.stopped
        reward = matched - self.timeout_penalty * pending.rollout.timed_out
        for name, score in self._scores.items():
            shape = (-1,) + (1,) * (score.ndim - 1)
            earned = (self._weight * reward).reshape(shape)
            baseline = (self._weight * self._baseline).reshape(shape)
            self._gradients[name].add_((earned * self._traces[name] - baseline * score).sum(0))
        self._baseline.mul_(self.baseline_decay).add_(reward, alpha=1 - self.baseline_decay)
        self._weight.mul_(self.discount)
        if self.feedback:
            self._feedback_byte = matched
        self._scored += 1
        self._block_ticks += 1
        self._pending = None
        if self._block_ticks == self.block_size:
            self._update_parameters()
        hamming = (distance * pending.stopped).sum().item() / pending.count if pending.count else None
        return OnlineReport(
            step=self._scored,
            mean_reward=float(reward.mean().item()),
            mean_hamming=hamming,
            ensemble_hamming=(
                (pending.prediction ^ target).bit_count() if pending.prediction is not None else None
            ),
            stopped=pending.count,
            timeouts=int(pending.rollout.timed_out.sum().item()),
            reboots=pending.reboots,
            matrix_draws=int(pending.rollout.matrix_draws.item()),
            max_updates=pending.cap,
            restart_probability=pending.restart_probability,
        )

    @torch.no_grad()
    def finish(self) -> None:
        """Apply the last partial block and close the stream, ignoring any unscored forecast."""
        self._pending = None
        if self._block_ticks:
            self._update_parameters()
        self._closed = True

    def _update_parameters(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        divisor = self.lanes * self._block_ticks
        for name, parameter in self.model.logits.items():
            parameter.grad = -self._gradients[name] / divisor
            self._gradients[name].zero_()
            self._traces[name].zero_()
        self.optimizer.step()
        self._probabilities = {name: p.sigmoid() for name, p in self.model.logits.items()}
        self._weight.fill_(1)
        self._block_ticks = 0
