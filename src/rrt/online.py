"""Train independent online lanes on buffered windows with a shared deadline."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypedDict, TypeVar

import torch
from torch import Tensor

from ._buffered import BufferedScheduler
from .training import RRT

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
    block_rounds: int | None = None


@dataclass(frozen=True)
class OnlineEvaluation:
    """Held-out ensemble loss, coverage, and previous-byte baseline."""

    loss: float
    coverage: float
    copy_loss: float
    targets: int


class OnlineState(TypedDict):
    """Carried state at a block boundary, excluding model and optimizer weights."""

    state: Tensor
    alive: Tensor
    feedback_byte: Tensor
    baseline: Tensor
    generator: Tensor
    scored: int


class OnlineTrainer:
    """Maintain independent lanes. Without an optimizer, score with frozen logits."""

    def __init__(
        self,
        model: RRT,
        optimizer: torch.optim.Optimizer | None,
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
        # Bound matrix draw and reduction scratch space without changing the state width.
        bytes_per_row = lanes * model.width * 8 * self._probabilities["A"].element_size()
        rows = max(1, (128 * 2**20) // bytes_per_row)
        tiles = tuple(slice(start, start + rows) for start in range(0, model.width, rows))
        self._buffered = BufferedScheduler(model, tiles)
        self._state = torch.zeros((lanes, model.width), dtype=torch.int32, device=self._device)
        self._alive = torch.zeros(lanes, dtype=torch.bool, device=self._device)
        self._feedback_byte = torch.zeros(lanes, dtype=torch.int32, device=self._device)
        self._baseline = torch.zeros(lanes, device=self._device)
        self._scored = 0

    @torch.no_grad()
    def score_block(self, data: bytes) -> list[OnlineReport]:
        """Score a buffered window and, when training, apply one joint gradient update.

        The first byte is the input for the first forecast. The other bytes
        are observed targets. In successive windows, reuse the last target
        as the next window's first input.
        """
        horizon = len(data) - 1
        if not 1 <= horizon <= self.block_size:
            raise ValueError("a buffered window must have between 1 and block_size targets")
        caps = [self.max_updates.at(self._scored + offset) for offset in range(horizon)]
        rates = [self.restart_probability.at(self._scored + offset) for offset in range(horizon)]
        reboot = torch.rand(
            (horizon, self.lanes), device=self._device, generator=self._generator,
        ) < torch.tensor(rates, device=self._device)[:, None]
        if self._scored == 0:
            reboot[0].fill_(True)
        observed = torch.tensor(list(data), device=self._device, dtype=torch.int32)
        result = self._buffered.rollout(
            observed, reboot, self._state, self._alive, self._feedback_byte,
            self._probabilities, self._generator, feedback=self.feedback, train=self.optimizer is not None,
            max_rounds=sum(caps),
        )
        ticks = torch.arange(horizon, device=self._device)[:, None]
        stopped = result.outputs >= 0
        timed_out = ticks == result.position
        distance = self.model.bit_counts[((result.outputs ^ observed[1:, None]) & 255).to(torch.int64)]
        matches = (8 - distance) * stopped
        reward = matches - self.timeout_penalty * timed_out
        self._alive = (result.position == horizon) & (result.origin < horizon)
        self._state = torch.where(self._alive[:, None], result.state, 0)
        self._feedback_byte = torch.where(self._alive, result.feedback, 0)
        if self.optimizer is not None:
            segment_start = torch.where(reboot, ticks, 0).cummax(dim=0).values
            weights = self.discount ** (ticks - segment_start)
            # The deadline depends on all the lanes. Differentiate the joint
            # draw history, including any effects of one lane on another.
            baseline = self._baseline * (ticks >= result.origin)
            advantage = (weights * (reward - baseline)).sum()
            scale = -1 / (self.lanes * horizon)
            for name, score in result.scores.items():
                gradient = advantage * score
                self.model.logits[name].grad = gradient.mul_(scale)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self._probabilities = {name: p.sigmoid() for name, p in self.model.logits.items()}
        decay = self.baseline_decay ** (horizon - 1 - ticks)
        self._baseline.mul_(self.baseline_decay**horizon).add_(
            (1 - self.baseline_decay) * (decay * reward).sum(dim=0)
        )
        votes = ((result.outputs[..., None] & self.model.bit_weights) != 0) & stopped[..., None]
        count = stopped.sum(dim=1)
        majority = ((2 * votes.sum(dim=1) > count[:, None]) * self.model.bit_weights).sum(dim=1)
        hamming = self.model.bit_counts[(majority ^ observed[1:]).to(torch.int64)]
        reboots = (reboot & (ticks >= result.origin) & (ticks < result.entered)).sum(dim=1)
        metrics = torch.stack((
            count, (distance * stopped).sum(dim=1), hamming, timed_out.sum(dim=1), reboots,
            result.matrix_draws.sum(dim=1),
        ), dim=1).tolist()
        means = reward.mean(dim=1).tolist()
        start = self._scored
        self._scored += horizon
        return [
            OnlineReport(
                step=start + offset + 1, mean_reward=means[offset], mean_hamming=errors / emits if emits else None,
                ensemble_hamming=ensemble if emits else None, stopped=emits, timeouts=timeouts,
                reboots=boots, matrix_draws=draws, max_updates=caps[offset],
                restart_probability=rates[offset], block_rounds=result.rounds if offset + 1 == horizon else None,
            )
            for offset, (emits, errors, ensemble, timeouts, boots, draws) in enumerate(metrics)
        ]

    @torch.no_grad()
    def evaluate(self, data: bytes, *, seed: int) -> OnlineEvaluation:
        """Score a held-out byte stream with fresh lanes and fixed final schedules."""
        if len(data) < 2:
            raise ValueError("evaluation requires at least two bytes")
        evaluator = OnlineTrainer(
            self.model, None,
            generator=torch.Generator(device=self._device).manual_seed(seed),
            lanes=self.lanes, block_size=self.block_size,
            max_updates=Schedule(((0, self.max_updates.points[-1][1]),)),
            restart_probability=Schedule(((0, self.restart_probability.points[-1][1]),)),
            feedback=self.feedback,
        )
        targets = len(data) - 1
        errors = emitted = 0
        for start in range(0, targets, self.block_size):
            for report in evaluator.score_block(data[start:start + self.block_size + 1]):
                hamming = report.ensemble_hamming
                errors += hamming if hamming is not None else 8
                emitted += hamming is not None
        copy_errors = sum((data[index] ^ data[index + 1]).bit_count() for index in range(targets))
        return OnlineEvaluation(errors / targets, emitted / targets, copy_errors / targets, targets)

    def state_dict(self) -> OnlineState:
        """Capture the state needed to continue with the next block."""
        return OnlineState(
            state=self._state, alive=self._alive, feedback_byte=self._feedback_byte,
            baseline=self._baseline, generator=self._generator.get_state(), scored=self._scored,
        )

    @torch.no_grad()
    def load_state_dict(self, saved: OnlineState) -> None:
        """Restore a checkpoint after loading the corresponding model and optimizer."""
        self._state.copy_(saved["state"])
        self._alive.copy_(saved["alive"])
        self._feedback_byte.copy_(saved["feedback_byte"])
        self._baseline.copy_(saved["baseline"])
        self._generator.set_state(saved["generator"])
        self._scored = saved["scored"]
        self._probabilities = {name: p.sigmoid() for name, p in self.model.logits.items()}
