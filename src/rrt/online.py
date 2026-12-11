"""Predict and update on one observed byte at a time with renewal traces."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Generic, TypedDict, TypeVar

import torch
from torch import Tensor

from .training import RRT, _apply_scores, _Rollout, _row_times_state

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
class OnlineEvaluation:
    """Held-out ensemble loss, coverage, and previous-byte baseline."""

    loss: float
    coverage: float
    copy_loss: float
    targets: int


@dataclass(frozen=True)
class _Pending:
    output: Tensor
    timed_out: Tensor
    count: int
    prediction: int | None
    timeouts: int
    reboots: int
    matrix_draws: int
    cap: int
    restart_probability: float


class OnlineState(TypedDict):
    """State at a scored-byte boundary, excluding model and optimizer weights."""

    state: Tensor
    alive: Tensor
    feedback_byte: Tensor
    baseline: Tensor
    weight: Tensor
    traces: dict[str, Tensor]
    gradients: dict[str, Tensor]
    generator: Tensor
    scored: int
    block_ticks: int


def _broadcast(values: Tensor, tensor: Tensor) -> Tensor:
    return values.reshape((-1,) + (1,) * (tensor.ndim - 1))


def _credit(gradient: Tensor, trace: Tensor, correction: Tensor, earned: Tensor) -> None:
    gradient.add_((trace * _broadcast(earned, trace)).sum(0) - correction)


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
        compiled: bool = False,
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
        self._compiled = compiled
        self._generator = generator
        self._device = model.bit_weights.device
        self._probabilities = {name: p.detach().sigmoid() for name, p in model.logits.items()}
        self._traces = {
            name: p.new_zeros((lanes, *p.shape)) for name, p in self._probabilities.items()
            if optimizer is not None
        }
        self._corrections = {name: torch.zeros_like(self._probabilities[name]) for name in self._traces}
        self._gradients = {name: torch.zeros_like(correction) for name, correction in self._corrections.items()}
        # Bound matrix draw and reduction scratch space without changing the state width.
        bytes_per_row = lanes * model.width * 8 * self._probabilities["A"].element_size()
        rows = max(1, (128 * 2**20) // bytes_per_row)
        self._tiles = tuple(slice(start, start + rows) for start in range(0, model.width, rows))
        self._tile_kernel = (
            torch.compile(self._apply_tile, fullgraph=True) if compiled else self._apply_tile
        )
        self._credit = (
            torch.compile(_credit, fullgraph=True) if compiled and optimizer is not None else _credit
        )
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
        reboots = int(reset.sum().item())
        self._alive |= reset
        for correction in self._corrections.values():
            correction.zero_()
        if reboots:
            self._weight = torch.where(reset, 1.0, self._weight)
            for trace in self._traces.values():
                trace.mul_(_broadcast(~reset, trace))
        baseline = self._weight * self._baseline
        draw = partial(self._draw, baseline)
        if reboots:
            fresh = draw("S0", reset)
            self._state = torch.where(reset[:, None], fresh, self._state)
            self._feedback_byte = torch.where(reset, 0, self._feedback_byte)
        if bool(self._alive.any()):
            rollout = self.model._rollout_byte(
                self._state, byte, self._feedback_byte, self._alive,
                draw, partial(self._update_matrix, baseline),
                max_updates=cap,
            )
        else:
            empty = torch.zeros_like(self._feedback_byte)
            rollout = _Rollout(self._state, empty, self._alive, empty.sum())
        stopped = self._alive & ~rollout.timed_out
        count_tensor = stopped.sum()
        votes = ((rollout.output[:, None] & self.model.bit_weights) != 0) & stopped[:, None]
        majority = ((votes.sum(0) * 2 > count_tensor) * self.model.bit_weights).sum()
        count, predicted, timeouts, draws = torch.stack(
            (count_tensor, majority, rollout.timed_out.sum(), rollout.matrix_draws)
        ).tolist()
        prediction = predicted if count else None
        self._state = torch.where(stopped[:, None], rollout.state, 0)
        self._alive = stopped
        self._pending = _Pending(
            rollout.output, rollout.timed_out, count, prediction, timeouts, reboots, draws, cap, rate,
        )
        return prediction

    def _record_draw(
        self, p: Tensor, uniforms: Tensor, active: Tensor, baseline: Tensor,
        trace: Tensor, correction: Tensor,
    ) -> Tensor:
        packed, score = self.model._sample(p, uniforms, active)
        trace.add_(score)
        correction.add_((score * _broadcast(baseline, score)).sum(0))
        return packed

    def _draw(self, baseline: Tensor, name: str, active: Tensor) -> Tensor:
        p = self._probabilities[name]
        uniforms = torch.rand(
            (self.lanes, *p.shape), dtype=p.dtype, device=p.device, generator=self._generator,
        )
        if self.optimizer is None:
            return self.model._pack_bytes(uniforms < p)
        return self._record_draw(
            p, uniforms, active, baseline, self._traces[name], self._corrections[name],
        )

    def _apply_tile(
        self, p: Tensor, uniforms: Tensor, state: Tensor, active: Tensor,
        baseline: Tensor, trace: Tensor | None, correction: Tensor | None,
    ) -> Tensor:
        if trace is None or correction is None:
            matrix = self.model._pack_bytes(uniforms < p)
        else:
            matrix = self._record_draw(p, uniforms, active, baseline, trace, correction)
        return (matrix * state[:, None, :]).sum(dim=-1, dtype=torch.int32) & 255

    def _update_matrix(
        self, baseline: Tensor, state: Tensor, active: Tensor, stop_row: Tensor, _seed: int
    ) -> tuple[Tensor, Tensor]:
        updated = torch.empty_like(state)
        p, trace, correction = self._probabilities["A"], self._traces.get("A"), self._corrections.get("A")
        for rows in self._tiles:
            tile = p[rows]
            uniforms = torch.rand(
                (self.lanes, *tile.shape), dtype=p.dtype, device=p.device, generator=self._generator,
            )
            updated[:, rows] = self._tile_kernel(
                tile, uniforms, state, active, baseline,
                trace[:, rows] if trace is not None else None,
                correction[rows] if correction is not None else None,
            )
        state = torch.where(active[:, None], updated, state)
        return state, active & (_row_times_state(stop_row, state) != self.model.stop)

    @torch.no_grad()
    def score(self, target: int) -> OnlineReport:
        """Score the pending prediction once the actual next byte arrives."""
        pending = self._pending
        if pending is None:
            raise RuntimeError("score requires a pending prediction")
        if not 0 <= target <= 255:
            raise ValueError("the target must be a byte (0–255)")
        distance = self.model.bit_counts[(pending.output ^ target).to(torch.int64)]
        matched = (8 - distance) * self._alive
        reward = matched - self.timeout_penalty * pending.timed_out
        earned = self._weight * reward
        for name, trace in self._traces.items():
            gradient, correction = self._gradients[name], self._corrections[name]
            if name == "A":
                for rows in self._tiles:
                    self._credit(gradient[rows], trace[:, rows], correction[rows], earned)
            else:
                self._credit(gradient, trace, correction, earned)
        self._baseline.mul_(self.baseline_decay).add_(reward, alpha=1 - self.baseline_decay)
        self._weight.mul_(self.discount)
        if self.feedback:
            self._feedback_byte = matched
        self._scored += 1
        self._pending = None
        if self.optimizer is not None:
            self._block_ticks += 1
            if self._block_ticks == self.block_size:
                self._update_parameters()
        mean_reward, hamming_sum = torch.stack(
            (reward.mean(), (distance * self._alive).sum())
        ).tolist()
        return OnlineReport(
            step=self._scored,
            mean_reward=mean_reward,
            mean_hamming=hamming_sum / pending.count if pending.count else None,
            ensemble_hamming=(
                (pending.prediction ^ target).bit_count() if pending.prediction is not None else None
            ),
            stopped=pending.count,
            timeouts=pending.timeouts,
            reboots=pending.reboots,
            matrix_draws=pending.matrix_draws,
            max_updates=pending.cap,
            restart_probability=pending.restart_probability,
        )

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
            feedback=self.feedback, compiled=self._compiled,
        )
        errors = copy_errors = emitted = 0
        for index in range(len(data) - 1):
            observed, target = data[index], data[index + 1]
            evaluator.predict(observed)
            hamming = evaluator.score(target).ensemble_hamming
            errors += hamming if hamming is not None else 8
            emitted += hamming is not None
            copy_errors += (observed ^ target).bit_count()
        targets = len(data) - 1
        return OnlineEvaluation(errors / targets, emitted / targets, copy_errors / targets, targets)

    def state_dict(self) -> OnlineState:
        """Capture a resumable state between predictions, including partial-block credit."""
        if self._pending is not None:
            raise RuntimeError("checkpointing requires a scored-byte boundary")
        return OnlineState(
            state=self._state, alive=self._alive, feedback_byte=self._feedback_byte,
            baseline=self._baseline, weight=self._weight, traces=self._traces,
            gradients=self._gradients, generator=self._generator.get_state(),
            scored=self._scored, block_ticks=self._block_ticks,
        )

    @torch.no_grad()
    def load_state_dict(self, saved: OnlineState) -> None:
        """Restore a checkpoint after loading the corresponding model and optimizer."""
        self._state.copy_(saved["state"])
        self._alive.copy_(saved["alive"])
        self._feedback_byte.copy_(saved["feedback_byte"])
        self._baseline.copy_(saved["baseline"])
        self._weight.copy_(saved["weight"])
        for name, trace in self._traces.items():
            trace.copy_(saved["traces"][name])
            self._gradients[name].copy_(saved["gradients"][name])
        self._generator.set_state(saved["generator"])
        self._scored, self._block_ticks = saved["scored"], saved["block_ticks"]
        self._probabilities = {name: p.sigmoid() for name, p in self.model.logits.items()}

    @torch.no_grad()
    def finish(self) -> None:
        """Apply the last partial block and close the stream, ignoring any unscored forecast."""
        self._pending = None
        if self._block_ticks:
            self._update_parameters()
        self._closed = True

    def _update_parameters(self) -> None:
        assert self.optimizer is not None
        for gradient in self._gradients.values():
            gradient.mul_(-1 / (self.lanes * self._block_ticks))
        _apply_scores(self.model, self.optimizer, self._gradients)
        for name, trace in self._traces.items():
            self._gradients[name].zero_()
            trace.zero_()
        self._probabilities = {name: p.sigmoid() for name, p in self.model.logits.items()}
        self._weight.fill_(1)
        self._block_ticks = 0
