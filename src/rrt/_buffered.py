"""Parallel matrix rounds on a buffered stream with lane-local byte cursors."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from . import DEADLINE_GRACE_ROUNDS
from .training import RRT, _row_times_state

VECTOR_NAMES = ("S0", "b", "c", "u", "v")


class _Lanes(NamedTuple):
    position: Tensor
    state: Tensor
    feedback: Tensor
    stop: Tensor
    readout: Tensor
    fresh: Tensor


@dataclass(frozen=True)
class BufferedRollout:
    """Predictions, carried state, and joint scores at a block boundary."""

    origin: Tensor
    position: Tensor
    entered: Tensor
    state: Tensor
    feedback: Tensor
    outputs: Tensor
    matrix_draws: Tensor
    scores: dict[str, Tensor]
    rounds: int


class BufferedScheduler:
    """Advance all lanes one matrix round at a time without a per-byte barrier."""

    def __init__(self, model: RRT, tiles: tuple[slice, ...]) -> None:
        self._model = model
        self._tiles = tiles
        self._prepare = torch.compile(self._prepare_lanes, fullgraph=True)
        self._multiply = torch.compile(self._apply_tile, fullgraph=True)
        self._advance = torch.compile(self._record_outputs, fullgraph=True)

    def _prepare_lanes(
        self, lanes: _Lanes, columns: Tensor, observed: Tensor, reboot: Tensor,
        running: Tensor, p: Tensor, uniforms: Tensor, scores: Tensor | None,
    ) -> tuple[_Lanes, Tensor]:
        entering = lanes.fresh & running
        position = lanes.position.clamp_max(observed.numel() - 1)
        booting = entering & reboot[position, columns]
        draws = uniforms < p[:, None]
        initial, b, c, u, v = self._model._pack_bytes(draws).unbind()
        if scores is not None:
            used = torch.stack((booting, entering, entering, entering, entering))
            scores.add_(((draws.to(p.dtype) - p[:, None]) * used[..., None, None]).sum(dim=1))
        feedback = torch.where(booting, 0, lanes.feedback)
        prior = torch.where(booting[:, None], initial, lanes.state)
        injected = (prior + b * observed[position, None] + c * feedback[:, None]) & 255
        state = torch.where(entering[:, None], injected, lanes.state)
        stop = torch.where(entering[:, None], u, lanes.stop)
        readout = torch.where(entering[:, None], v, lanes.readout)
        needs_matrix = running & (_row_times_state(stop, state) != self._model.stop)
        return _Lanes(lanes.position, state, feedback, stop, readout, entering), needs_matrix

    def _apply_tile(
        self, p: Tensor, uniforms: Tensor, state: Tensor, active: Tensor, scores: Tensor | None,
    ) -> Tensor:
        if scores is None:
            matrix = self._model._pack_bytes(uniforms < p)
        else:
            matrix, increment = self._model._sample(p, uniforms, active)
            scores.add_(increment.sum(dim=0))
        return (matrix * state[:, None, :]).sum(dim=-1, dtype=torch.int32) & 255

    def _record_outputs(
        self, lanes: _Lanes, columns: Tensor, targets: Tensor, running: Tensor,
        updated: Tensor, applied: Tensor, outputs: Tensor, matrix_draws: Tensor,
        *, feedback: bool,
    ) -> _Lanes:
        state = torch.where(applied[:, None], updated, lanes.state)
        emits = running & (_row_times_state(lanes.stop, state) == self._model.stop)
        position = lanes.position.clamp_max(targets.numel() - 1)
        byte = _row_times_state(lanes.readout, state)
        outputs[position, columns] = torch.where(emits, byte, outputs[position, columns])
        matrix_draws[position, columns] += applied
        value = lanes.feedback
        if feedback:
            matches = 8 - self._model.bit_counts[(byte ^ targets[position]).to(torch.int64)]
            value = torch.where(emits, matches, value)
        return _Lanes(lanes.position + emits, state, value, lanes.stop, lanes.readout, emits)

    def rollout(
        self, data: Tensor, reboot: Tensor, state: Tensor, alive: Tensor, previous_feedback: Tensor,
        probabilities: Mapping[str, Tensor], generator: torch.Generator, *, feedback: bool,
        train: bool, max_rounds: int,
    ) -> BufferedRollout:
        """Run an observed window until its deadline and collect its actual draws."""
        targets = data[1:]
        horizon, count = reboot.shape
        ticks = torch.arange(horizon, device=state.device)
        columns = torch.arange(count, device=state.device)
        first_boot = torch.where(reboot, ticks[:, None], horizon).min(dim=0).values
        origin = torch.where(alive, 0, first_boot)
        participants = origin < horizon
        entered = origin
        lanes = _Lanes(origin, state, previous_feedback, torch.zeros_like(state), state, participants)
        outputs = state.new_full((horizon, count), -1)
        matrix_draws = state.new_zeros((horizon, count), dtype=torch.int64)
        p = torch.stack([probabilities[name] for name in VECTOR_NAMES])
        vector_scores = torch.zeros_like(p) if train else None
        a = probabilities["A"]
        a_scores = torch.zeros_like(a) if train else None
        vector_shape = (len(VECTOR_NAMES), count, self._model.width, 8)
        rounds, deadline = 0, max_rounds
        first_finished = False
        running = participants
        while True:
            uniforms = torch.rand(vector_shape, device=p.device, dtype=p.dtype, generator=generator)
            lanes, needs_matrix = self._prepare(
                lanes, columns, data[:-1], reboot, running, p, uniforms, vector_scores,
            )
            entered = torch.where(lanes.fresh, lanes.position + 1, entered)
            if rounds < deadline:
                applied = needs_matrix
                updated = torch.empty_like(state)
                for rows in self._tiles:
                    tile = a[rows]
                    matrix_uniforms = torch.rand(
                        (count, *tile.shape), device=a.device, dtype=a.dtype, generator=generator,
                    )
                    updated[:, rows] = self._multiply(
                        tile, matrix_uniforms, lanes.state, applied,
                        None if a_scores is None else a_scores[rows],
                    )
            else:
                applied = torch.zeros_like(needs_matrix)
                updated = lanes.state
            lanes = self._advance(
                lanes, columns, targets, running, updated, applied, outputs, matrix_draws,
                feedback=feedback,
            )
            running = running & (lanes.position < horizon)
            did_draw, did_emit, any_running, any_finished = torch.stack((
                applied.any(), lanes.fresh.any(), running.any(), (participants & (lanes.position == horizon)).any(),
            )).tolist()
            rounds += int(did_draw)
            if any_finished and not first_finished:
                first_finished = True
                deadline = min(deadline, rounds + DEADLINE_GRACE_ROUNDS)
            # An initial STOP takes no matrix round, including when the budget is zero.
            if not any_running or not (did_emit or did_draw):
                break
        scores = {}
        if vector_scores is not None and a_scores is not None:
            scores = dict(zip(VECTOR_NAMES, vector_scores.unbind(), strict=True))
            scores["A"] = a_scores
        return BufferedRollout(
            origin, lanes.position, entered, lanes.state, lanes.feedback,
            outputs, matrix_draws, scores, rounds,
        )
