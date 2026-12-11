"""Teacher-forced next-byte training with exact Bernoulli scores."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

Backend = Literal["torch", "triton"]


@dataclass(frozen=True)
class BatchEstimate:
    """Estimated mean-objective gradients and rollout statistics."""

    gradients: dict[str, Tensor]
    loss: float
    mean_hamming: float | None
    timeouts: int
    predictions: int
    matrix_draws: int


@dataclass(frozen=True)
class _Rollout:
    state: Tensor
    output: Tensor
    timed_out: Tensor
    matrix_draws: Tensor


class RRT(nn.Module):
    """Trainable logit tensors, tied across time and inner iterations."""

    bit_weights: Tensor
    bit_counts: Tensor

    def __init__(
        self, width: int, *, stop: int = 0,
        eps_s0: float | None = None, eps_a: float | None = None,
        eps_b: float | None = None, eps_c: float | None = None,
        eps_u: float | None = None, eps_v: float | None = None,
    ) -> None:
        super().__init__()
        # For unsigned-byte products, this keeps a full dot product in int32.
        if not 1 <= width <= 32768:
            raise ValueError("width must be between 1 and 32768")
        if not 0 <= stop <= 255:
            raise ValueError("stop must be a byte (0–255)")
        self.width = width
        self.stop = stop
        self.register_buffer("bit_weights", 1 << torch.arange(8, dtype=torch.int32))
        self.register_buffer(
            "bit_counts", torch.tensor([byte.bit_count() for byte in range(256)], dtype=torch.int32)
        )

        epsilons = {"S0": eps_s0, "A": eps_a, "b": eps_b, "c": eps_c, "u": eps_u, "v": eps_v}
        vector_epsilon = 0.1 / (8 * width)
        defaults = {
            **dict.fromkeys(epsilons, vector_epsilon),
            "A": min(0.01, 1 / (8 * width**2)),
            "u": 0.01 / (8 * width),
        }
        biases = {}
        for name, epsilon in epsilons.items():
            rate = defaults[name] if epsilon is None else epsilon
            if not 0 < rate <= 0.5:
                raise ValueError(f"eps-{name.lower()} must be in (0, 0.5]")
            biases[name] = math.log1p(-rate) - math.log(rate)
        self.logits = nn.ParameterDict({
            name: nn.Parameter(torch.full(shape, -biases[name]), requires_grad=False)
            for name, shape in {
                "S0": (width, 8),
                "A": (width, width, 8),
                "b": (width, 8),
                "c": (width, 8),
                "u": (width, 8),
                "v": (width, 8),
            }.items()
        })
        self._initialize_template(biases)

    @torch.no_grad()
    def _initialize_template(self, biases: dict[str, float]) -> None:
        matrix = self.logits["A"]
        diagonal = torch.arange(self.width, device=matrix.device)
        matrix[diagonal, diagonal, 0] = biases["A"]
        self.logits["u"][-1, 0] = biases["u"]
        self.logits["v"][0, 0] = biases["v"]
        if self.stop == 0:
            # Inject into the clock, copy to the readout, and clear the clock.
            self.logits["b"][-1, 0] = biases["b"]
            matrix[-1].fill_(-biases["A"])
            if self.width > 1:
                matrix[0].fill_(-biases["A"])
                matrix[0, -1, 0] = biases["A"]
        else:
            # Preserve the designated nonzero clock value; inject into a data byte if available.
            for bit in range(8):
                if self.stop & (1 << bit):
                    self.logits["S0"][-1, bit] = biases["S0"]
            if self.width > 1:
                self.logits["b"][0, 0] = biases["b"]

    @torch.no_grad()
    def estimate(
        self,
        sequences: Tensor,
        *,
        max_updates: int,
        generator: torch.Generator,
        backend: Backend = "torch",
        matrix_seed: int = 0,
        feedback: bool = False,
        timeout_penalty: float = 1.0,
    ) -> BatchEstimate:
        """Estimate gradients for a uint8 batch of teacher-forced sequences."""
        if sequences.ndim != 2 or sequences.size(0) < 1 or sequences.size(1) < 2:
            raise ValueError("sequences must have shape (batch > 0, sequence_length >= 2)")
        if sequences.dtype != torch.uint8 or sequences.device != self.bit_weights.device:
            raise ValueError("sequences must be uint8 on the same device as the model")
        if max_updates < 0 or not math.isfinite(timeout_penalty) or timeout_penalty <= 0:
            raise ValueError("max_updates must be nonnegative and timeout_penalty positive")
        if backend not in ("torch", "triton"):
            raise ValueError(f"unknown backend: {backend}")
        if backend == "triton" and sequences.device.type != "cuda":
            raise ValueError("the Triton backend requires a CUDA device")
        if backend == "triton" and self.width > 1024:
            raise ValueError("the experimental Triton backend supports widths up to 1024")
        batch_size, length = sequences.shape
        probabilities = {name: logit.sigmoid() for name, logit in self.logits.items()}
        scores = {
            name: torch.zeros((batch_size, *p.shape), dtype=p.dtype, device=p.device)
            for name, p in probabilities.items()
        }
        gradients = {name: torch.zeros_like(p) for name, p in probabilities.items()}
        alive = torch.ones(batch_size, dtype=torch.bool, device=sequences.device)
        reward = torch.zeros(batch_size, dtype=torch.int32, device=sequences.device)
        total_cost = torch.zeros(batch_size, device=sequences.device)
        hamming_sum = torch.zeros((), dtype=torch.int64, device=sequences.device)
        predictions = torch.zeros_like(hamming_sum)
        matrix_draws = torch.zeros_like(hamming_sum)

        def draw(name: str, mask: Tensor) -> Tensor:
            return self._draw(probabilities[name], scores[name], mask, generator)

        state = draw("S0", alive)

        def update(
            state: Tensor, active: Tensor, stop_row: Tensor, seed: int
        ) -> tuple[Tensor, Tensor]:
            return self._update(
                probabilities["A"], state, active, scores["A"], stop_row, generator, backend, seed
            )

        for step in range(length - 1):
            if not bool(alive.any()):
                break
            rollout = self._rollout_byte(
                state, sequences[:, step].to(torch.int32), reward, alive, draw, update,
                max_updates=max_updates, matrix_seed=matrix_seed + step * max_updates,
            )
            state = rollout.state
            matrix_draws += rollout.matrix_draws
            completed = alive & ~rollout.timed_out
            distance = self.bit_counts[(rollout.output ^ sequences[:, step + 1]).to(torch.int64)]
            missing_byte_cost = 8 * (length - 1 - step) + timeout_penalty
            cost = distance * completed + missing_byte_cost * rollout.timed_out
            total_cost += cost
            hamming_sum += (distance * completed).sum()
            predictions += completed.sum()
            _accumulate_gradients(gradients, scores, cost)
            if feedback:
                reward = (8 - distance) * completed
            alive = completed

        prediction_count = int(predictions.item())
        return BatchEstimate(
            gradients={name: value / batch_size for name, value in gradients.items()},
            loss=float(total_cost.mean().item()),
            mean_hamming=float(hamming_sum.item()) / prediction_count if prediction_count else None,
            timeouts=int((~alive).sum().item()),
            predictions=prediction_count,
            matrix_draws=int(matrix_draws.item()),
        )

    def _rollout_byte(
        self,
        state: Tensor,
        input_byte: int | Tensor,
        reward: Tensor,
        alive: Tensor,
        draw: Callable[[str, Tensor], Tensor],
        update: Callable[[Tensor, Tensor, Tensor, int], tuple[Tensor, Tensor]],
        *,
        max_updates: int,
        matrix_seed: int = 0,
    ) -> _Rollout:
        b, c, u, v = (draw(name, alive) for name in "bcuv")
        if isinstance(input_byte, Tensor):
            input_byte = input_byte[:, None]
        injected = (state + b * input_byte + c * reward[:, None]) & 255
        state = torch.where(alive[:, None], injected, state)
        active = alive & (_row_times_state(u, state) != self.stop)
        draws = torch.zeros((), dtype=torch.int64, device=state.device)
        for iteration in range(max_updates):
            if not bool(active.any()):
                break
            draws += active.sum()
            seed = (matrix_seed + iteration) % (1 << 63)
            state, active = update(state, active, u, seed)
        return _Rollout(state, _row_times_state(v, state), active, draws)

    def _draw(
        self, p: Tensor, score: Tensor, active: Tensor, generator: torch.Generator
    ) -> Tensor:
        uniforms = torch.rand(score.shape, dtype=p.dtype, device=p.device, generator=generator)
        return self._pack_draw(p, uniforms, score, active)

    def _pack_draw(self, p: Tensor, uniforms: Tensor, score: Tensor, active: Tensor) -> Tensor:
        sampled, increment = self._sample(p, uniforms, active)
        score.add_(increment)
        return sampled

    def _sample(self, p: Tensor, uniforms: Tensor, active: Tensor) -> tuple[Tensor, Tensor]:
        bits = uniforms < p
        mask = active.reshape((-1,) + (1,) * p.ndim)
        return self._pack_bytes(bits), (bits.to(p.dtype) - p) * mask

    def _pack_bytes(self, bits: Tensor) -> Tensor:
        return (bits * self.bit_weights).sum(dim=-1, dtype=torch.int32)

    def forward(
        self,
        p: Tensor,
        uniforms: Tensor,
        state: Tensor,
        active: Tensor,
        score: Tensor,
        stop_row: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Sample one matrix, update its score, and test STOP for active trajectories."""
        matrix = self._pack_draw(p, uniforms, score, active)
        updated = (matrix * state[:, None, :]).sum(dim=-1, dtype=torch.int32) & 255
        state = torch.where(active[:, None], updated, state)
        return state, active & (_row_times_state(stop_row, state) != self.stop)

    def _update(
        self,
        p: Tensor,
        state: Tensor,
        active: Tensor,
        score: Tensor,
        stop_row: Tensor,
        generator: torch.Generator,
        backend: Backend,
        seed: int,
    ) -> tuple[Tensor, Tensor]:
        if backend == "triton":
            from ._triton import sample_matvec

            state = sample_matvec(p, state, active, score, seed)
            return state, active & (_row_times_state(stop_row, state) != self.stop)
        # Keep the seeded Generator and the variable-length loop outside the graph.
        uniforms = torch.rand(score.shape, dtype=p.dtype, device=p.device, generator=generator)
        next_state: Tensor
        still_active: Tensor
        next_state, still_active = self(p, uniforms, state, active, score, stop_row)
        return next_state, still_active


def _row_times_state(row: Tensor, state: Tensor) -> Tensor:
    return (row * state).sum(dim=-1, dtype=torch.int32) & 255


def _apply_scores(
    model: RRT, optimizer: torch.optim.Optimizer, derivatives: dict[str, Tensor]
) -> None:
    # The optimizer consumes hand-computed derivatives; there is no backward graph.
    for name, parameter in model.logits.items():
        parameter.grad = derivatives[name]
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _accumulate_gradients(
    gradients: dict[str, Tensor], scores: dict[str, Tensor], cost: Tensor
) -> None:
    # The mean of the other trajectories is independent of this one's draws.
    # Include every trajectory, with a zero cost after timeout.
    batch_size = cost.numel()
    advantage = cost - (cost.sum() - cost) / (batch_size - 1) if batch_size > 1 else cost
    for name, score in scores.items():
        weight = advantage.reshape((-1,) + (1,) * (score.ndim - 1))
        gradients[name].add_((weight * score).sum(dim=0))


def train_batch(
    model: RRT,
    optimizer: torch.optim.Optimizer,
    sequences: Tensor,
    *,
    max_updates: int,
    generator: torch.Generator,
    backend: Backend = "torch",
    matrix_seed: int = 0,
    feedback: bool = False,
    timeout_penalty: float = 1.0,
) -> BatchEstimate:
    """Estimate the batch gradient, then take one descent step."""
    estimate = model.estimate(
        sequences,
        max_updates=max_updates,
        generator=generator,
        backend=backend,
        matrix_seed=matrix_seed,
        feedback=feedback,
        timeout_penalty=timeout_penalty,
    )
    _apply_scores(model, optimizer, estimate.gradients)
    return estimate
