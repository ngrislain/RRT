"""Trainable byte-state parameters and Bernoulli sampling primitives."""

import math

import torch
from torch import Tensor, nn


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

    def _sample(self, p: Tensor, uniforms: Tensor, active: Tensor) -> tuple[Tensor, Tensor]:
        bits = uniforms < p
        mask = active.reshape((-1,) + (1,) * p.ndim)
        return self._pack_bytes(bits), (bits.to(p.dtype) - p) * mask

    def _pack_bytes(self, bits: Tensor) -> Tensor:
        return (bits * self.bit_weights).sum(dim=-1, dtype=torch.int32)


def _row_times_state(row: Tensor, state: Tensor) -> Tensor:
    return (row * state).sum(dim=-1, dtype=torch.int32) & 255
