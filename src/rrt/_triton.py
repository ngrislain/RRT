"""Fuse a matrix draw, a modular matvec, and its score accumulation on CUDA."""

import torch

# Triton is a Linux-only dependency in this project and has no type stubs.
import triton  # type: ignore[import-not-found,import-untyped,unused-ignore]
import triton.language as tl  # type: ignore[import-not-found,import-untyped,unused-ignore]
from torch import Tensor


@triton.jit  # type: ignore[untyped-decorator,unused-ignore]
# Triton's JIT infers the runtime pointer and scalar types.
def _matrix_draw(  # type: ignore[no-untyped-def,unused-ignore]
    probabilities,
    state,
    active,
    scores,
    output,
    seed,
    width: tl.constexpr,
    columns_per_program: tl.constexpr,
) -> None:
    row = tl.program_id(0) % width
    trajectory = tl.program_id(0) // width
    columns = tl.arange(0, columns_per_program)
    bits = tl.arange(0, 8)
    if tl.load(active + trajectory):
        entry = (row * width + columns[:, None]) * 8 + bits[None, :]
        valid = columns[:, None] < width
        # Each visited matrix has a separate seed. Offsets distinguish its
        # trajectories, rows, columns and bit positions.
        offsets = trajectory.to(tl.int64) * width * width * 8 + entry
        p = tl.load(probabilities + entry, valid, other=0)
        drawn = (tl.rand(seed, offsets) < p).to(tl.int32)
        score = tl.load(scores + offsets, valid, other=0)
        tl.store(scores + offsets, score + drawn - p, valid)
        coefficients = tl.sum(drawn << bits[None, :], axis=1)
        vector = tl.load(state + trajectory * width + columns, columns < width, other=0)
        value = tl.sum(coefficients * vector, axis=0) & 255
    else:
        value = tl.load(state + trajectory * width + row)
    tl.store(output + trajectory * width + row, value)


def sample_matvec(
    probabilities: Tensor, state: Tensor, active: Tensor, scores: Tensor, seed: int
) -> Tensor:
    """Apply independently sampled matrices to active rows and add their scores."""
    batch_size, width = state.shape
    output = torch.empty_like(state)
    _matrix_draw[(batch_size * width,)](
        probabilities, state, active, scores, output, seed, width, triton.next_power_of_2(width)
    )
    return output
