"""Check byte semantics, policy-gradient signs, and the CUDA kernel contract."""

import importlib.util
import unittest
from collections.abc import Sequence

import torch

from rrt.training import RRT, train_batch


def _pin(model: RRT, name: str, values: Sequence[int] | Sequence[Sequence[int]]) -> None:
    packed = torch.tensor(values, dtype=torch.int32, device=model.bit_weights.device)
    bits = (packed[..., None] & model.bit_weights) != 0
    with torch.no_grad():
        model.logits[name].copy_(torch.where(bits, 100.0, -100.0))


class TestTraining(unittest.TestCase):
    def test_s1_s2_modular_updates_and_delayed_feedback(self) -> None:
        model = RRT(2)
        _pin(model, "S0", [250, 0])
        _pin(model, "b", [3, 1])
        _pin(model, "c", [5, 0])
        _pin(model, "u", [0, 1])
        _pin(model, "v", [1, 0])
        _pin(model, "A", [[2, 7], [0, 0]])
        batch = torch.tensor([[3, 27, 229]], dtype=torch.uint8)
        estimate = model.estimate(
            batch, max_updates=1, generator=torch.Generator().manual_seed(9), feedback=True
        )
        self.assertEqual((estimate.loss, estimate.timeouts), (0.0, 0))
        self.assertEqual((estimate.predictions, estimate.matrix_draws), (2, 2))
        without_feedback = model.estimate(
            batch, max_updates=1, generator=torch.Generator().manual_seed(9)
        )
        self.assertEqual(without_feedback.loss, 3.0)

    def test_s2_timeout_includes_missed_targets(self) -> None:
        model = RRT(1)
        _pin(model, "S0", [1])
        _pin(model, "A", [[1]])
        for name, value in (("b", 0), ("c", 0), ("u", 1), ("v", 1)):
            _pin(model, name, [value])
        batch = torch.tensor([[0, 1, 2]], dtype=torch.uint8)
        estimate = model.estimate(batch, max_updates=2, generator=torch.Generator().manual_seed(1))
        self.assertEqual((estimate.loss, estimate.timeouts), (17.0, 1))
        self.assertEqual((estimate.predictions, estimate.matrix_draws), (0, 2))
        self.assertIsNone(estimate.mean_hamming)

    def test_s3_readout_gradient_and_descent(self) -> None:
        model = RRT(1)
        _pin(model, "S0", [1])
        for name in ("b", "c", "u", "v"):
            _pin(model, name, [0])
        with torch.no_grad():
            model.logits["v"][0, 0] = 0.0
        batch = torch.tensor([[0, 1]] * 1024, dtype=torch.uint8)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        estimate = train_batch(
            model, optimizer, batch, max_updates=0, generator=torch.Generator().manual_seed(7)
        )
        self.assertEqual((estimate.predictions, estimate.matrix_draws), (1024, 0))
        self.assertAlmostEqual(estimate.gradients["v"][0, 0].item(), -0.25, delta=0.01)
        self.assertEqual(estimate.gradients["A"].abs().sum().item(), 0)
        self.assertGreater(model.logits["v"][0, 0].item(), 0)

    def test_s3_initial_state_receives_both_step_costs(self) -> None:
        model = RRT(1)
        for name in ("S0", "b", "c", "u"):
            _pin(model, name, [0])
        _pin(model, "v", [1])
        with torch.no_grad():
            model.logits["S0"][0, 0] = 0.0
        batch = torch.tensor([[0, 1, 1]] * 1024, dtype=torch.uint8)
        estimate = model.estimate(batch, max_updates=0, generator=torch.Generator().manual_seed(4))
        self.assertAlmostEqual(estimate.gradients["S0"][0, 0].item(), -0.5, delta=0.02)

    def test_s4_compiled_update_matches_eager_with_same_seed(self) -> None:
        model = RRT(2)
        _pin(model, "S0", [1, 0])
        _pin(model, "b", [3, 1])
        _pin(model, "u", [0, 1])
        with torch.no_grad():
            model.logits["A"][-1].fill_(-100.0)
        batch = torch.tensor([[1, 2, 3], [0, 2, 4]], dtype=torch.uint8)
        eager = model.estimate(batch, max_updates=2, generator=torch.Generator().manual_seed(5))

        # Check full graph capture without requiring a native compiler in the test environment.
        model.compile(backend="aot_eager", fullgraph=True)
        compiled = model.estimate(batch, max_updates=2, generator=torch.Generator().manual_seed(5))
        self.assertGreater(compiled.matrix_draws, 0)
        self.assertEqual(compiled.matrix_draws, eager.matrix_draws)
        self.assertEqual(compiled.loss, eager.loss)
        self.assertEqual(compiled.timeouts, eager.timeouts)
        for name, gradient in eager.gradients.items():
            torch.testing.assert_close(compiled.gradients[name], gradient)

    @unittest.skipUnless(
        torch.cuda.is_available() and importlib.util.find_spec("triton") is not None,
        "requires CUDA and Triton",
    )
    def test_s4_triton_consumes_the_bits_that_it_scores(self) -> None:
        from rrt._triton import sample_matvec

        probabilities = torch.full((3, 3, 8), 0.5, device="cuda")
        scores = torch.zeros((2, 3, 3, 8), device="cuda")
        state = torch.tensor([[5, 71, 200], [7, 8, 9]], dtype=torch.int32, device="cuda")
        active = torch.tensor([True, False], device="cuda")
        output = sample_matvec(probabilities, state, active, scores, seed=12345)
        bits = (scores[0] + probabilities).to(torch.int32)
        self.assertTrue(bool((scores[0].abs() == 0.5).all()))
        weights = 1 << torch.arange(8, dtype=torch.int32, device="cuda")
        matrix = (bits * weights).sum(dim=-1, dtype=torch.int32)
        expected = (matrix * state[0]).sum(dim=-1, dtype=torch.int32) & 255
        torch.testing.assert_close(output[0], expected)
        torch.testing.assert_close(output[1], state[1])
        self.assertEqual(scores[1].abs().sum().item(), 0)
