"""Check byte semantics, policy-gradient signs, and the CUDA kernel contract."""

import importlib.util
import unittest
from collections.abc import Sequence

import torch

from rrt.online import OnlineTrainer, parse_schedule
from rrt.training import RRT, train_batch


def _pin(model: RRT, name: str, values: Sequence[int] | Sequence[Sequence[int]]) -> None:
    packed = torch.tensor(values, dtype=torch.int32, device=model.bit_weights.device)
    bits = (packed[..., None] & model.bit_weights) != 0
    with torch.no_grad():
        model.logits[name].copy_(torch.where(bits, 100.0, -100.0))


class TestTraining(unittest.TestCase):
    def test_s12_history_shift_keeps_copy_path_and_stop_stable(self) -> None:
        model = RRT(5, history_depth=2)
        self.assertEqual(list(model.logits), ["v"])
        torch.testing.assert_close(model.logits["v"].sigmoid(), torch.full((2, 8), 0.02))
        _pin(model, "v", [1, 2])
        trainer = OnlineTrainer(
            model, torch.optim.SGD(model.parameters(), lr=0.01),
            generator=torch.Generator().manual_seed(1), lanes=2, block_size=8,
            max_updates=parse_schedule("0:1,4:0", int),
            restart_probability=parse_schedule("0.00001", float),
        )
        for byte, expected, draws in ((90, 90, 2), (150, 240, 2), (90, 164, 2), (0, 164, 0)):
            self.assertEqual(trainer.predict(byte), expected)
            report = trainer.score(expected)
            self.assertEqual((report.mean_reward, report.stopped, report.matrix_draws), (8, 2, draws))
        self.assertIsNone(trainer.predict(1))
        self.assertEqual(trainer.score(0).timeouts, 2)

    def test_s12_readout_score_does_not_receive_later_rewards(self) -> None:
        model = RRT(3, history_depth=1)
        _pin(model, "v", [0])
        model.logits["v"][0, 0] = 0
        trainer = OnlineTrainer(
            model, torch.optim.SGD(model.parameters(), lr=0.1),
            generator=torch.Generator().manual_seed(4), lanes=1, block_size=2,
            max_updates=parse_schedule("1", int), restart_probability=parse_schedule("0.00001", float),
            baseline_decay=0,
        )
        self.assertEqual(trainer.predict(1), 1)
        self.assertEqual(trainer.score(254).mean_reward, 0)
        prediction = trainer.predict(254)
        assert prediction is not None
        report = trainer.score(255)
        direction = report.mean_reward * (prediction - 254 - 0.5) / 2
        self.assertAlmostEqual(model.logits["v"][0, 0].item(), 0.1 * direction, places=6)

    def test_s12_fixed_windows_predict_with_independent_history(self) -> None:
        model = RRT(3, history_depth=1)
        _pin(model, "v", [1])
        data = torch.tensor([[3, 7, 10], [11, 17, 28]], dtype=torch.uint8)
        estimate = model.estimate(data, max_updates=1, generator=torch.Generator().manual_seed(8))
        self.assertEqual((estimate.predictions, estimate.matrix_draws, estimate.timeouts), (4, 4, 0))
        self.assertEqual(estimate.loss, ((3 ^ 7).bit_count() + (11 ^ 17).bit_count()) / 2)

    def test_s11_initialization_applies_each_epsilon_to_template_bits(self) -> None:
        epsilons = {"S0": 0.01, "A": 0.02, "b": 0.03, "c": 0.04, "u": 0.005, "v": 0.05}
        model = RRT(
            3, eps_s0=epsilons["S0"], eps_a=epsilons["A"], eps_b=epsilons["b"],
            eps_c=epsilons["c"], eps_u=epsilons["u"], eps_v=epsilons["v"],
        )
        template = {
            "S0": [0, 0, 0],
            "A": [[0, 0, 1], [0, 1, 0], [0, 0, 0]],
            "b": [0, 0, 1],
            "c": [0, 0, 0],
            "u": [0, 0, 1],
            "v": [1, 0, 0],
        }
        for name, values in template.items():
            bits = (torch.tensor(values)[..., None] & model.bit_weights) != 0
            epsilon = epsilons[name]
            torch.testing.assert_close(
                model.logits[name].sigmoid(), torch.where(bits, 1 - epsilon, epsilon)
            )

    def test_s11_auto_noise_scales_with_width(self) -> None:
        model = RRT(32)
        self.assertAlmostEqual(model.logits["A"][-1, 0, 0].sigmoid().item(), 1 / (8 * 32**2))
        self.assertAlmostEqual(model.logits["v"][0, 0].sigmoid().item(), 1 - 0.1 / (8 * 32))
        self.assertAlmostEqual(model.logits["u"][0, 0].sigmoid().item(), 0.01 / (8 * 32))
        with self.assertRaisesRegex(ValueError, "eps-a"):
            RRT(32, eps_a=0)

    def test_s10_matrix_row_tiles_use_the_same_pre_update_state(self) -> None:
        model = RRT(3)
        _pin(model, "S0", [250, 0, 0])
        _pin(model, "b", [3, 1, 1])
        _pin(model, "c", [0, 0, 0])
        _pin(model, "u", [0, 0, 1])
        _pin(model, "v", [0, 1, 0])
        _pin(model, "A", [[2, 7, 0], [5, 0, 0], [0, 0, 0]])
        trainer = OnlineTrainer(
            model, torch.optim.SGD(model.parameters(), lr=0.01),
            generator=torch.Generator().manual_seed(1), lanes=2, block_size=2,
            max_updates=parse_schedule("1", int), restart_probability=parse_schedule("1", float),
        )
        trainer._tiles = (slice(0, 1), slice(1, 2), slice(2, 3))
        self.assertEqual(trainer.predict(3), 15)
        report = trainer.score(15)
        self.assertEqual((report.mean_reward, report.matrix_draws), (8, 2))

    def test_s7_online_baseline_credits_only_current_draw_without_autograd(self) -> None:
        model = RRT(1)
        for name, value in (("S0", 1), ("b", 0), ("c", 0), ("u", 0), ("v", 0)):
            _pin(model, name, [value])
        model.logits["v"][0, 0] = 0
        trainer = OnlineTrainer(
            model, torch.optim.SGD(model.parameters(), lr=0.1),
            generator=torch.Generator().manual_seed(4), lanes=1, block_size=4,
            max_updates=parse_schedule("0", int), restart_probability=parse_schedule("0.00001", float),
            discount=0.5, baseline_decay=0,
        )
        first_bit = trainer.predict(0)
        first = trainer.score(1)
        second_bit = trainer.predict(1)
        second = trainer.score(0)
        trainer.predict(1)
        trainer.finish()
        assert first_bit is not None and second_bit is not None
        z0, z1 = first_bit - 0.5, second_bit - 0.5
        direction = first.mean_reward * z0 + 0.5 * (
            second.mean_reward * (z0 + z1) - first.mean_reward * z1
        )
        self.assertAlmostEqual(model.logits["v"][0, 0].item(), 0.1 * direction / 2, places=6)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))

    def test_s7_timeout_idles_until_scheduled_reboot(self) -> None:
        model = RRT(1)
        for name, value in (("S0", 1), ("A", 0), ("b", 0), ("c", 0), ("u", 1), ("v", 1)):
            _pin(model, name, [[value]] if name == "A" else [value])
        trainer = OnlineTrainer(
            model, torch.optim.SGD(model.parameters(), lr=0.01),
            generator=torch.Generator().manual_seed(1), lanes=2, block_size=8,
            max_updates=parse_schedule("0:0,2:1", int),
            restart_probability=parse_schedule("0:0.00001,2:1", float),
        )
        self.assertIsNone(trainer.predict(0))
        timeout = trainer.score(0)
        self.assertEqual((timeout.mean_reward, timeout.timeouts, timeout.matrix_draws), (-1, 2, 0))
        self.assertIsNone(trainer.predict(0))
        idle = trainer.score(0)
        self.assertEqual((idle.mean_reward, idle.timeouts, idle.reboots), (0, 0, 0))
        self.assertEqual(trainer.predict(0), 0)
        restarted = trainer.score(0)
        self.assertEqual((restarted.mean_reward, restarted.stopped, restarted.matrix_draws), (8, 2, 2))
        self.assertEqual((restarted.max_updates, restarted.restart_probability), (1, 1.0))
        trainer.finish()

    def test_s7_discounted_trace_credits_initial_state_across_bytes(self) -> None:
        model = RRT(1)
        for name, value in (("S0", 0), ("b", 0), ("c", 0), ("u", 0), ("v", 1)):
            _pin(model, name, [value])
        with torch.no_grad():
            model.logits["S0"][0, 0] = 0.0
        trainer = OnlineTrainer(
            model, torch.optim.SGD(model.parameters(), lr=0.1),
            generator=torch.Generator().manual_seed(4), lanes=1, block_size=2,
            max_updates=parse_schedule("0", int),
            restart_probability=parse_schedule("0.00001", float),
            discount=0.5, baseline_decay=0.0,
        )
        bit = trainer.predict(0)
        assert bit is not None
        first = trainer.score(1)
        self.assertEqual(first.ensemble_hamming, 1 - bit)
        self.assertEqual(model.logits["S0"][0, 0].item(), 0)
        self.assertEqual(trainer.predict(1), bit)
        second = trainer.score(0)
        gradient = (first.mean_reward + 0.5 * second.mean_reward) * (bit - 0.5) / 2
        self.assertAlmostEqual(model.logits["S0"][0, 0].item(), 0.1 * gradient, places=6)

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
