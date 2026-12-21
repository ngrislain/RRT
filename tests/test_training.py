"""Check byte semantics, buffered deadlines, and joint reward credit."""

import unittest
from collections.abc import Sequence
from functools import partial
from unittest.mock import patch

import torch

from rrt.online import OnlineTrainer, parse_schedule
from rrt.training import RRT

_compile_reference = partial(torch.compile, backend="aot_eager")


def _pin(model: RRT, name: str, values: Sequence[int] | Sequence[Sequence[int]]) -> None:
    packed = torch.tensor(values, dtype=torch.int32, device=model.bit_weights.device)
    bits = (packed[..., None] & model.bit_weights) != 0
    with torch.no_grad():
        model.logits[name].copy_(torch.where(bits, 100.0, -100.0))


class TestTraining(unittest.TestCase):
    def setUp(self) -> None:
        # Keep arithmetic tests fast and device independent. A separate test
        # checks that the same kernels capture full graphs.
        compiler = patch("rrt._buffered.torch.compile", side_effect=lambda kernel, **_: kernel)
        compiler.start()
        self.addCleanup(compiler.stop)

    def test_s13_fast_lane_finishes_without_waiting_and_slow_lane_gets_grace(self) -> None:
        model = RRT(1)
        for name, value in (("S0", [1]), ("A", [[1]]), ("b", [0]), ("c", [0]), ("u", [1]), ("v", [1])):
            _pin(model, name, value)
        trainer = OnlineTrainer(
            model, None, generator=torch.Generator().manual_seed(3),
            lanes=2, block_size=2,
            max_updates=parse_schedule("30", int), restart_probability=parse_schedule("1e-12", float),
        )
        state = trainer.state_dict()
        state["scored"] = 1
        state["state"][:, 0] = torch.tensor([0, 1], dtype=torch.int32)
        state["alive"].fill_(True)
        trainer.load_state_dict(state)

        first, second = trainer.score_block(b"\0\0\0")

        self.assertEqual((first.stopped, first.timeouts, first.mean_reward, first.matrix_draws), (1, 1, 3.5, 34))
        self.assertEqual((second.stopped, second.timeouts, second.mean_reward, second.matrix_draws), (1, 0, 4, 0))
        self.assertEqual(second.block_rounds, 34)
        self.assertEqual(trainer.state_dict()["alive"].tolist(), [True, False])

    def test_s13_hard_deadline_terminates_when_every_lane_stalls(self) -> None:
        model = RRT(1)
        for name, value in (("S0", [1]), ("A", [[1]]), ("b", [0]), ("c", [0]), ("u", [1]), ("v", [1])):
            _pin(model, name, value)
        trainer = OnlineTrainer(
            model, None, generator=torch.Generator().manual_seed(1), lanes=2, block_size=2,
            max_updates=parse_schedule("2", int), restart_probability=parse_schedule("1", float),
        )
        first, second = trainer.score_block(b"\0\0\0")
        self.assertEqual((first.stopped, first.timeouts, first.mean_reward, first.matrix_draws), (0, 2, -1, 8))
        self.assertEqual((second.mean_reward, second.block_rounds), (0, 4))

    def test_s13_buffered_feedback_uses_the_observed_target_before_the_next_forecast(self) -> None:
        model = RRT(2)
        for name, value in (
            ("S0", [250, 0]), ("b", [3, 1]), ("c", [5, 0]),
            ("u", [0, 1]), ("v", [1, 0]), ("A", [[2, 7], [0, 0]]),
        ):
            _pin(model, name, value)
        trainer = OnlineTrainer(
            model, None, generator=torch.Generator().manual_seed(1), lanes=2, block_size=2,
            max_updates=parse_schedule("1", int),
            restart_probability=parse_schedule("1e-12", float), feedback=True,
        )
        data = bytes((3, 27, 229))
        first, second = trainer.score_block(data)
        self.assertEqual((first.ensemble_hamming, second.ensemble_hamming, second.block_rounds), (0, 0, 2))
        self.assertEqual(trainer.state_dict()["state"].tolist(), [[229, 0], [229, 0]])
        evaluation = trainer.evaluate(data, seed=9)
        self.assertEqual(
            (evaluation.loss, evaluation.coverage, evaluation.copy_loss, evaluation.targets), (0, 1, 4.5, 2),
        )
        self.assertEqual(trainer.state_dict()["scored"], 2)

    def test_s13_joint_gradient_accounts_for_a_fast_lane_ending_another_lane(self) -> None:
        # A zero clock stops immediately. An initial clock of 64 needs 64
        # matrices and misses the deadline if the other lane stops immediately.
        model = RRT(2)
        for name, value in (
            ("S0", [0, 1]), ("A", [[1, 255], [0, 1]]), ("b", [0, 0]),
            ("c", [0, 0]), ("u", [1, 0]), ("v", [0, 0]),
        ):
            _pin(model, name, value)
        bit = model.logits["S0"][0, 6]
        bit.fill_(-1.0986122886681098)  # Logit of 1/4.
        starting_logit, p = bit.item(), bit.sigmoid().item()
        sampled_gradients: dict[tuple[bool, ...], float] = {}
        for seed in range(100):
            generator = torch.Generator().manual_seed(seed)
            torch.rand((1, 2), generator=generator)  # The block's scheduled reboot coins.
            uniforms = torch.rand((5, 2, 2, 8), generator=generator)
            slow = tuple(uniforms[0, :, 0, 6].lt(p).tolist())
            if slow in sampled_gradients:
                continue
            bit.fill_(starting_logit)
            trainer = OnlineTrainer(
                model, torch.optim.SGD(model.parameters(), lr=1.0),
                generator=generator.manual_seed(seed), lanes=2, block_size=1,
                max_updates=parse_schedule("64", int), restart_probability=parse_schedule("1", float),
            )
            (report,) = trainer.score_block(b"\0\0")
            self.assertEqual(report.timeouts, int(slow[0] != slow[1]))
            sampled_gradients[slow] = bit.item() - starting_logit
            if len(sampled_gradients) == 4:
                break
        self.assertEqual(len(sampled_gradients), 4)
        expected = sum(
            p**sum(slow) * (1 - p)**(2 - sum(slow)) * gradient
            for slow, gradient in sampled_gradients.items()
        )
        # Mean reward is 8 - 9 p (1-p). An independent-lane gradient misses
        # the effect of the other lane's bit on whether its peer times out.
        self.assertAlmostEqual(expected, -9 * (1 - 2 * p) * p * (1 - p), places=6)

    def test_s13_compiled_buffered_rollout_matches_eager_with_same_seed(self) -> None:
        reports = []
        logits = []
        for compiler in (torch.compile, _compile_reference):
            model = RRT(2)
            with patch("rrt._buffered.torch.compile", compiler):
                trainer = OnlineTrainer(
                    model, torch.optim.SGD(model.parameters(), lr=0.01),
                    generator=torch.Generator().manual_seed(3), lanes=4, block_size=4,
                    max_updates=parse_schedule("4", int), restart_probability=parse_schedule("0.25", float),
                    feedback=True,
                )
            reports.append(trainer.score_block(b"aaaab"))
            logits.append(model.state_dict())
        self.assertEqual(reports[0], reports[1])
        torch.testing.assert_close(logits[0], logits[1])

    def test_s12_heldout_resamples_matrix_and_readout_each_byte(self) -> None:
        for tensor, bit in (("A", (0, 1, 0)), ("v", (0, 0))):
            with self.subTest(tensor=tensor):
                model = RRT(2)
                for name, values in (
                    ("S0", [0, 0]), ("b", [0, 1]), ("c", [0, 0]),
                    ("u", [0, 1]), ("v", [1, 0]),
                ):
                    _pin(model, name, values)
                _pin(model, "A", [[0, 1], [0, 0]])
                model.logits[tensor][bit] = 0  # Only this bit is stochastic.
                trainer = OnlineTrainer(
                    model, None, generator=torch.Generator().manual_seed(1),
                    lanes=1, block_size=1, max_updates=parse_schedule("1", int),
                    restart_probability=parse_schedule("0.00001", float),
                )
                data = b"\x01" * 65
                result = trainer.evaluate(data, seed=7)
                # Reusing one draw would produce either all correct bytes or all one-bit errors.
                self.assertEqual(result.coverage, 1)
                self.assertGreater(result.loss, 0)
                self.assertLess(result.loss, 1)
                self.assertEqual(trainer.evaluate(data, seed=7), result)

    def test_s12_heldout_abstentions_are_charged_and_training_lane_is_untouched(self) -> None:
        model = RRT(1)
        for name, value in (("S0", 1), ("b", 0), ("c", 0), ("u", 1), ("v", 1)):
            _pin(model, name, [value])
        trainer = OnlineTrainer(
            model, torch.optim.SGD(model.parameters(), lr=0.01),
            generator=torch.Generator().manual_seed(1), lanes=1, block_size=1,
            max_updates=parse_schedule("0", int), restart_probability=parse_schedule("1", float),
        )
        result = trainer.evaluate(b"\x00\x00\xff", seed=7)
        self.assertEqual((result.loss, result.coverage, result.copy_loss, result.targets), (8, 0, 4, 2))
        self.assertEqual(trainer.state_dict()["scored"], 0)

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
        trainer._buffered._tiles = (slice(0, 1), slice(1, 2), slice(2, 3))
        (report,) = trainer.score_block(bytes((3, 15)))
        self.assertEqual((report.mean_reward, report.matrix_draws, report.ensemble_hamming), (8, 2, 0))

    def test_s7_timeout_idles_until_scheduled_reboot(self) -> None:
        model = RRT(1)
        for name, value in (("S0", 1), ("A", 0), ("b", 0), ("c", 0), ("u", 1), ("v", 1)):
            _pin(model, name, [[value]] if name == "A" else [value])
        trainer = OnlineTrainer(
            model, torch.optim.SGD(model.parameters(), lr=0.01),
            generator=torch.Generator().manual_seed(1), lanes=2, block_size=1,
            max_updates=parse_schedule("0:0,2:1", int),
            restart_probability=parse_schedule("0:0.00001,2:1", float),
        )
        (timeout,) = trainer.score_block(b"\0\0")
        self.assertEqual((timeout.mean_reward, timeout.timeouts, timeout.matrix_draws), (-1, 2, 0))
        (idle,) = trainer.score_block(b"\0\0")
        self.assertEqual((idle.mean_reward, idle.timeouts, idle.reboots), (0, 0, 0))
        (restarted,) = trainer.score_block(b"\0\0")
        self.assertEqual((restarted.mean_reward, restarted.stopped, restarted.matrix_draws), (8, 2, 2))
        self.assertEqual((restarted.max_updates, restarted.restart_probability), (1, 1.0))

    def test_s7_discounted_return_credits_initial_state_across_bytes(self) -> None:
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
        first, second = trainer.score_block(b"\0\1\0")
        bit = second.ensemble_hamming
        assert bit is not None
        self.assertEqual(first.ensemble_hamming, 1 - bit)
        gradient = (first.mean_reward + 0.5 * second.mean_reward) * (bit - 0.5) / 2
        self.assertAlmostEqual(model.logits["S0"][0, 0].item(), 0.1 * gradient, places=6)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))
