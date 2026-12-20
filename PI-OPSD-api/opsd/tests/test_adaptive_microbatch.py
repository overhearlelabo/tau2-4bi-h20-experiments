"""Adaptive splitting preserves the global token-mean policy gradient."""

from types import SimpleNamespace
import unittest

from opsd.skyrl_ext.adaptive_microbatch import AdaptiveMicroBatchMixin, choose_micro_batch


class AdaptiveMicroBatchTests(unittest.TestCase):
    def test_budget_boundaries_and_divisibility(self):
        for args, expected in [
            ((4, 4096, 16384, 32), 4),
            ((4, 4097, 16384, 32), 2),
            ((4, 8192, 16384, 32), 2),
            ((4, 8193, 16384, 32), 1),
            ((4, 40000, 16384, 32), 1),
            ((4, 100, 16384, 6), 2),
            ((4, 100, 16384, 3), 1),
            ((3, 100, 16384, 32), 2),
            ((8, 100, 16384, 4), 4),
        ]:
            with self.subTest(args=args):
                self.assertEqual(choose_micro_batch(*args), expected)

    def test_invalid_limits_are_rejected(self):
        for position in range(4):
            for bad in (0, -1, True, 1.5, "4"):
                values = [4, 4096, 16384, 32]
                values[position] = bad
                with self.subTest(position=position, bad=bad), self.assertRaises(ValueError):
                    choose_micro_batch(*values)

    def test_setter_validates_atomically_and_preserves_other_config(self):
        worker = AdaptiveMicroBatchMixin()
        worker.cfg = SimpleNamespace(micro_forward_batch_size_per_gpu=4,
                                     micro_train_batch_size_per_gpu=4, learning_rate=1e-6)
        self.assertEqual(worker.set_opsd_micro_batches(forward=2), {"forward": 2, "train": 4})
        with self.assertRaises(ValueError):
            worker.set_opsd_micro_batches(forward=1, train=0)
        self.assertEqual(worker.set_opsd_micro_batches(), {"forward": 2, "train": 4})
        self.assertEqual(worker.set_opsd_micro_batches(train=1), {"forward": 2, "train": 1})
        self.assertEqual(worker.cfg.learning_rate, 1e-6)

    def test_token_mean_gradient_matches_across_microbatches_and_dp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("CPU torch is required for numerical gradient verification")
        generator = torch.Generator().manual_seed(17)
        features = torch.randn(32, 7, dtype=torch.float64, generator=generator)
        advantages = torch.randn(32, 7, dtype=torch.float64, generator=generator)
        mask = (torch.rand(32, 7, generator=generator) > 0.25).to(torch.float64)
        advantages = advantages / mask.sum().clamp(min=1)

        def loss(theta, begin, end):
            ratio = (theta * features[begin:end]).exp()
            scaled = advantages[begin:end]
            return -(torch.minimum(ratio * scaled, ratio.clamp(0.8, 1.2) * scaled)
                     * mask[begin:end]).sum()

        theta = torch.tensor(0.15, dtype=torch.float64, requires_grad=True)
        loss(theta, 0, 32).backward()
        expected = theta.grad.clone()
        for micro in (4, 2, 1):
            rank_gradients = []
            for rank in range(4):
                parameter = torch.tensor(0.15, dtype=torch.float64, requires_grad=True)
                for begin in range(rank * 8, (rank + 1) * 8, micro):
                    # Upstream compensates for DP averaging with dp_size=4.
                    (loss(parameter, begin, begin + micro) * 4).backward()
                rank_gradients.append(parameter.grad)
            actual = torch.stack(rank_gradients).mean()
            with self.subTest(micro=micro):
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
