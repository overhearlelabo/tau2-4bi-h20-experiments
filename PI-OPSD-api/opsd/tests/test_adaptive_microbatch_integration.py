"""Exercise the real trainer microbatch protocol without loading models or GPUs."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from opsd.skyrl_ext.worker_selection import OPSDWorkerMixin


class FakeBatch(dict):
    def __init__(self, rows, width, boundaries=None):
        super().__init__(sequences=SimpleNamespace(shape=(rows, width)))
        self.rows = rows
        self.metadata = {"policy_mini_batch_boundaries": boundaries or [(0, rows)]}

    def __len__(self):
        return self.rows


class FakeGroup:
    def __init__(self, owner, name, dp_size=4):
        self.owner, self.name = owner, name
        self.actor_infos = [SimpleNamespace(rank=SimpleNamespace(dp_size=dp_size))]
        self.sizes = {"forward": 4, "train": 4}

    def async_run_ray_method(self, dispatch, method, **kwargs):
        assert dispatch == "pass_through"
        assert method == "set_opsd_micro_batches"
        self.owner.trace.append(("rpc", self.name, kwargs.copy(),
                                 self.owner.cfg.trainer.micro_train_batch_size_per_gpu))

        def resolve():
            # Updates happen only when mocked ray.get resolves this pending RPC.
            self.sizes.update(kwargs)
            self.owner.trace.append(("resolved", self.name, self.sizes.copy()))
            return self.sizes.copy()

        return [resolve]


class FakeDispatch:
    def __init__(self, owner):
        self.owner = owner

    def forward(self, model, data):
        group = getattr(self.owner, f"{model}_model")
        self.owner.trace.append(("forward", model, group.sizes["forward"], data["sequences"].shape))
        return {"model": model, "micro_batch": group.sizes["forward"]}


class FakeTrainerBase:
    def build_models(self, policy, critic, ref):
        self.built_workers = policy, critic, ref

    def _execute_training_step(self, model, data):
        driver_size = self.cfg.trainer.micro_train_batch_size_per_gpu
        worker_size = getattr(self, f"{model}_model").sizes["train"]
        self.trace.append(("super", model, driver_size, worker_size))
        return {"driver_size": driver_size, "worker_size": worker_size}


class Harness(OPSDWorkerMixin, FakeTrainerBase):
    def __init__(self):
        self.cfg = SimpleNamespace(trainer=SimpleNamespace(
            strategy="fsdp", micro_forward_batch_size_per_gpu=4,
            micro_train_batch_size_per_gpu=4,
        ))
        self.total_training_steps = 200
        self.trace, self.all_metrics = [], {}
        self.policy_model = FakeGroup(self, "policy")
        self.ref_model = FakeGroup(self, "ref")
        self.dispatch = FakeDispatch(self)
        # Run the real initialization that caches the original caps, with actor
        # creation disabled. The actor class import itself is tested separately.
        with patch.dict("os.environ", {"OPSD_MICRO_BATCH_BUDGET": "0"}), patch(
            "opsd.skyrl_ext.worker_selection.LossKnobs.from_env",
            return_value=SimpleNamespace(active=False),
        ):
            self.build_models("policy", "critic", "ref")
        self._opsd_micro_budget = 16384


class AdaptiveMicroBatchIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.get_patch = patch("opsd.skyrl_ext.worker_selection.ray.get",
                               side_effect=lambda pending: [resolve() for resolve in pending])
        self.get_patch.start()
        self.addCleanup(self.get_patch.stop)
        self.h = Harness()

    def test_train_returns_to_original_cap_after_long_batch(self):
        self.assertEqual((self.h._opsd_forward_cap, self.h._opsd_train_cap), (4, 4))
        for width, expected in ((3000, 4), (17000, 1), (3000, 4)):
            with self.subTest(width=width):
                result = self.h._execute_training_step("policy", FakeBatch(128, width))
                self.assertEqual(result, {"driver_size": expected, "worker_size": expected})
                self.assertEqual(self.h.all_metrics["batching/train_micro_batch"], expected)
        self.assertEqual([entry[2]["train"] for entry in self.h.trace if entry[0] == "rpc"], [4, 1, 4])
        self.assertEqual(self.h._opsd_train_cap, 4)

    def test_forward_recovers_cap_and_avoids_redundant_setters(self):
        for width, expected in ((3000, 4), (17000, 1), (3000, 4), (3000, 4)):
            result = self.h._opsd_forward("policy", FakeBatch(128, width))
            self.assertEqual(result["micro_batch"], expected)
        setters = [entry[2]["forward"] for entry in self.h.trace if entry[0] == "rpc"]
        self.assertEqual(setters, [4, 1, 4])
        self.assertEqual(len([entry for entry in self.h.trace if entry[0] == "forward"]), 4)

    def test_phases_and_model_groups_have_independent_limits(self):
        self.h._opsd_forward("policy", FakeBatch(128, 17000))
        self.h._execute_training_step("policy", FakeBatch(128, 3000))
        self.h._opsd_forward("ref", FakeBatch(128, 6000))
        self.assertEqual(self.h.policy_model.sizes, {"forward": 1, "train": 4})
        self.assertEqual(self.h.ref_model.sizes, {"forward": 2, "train": 4})
        self.assertEqual(self.h._opsd_micro_sizes,
                         {("policy", "forward"): 1, ("policy", "train"): 4, ("ref", "forward"): 2})
        self.assertEqual(self.h.all_metrics["batching/ref_forward_padded_tokens"], 6000)

    def test_minibatch_gcd_controls_train_divisibility(self):
        # Local row counts are 6 and 10, hence GCD 2, despite room for size 4.
        self.h._execute_training_step("policy", FakeBatch(64, 1000, [(0, 24), (24, 64)]))
        self.assertEqual(self.h.policy_model.sizes["train"], 2)
        # Local row counts 3 and 7 require microbatch 1.
        self.h._execute_training_step("policy", FakeBatch(40, 1000, [(0, 12), (12, 40)]))
        self.assertEqual(self.h.policy_model.sizes["train"], 1)

    def test_invalid_dp_batches_fail_before_dispatch_or_super(self):
        with self.assertRaisesRegex(ValueError, "Forward batch must divide evenly"):
            self.h._opsd_forward("policy", FakeBatch(130, 1000))
        with self.assertRaisesRegex(ValueError, "Training minibatch must divide evenly"):
            self.h._execute_training_step("policy", FakeBatch(64, 1000, [(0, 13), (13, 64)]))
        self.assertEqual(self.h.trace, [])
        self.assertEqual(self.h.cfg.trainer.micro_train_batch_size_per_gpu, 4)

    def test_driver_and_all_worker_updates_finish_before_super(self):
        self.h._execute_training_step("policy", FakeBatch(128, 17000))
        self.assertEqual(self.h.trace, [
            ("rpc", "policy", {"train": 1}, 1),
            ("resolved", "policy", {"forward": 4, "train": 1}),
            ("super", "policy", 1, 1),
        ])


if __name__ == "__main__":
    unittest.main()
