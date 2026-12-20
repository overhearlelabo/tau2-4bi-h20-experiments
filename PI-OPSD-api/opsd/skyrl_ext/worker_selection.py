"""Policy-worker selection for the OPSD trainers: ``OPSDWorkerMixin.build_models``.

SkyRL builds every worker inside Ray actors from the classes ``BasePPOExp._setup_trainer`` passes to
``RayPPOTrainer.build_models(PolicyWorker, CriticWorker, RefWorker)``. That argument is the seam: the mixin

  * swaps in ``OPSDFSDPPolicyWorker`` (opsd.skyrl_ext.policy_worker) whenever a loss-side teacher term is
    requested (OPSD_DISTILL_LOSS_COEF or OPSD_SDAR_LAMBDA != 0), whichever trainer runs, so a beta arm on a
    trainer that never ships ``distill_log_probs`` still logs ``distill_loss_attached=0``; with the knobs off
    every actor class is upstream's;
  * refuses those knobs with the Megatron strategy (its worker never sees the teacher tensor; in the fork they
    were a silent no-op there);
  * clamps ``total_training_steps`` to >= 1 for the duration of ``build_models`` on Megatron eval-only runs
    (EVAL_ONLY / EPOCHS=0 give 0 training steps, and megatron's OptimizerParamScheduler asserts
    ``lr_decay_steps > 0`` inside ``MegatronPolicyWorkerBase.init_model`` -- a bare AssertionError that killed
    every held-out Megatron eval BEFORE the checkpoint was read). Nothing trains, so the LR window is empty;
  * pushes the driver-resolved knobs to the policy actors through the ``pass_through`` dispatch, so a typo
    fails here at startup and the actors read no environment.

Mixed into ``OPSDRayPPOTrainer`` ahead of ``RayPPOTrainer``; ``build_models`` calls ``super()`` cooperatively.
"""

import math
import os

import ray
from loguru import logger

from opsd.algorithms.distill_loss import LossKnobs


class OPSDWorkerMixin:
    def build_models(self, PolicyWorker, CriticWorker, RefWorker):
        knobs = LossKnobs.from_env()
        strategy = self.cfg.trainer.strategy
        self._opsd_micro_budget = int(os.environ.get("OPSD_MICRO_BATCH_BUDGET", "0"))
        self._opsd_forward_cap = self.cfg.trainer.micro_forward_batch_size_per_gpu
        self._opsd_train_cap = self.cfg.trainer.micro_train_batch_size_per_gpu
        self._opsd_micro_sizes = {}
        if self._opsd_micro_budget < 0:
            raise ValueError("OPSD_MICRO_BATCH_BUDGET must be nonnegative")
        if self._opsd_micro_budget:
            from opsd.skyrl_ext.adaptive_microbatch import AdaptiveFSDPPolicyWorker, AdaptiveFSDPRefWorker
            from skyrl.backends.skyrl_train.workers.fsdp import fsdp_worker

            algorithm = self.cfg.trainer.algorithm
            if strategy != "fsdp" or knobs.active or algorithm.loss_reduction != "token_mean":
                raise ValueError("Adaptive micro-batching requires FSDP token_mean without loss-side OPSD knobs")
            if algorithm.use_entropy_loss or algorithm.kl_loss_coef != 0:
                raise ValueError("Adaptive micro-batching currently requires zero auxiliary KL/entropy loss")
            if PolicyWorker is not fsdp_worker.PolicyWorker or RefWorker is not fsdp_worker.RefWorker:
                raise TypeError("Adaptive micro-batching cannot replace other custom workers")
            PolicyWorker, RefWorker = AdaptiveFSDPPolicyWorker, AdaptiveFSDPRefWorker
            logger.info(f"OPSD adaptive micro-batching: padded-token budget={self._opsd_micro_budget}")
        if knobs.active:
            PolicyWorker = _opsd_policy_worker(strategy, PolicyWorker, knobs)
        self.opsd_loss_knobs = knobs

        total_training_steps = self.total_training_steps
        clamp = strategy == "megatron" and total_training_steps is not None and total_training_steps < 1
        if clamp:
            logger.info(
                f"OPSD: Megatron eval-only run (total_training_steps={total_training_steps}); building the policy "
                "optimizer scheduler with 1 step so megatron's lr_decay_steps > 0 assertion holds"
            )
            self.total_training_steps = 1
        try:
            super().build_models(PolicyWorker, CriticWorker, RefWorker)
        finally:
            if clamp:
                self.total_training_steps = total_training_steps

        if knobs.active:
            ray.get(self.policy_model.async_run_ray_method("pass_through", "set_opsd_loss_knobs", knobs))

    def _opsd_set_micro_batch(self, model, phase, size):
        key = (model, phase)
        if self._opsd_micro_sizes.get(key) != size:
            group = getattr(self, f"{model}_model")
            ray.get(group.async_run_ray_method("pass_through", "set_opsd_micro_batches", **{phase: size}))
            self._opsd_micro_sizes[key] = size
            logger.info(f"OPSD micro-batch: {model}/{phase}={size}")

    def _opsd_forward(self, model, data):
        if getattr(self, "_opsd_micro_budget", 0):
            from opsd.skyrl_ext.adaptive_microbatch import choose_micro_batch

            dp_size = getattr(self, f"{model}_model").actor_infos[0].rank.dp_size
            if len(data) % dp_size:
                raise ValueError("Forward batch must divide evenly across data-parallel ranks")
            width = data["sequences"].shape[1]
            size = choose_micro_batch(self._opsd_forward_cap, width, self._opsd_micro_budget, len(data) // dp_size)
            self._opsd_set_micro_batch(model, "forward", size)
            self.all_metrics[f"batching/{model}_forward_micro_batch"] = size
            self.all_metrics[f"batching/{model}_forward_padded_tokens"] = width
        return self.dispatch.forward(model, data)

    def _execute_training_step(self, model, data):
        if getattr(self, "_opsd_micro_budget", 0) and model == "policy":
            from opsd.skyrl_ext.adaptive_microbatch import choose_micro_batch

            dp_size = self.policy_model.actor_infos[0].rank.dp_size
            local_size = 0
            for start, end in data.metadata["policy_mini_batch_boundaries"]:
                if (end - start) % dp_size:
                    raise ValueError("Training minibatch must divide evenly across data-parallel ranks")
                local_size = math.gcd(local_size, (end - start) // dp_size)
            width = data["sequences"].shape[1]
            size = choose_micro_batch(self._opsd_train_cap, width, self._opsd_micro_budget, local_size)
            # Choose once from the GLOBAL padded width, before normalization and DP sharding.
            # All ranks accumulate the same number of micro-batches; the total minibatch is unchanged.
            self.cfg.trainer.micro_train_batch_size_per_gpu = size
            self._opsd_set_micro_batch(model, "train", size)
            self.all_metrics["batching/train_micro_batch"] = size
            self.all_metrics["batching/train_padded_tokens"] = width
            self.all_metrics["batching/padded_token_budget"] = self._opsd_micro_budget
        return super()._execute_training_step(model, data)


def _opsd_policy_worker(strategy: str, PolicyWorker, knobs: LossKnobs):
    """The policy actor class to build when a loss-side teacher term is requested."""
    if strategy == "megatron":
        raise ValueError(
            f"OPSD_DISTILL_LOSS_COEF={knobs.distill_coef} / OPSD_SDAR_LAMBDA={knobs.sdar_lambda} need the FSDP policy "
            "worker: the Megatron worker never receives distill_log_probs, so the term would silently do nothing. "
            "Use trainer.strategy=fsdp or unset both knobs."
        )
    if strategy != "fsdp":
        raise ValueError(f"OPSD loss-side teacher terms support trainer.strategy=fsdp only, got {strategy!r}")

    from opsd.skyrl_ext.policy_worker import OPSDFSDPPolicyWorker
    from skyrl.backends.skyrl_train.workers.fsdp import fsdp_worker

    if PolicyWorker is not fsdp_worker.PolicyWorker and PolicyWorker is not OPSDFSDPPolicyWorker:
        # Replacing a custom worker would silently drop whatever it adds.
        raise TypeError(
            f"OPSD would replace PolicyWorker={PolicyWorker!r}, which is not SkyRL's fsdp_worker.PolicyWorker; "
            "subclass OPSDFSDPPolicyWorkerBase instead"
        )
    logger.info(
        f"OPSD: policy worker = OPSDFSDPPolicyWorker (beta={knobs.distill_coef}, sdar_lambda={knobs.sdar_lambda}, "
        f"sdar_beta={knobs.sdar_beta}, sdar_gate={knobs.sdar_gate})"
    )
    return OPSDFSDPPolicyWorker
