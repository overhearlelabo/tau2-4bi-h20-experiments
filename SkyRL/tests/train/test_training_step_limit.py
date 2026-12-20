"""CPU-only control-flow tests; no models, inference, Ray actors, or optimizer updates.

Run with the installed training dependencies:
    python -m unittest discover -s tests/train -p test_training_step_limit.py
"""
import unittest
from contextlib import nullcontext
from unittest.mock import AsyncMock, MagicMock, patch

import skyrl.train.trainer as trainer_module
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils.trainer_utils import ResumeMode


class CountingDataloader:
    def __init__(self, batches_per_epoch=100, cursor=0):
        self.batches_per_epoch = batches_per_epoch
        self.cursor = cursor
        self.yielded = 0

    def __len__(self):
        return self.batches_per_epoch

    def __iter__(self):
        for index in range(self.cursor, self.batches_per_epoch):
            self.cursor = index + 1
            self.yielded += 1
            yield [{}]
        self.cursor = 0


class DummyTrainingInput(dict):
    def __init__(self):
        super().__init__(rewards=[0.0])
        self.metadata = {"uids": ["task"]}


def make_budget_trainer(limit, epochs=2, cursor=0):
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.cfg = SkyRLTrainConfig()
    trainer.cfg.trainer.epochs = epochs
    trainer.cfg.trainer.max_training_steps = limit
    trainer.train_dataset = object()
    trainer.train_dataloader = None
    trainer.total_training_steps = None
    loader = CountingDataloader(cursor=cursor)
    with patch.object(trainer_module, "build_dataloader", return_value=loader):
        trainer._build_train_dataloader_and_compute_training_steps()
    return trainer, loader


class TrainingStepBudgetTest(unittest.TestCase):
    def test_budget_is_minimum_of_epoch_budget_and_limit(self):
        for limit, expected in [(None, 200), (150, 150), (250, 200), (1, 1)]:
            with self.subTest(limit=limit):
                trainer, loader = make_budget_trainer(limit)
                self.assertEqual(trainer.total_training_steps, expected)
                self.assertEqual(len(loader), 100)
                self.assertEqual(trainer.cfg.trainer.epochs, 2)

    def test_positive_limit_keeps_eval_only_budget_zero(self):
        trainer, _ = make_budget_trainer(150, epochs=0)
        self.assertEqual(trainer.total_training_steps, 0)

    def test_rejects_nonpositive_and_noninteger_limits(self):
        for limit in [0, -1, True, 1.5, "150"]:
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, "positive integer or None"):
                    make_budget_trainer(limit)

    def test_no_dataset_preserves_external_backend_budget(self):
        trainer = RayPPOTrainer.__new__(RayPPOTrainer)
        trainer.cfg = SkyRLTrainConfig()
        trainer.cfg.trainer.max_training_steps = 150
        trainer.train_dataset = None
        trainer.train_dataloader = None
        trainer.total_training_steps = None
        trainer._build_train_dataloader_and_compute_training_steps()
        self.assertIsNone(trainer.total_training_steps)
        self.assertIsNone(trainer.train_dataloader)


class TrainingStepLimitLoopTest(unittest.IsolatedAsyncioTestCase):
    async def run_loop(self, limit, resume=0, skip_every=None, epochs=2):
        trainer, loader = make_budget_trainer(limit, epochs=epochs, cursor=resume % 100)
        cfg = trainer.cfg
        cfg.trainer.eval_interval = 25
        cfg.trainer.eval_before_train = False
        cfg.trainer.ckpt_interval = 25
        cfg.trainer.hf_save_interval = -1
        cfg.trainer.log_example_interval = -1
        cfg.trainer.dump_data_batch = False
        cfg.trainer.update_ref_every_epoch = False
        cfg.trainer.algorithm.use_kl_in_reward = False
        cfg.trainer.algorithm.dynamic_sampling.type = "filter" if skip_every else None
        cfg.generator.step_wise_trajectories = False
        trainer.global_step = 0
        trainer.colocate_all = True
        trainer.resume_mode = ResumeMode.FROM_PATH if resume else ResumeMode.NONE
        trainer.load_checkpoints = MagicMock(return_value=(resume, "mock-checkpoint"))
        trainer.tracker = MagicMock()
        trainer.dispatch = MagicMock()
        trainer.dispatch.save_weights_for_sampler = AsyncMock()
        trainer.inference_engine_client = MagicMock()
        trainer.inference_engine_client.sleep = AsyncMock()
        trainer.init_weight_sync_state = MagicMock()
        trainer.all_metrics = {}
        trainer.all_timings = {}
        trainer._vllm_metrics_scraper = None
        trainer._remove_tail_data = lambda rows: rows
        trainer.generate = AsyncMock(return_value={"response_ids": [[1]], "rewards": [[0.0]]})
        trainer.handle_dynamic_sampling = lambda output, uids: (
            output, uids, loader.yielded % skip_every == 0
        )
        trainer.postprocess_generator_output = lambda output, uids: (output, uids)
        trainer.convert_to_training_input = lambda *args: DummyTrainingInput()
        trainer.fwd_logprobs_values_reward = lambda data: data
        trainer.compute_advantages_and_returns = lambda data: data
        completed, evaluated, checkpoints = [], [], []

        def mock_update(data):
            completed.append(trainer.global_step)
            return {"loss": 0.0}

        async def mock_eval():
            evaluated.append(trainer.global_step)
            return {"eval/mock": 0.0}

        trainer.train_critic_and_policy = mock_update
        trainer.eval = mock_eval
        trainer.save_checkpoints = lambda: checkpoints.append((trainer.global_step, loader.yielded, loader.cursor))
        with (
            patch.object(trainer_module, "prepare_generator_input", return_value=({}, ["task"])),
            patch.object(trainer_module, "get_sampling_params_for_backend", return_value={}),
            patch.object(trainer_module, "tqdm") as pbar,
            patch.object(trainer_module, "Timer", side_effect=lambda *args, **kwargs: nullcontext()),
            patch.object(trainer_module, "logger") as logger,
        ):
            await trainer.train()
            pbar.return_value.close.assert_called_once()
            logger.info.assert_any_call("Training done!")
        trainer.tracker.finish.assert_called_once()
        return trainer, loader, completed, evaluated, checkpoints

    async def test_150_updates_stop_without_consuming_the_next_batch(self):
        trainer, loader, completed, evaluated, checkpoints = await self.run_loop(150)
        self.assertEqual(completed, list(range(1, 151)))
        self.assertEqual(loader.yielded, 150)
        self.assertEqual(loader.cursor, 50)
        self.assertEqual(trainer.global_step, 150)
        self.assertEqual(evaluated, [25, 50, 75, 100, 125, 150])
        self.assertEqual(checkpoints[-1], (150, 150, 50))
        self.assertEqual(trainer.tracker.log.call_args.kwargs["step"], 150)

    async def test_noninterval_limit_still_evaluates_and_saves_at_the_cap(self):
        trainer, loader, completed, evaluated, checkpoints = await self.run_loop(3)
        self.assertEqual(completed, [1, 2, 3])
        self.assertEqual(evaluated, [3])
        self.assertEqual(checkpoints, [(3, 3, 3)])
        self.assertEqual(trainer.global_step, 3)

    async def test_resume_149_performs_exactly_one_remaining_update(self):
        trainer, loader, completed, evaluated, checkpoints = await self.run_loop(150, resume=149)
        self.assertEqual(completed, [150])
        self.assertEqual(evaluated, [150])
        self.assertEqual(checkpoints[-1], (150, 1, 50))
        self.assertEqual(trainer.global_step, 150)

    async def test_already_capped_checkpoint_does_not_update_or_consume_data(self):
        trainer, loader, completed, evaluated, checkpoints = await self.run_loop(150, resume=150)
        self.assertEqual(completed, [])
        self.assertEqual(evaluated, [])
        self.assertEqual(loader.yielded, 0)
        self.assertEqual(checkpoints[-1], (150, 0, 50))
        self.assertEqual(trainer.global_step, 150)

    async def test_limit_above_epoch_budget_does_not_extend_training(self):
        trainer, loader, completed, evaluated, checkpoints = await self.run_loop(250)
        self.assertEqual(completed, list(range(1, 201)))
        self.assertEqual(evaluated[-1], 200)
        self.assertEqual(checkpoints[-1][0], 200)
        self.assertEqual(trainer.global_step, 200)

    async def test_default_keeps_existing_epoch_loop_and_finish_behavior(self):
        trainer, loader, completed, evaluated, checkpoints = await self.run_loop(None)
        self.assertEqual(completed, list(range(1, 201)))
        self.assertEqual(loader.yielded, 200)
        self.assertEqual(evaluated[-1], 200)
        # Preserve the pre-existing uncapped final checkpoint numbering.
        self.assertEqual(checkpoints[-1][0], 201)
        self.assertEqual(trainer.global_step, 201)

    async def test_dynamic_sampling_skips_do_not_count_as_updates(self):
        trainer, loader, completed, evaluated, checkpoints = await self.run_loop(150, skip_every=10)
        self.assertEqual(completed, list(range(1, 151)))
        self.assertEqual(loader.yielded, 166)
        self.assertEqual(checkpoints[-1], (150, 166, 66))
        self.assertEqual(evaluated[-1], 150)

    async def test_epoch_exhaustion_saves_actual_completed_step_when_skips_reduce_updates(self):
        trainer, loader, completed, evaluated, checkpoints = await self.run_loop(150, skip_every=2)
        self.assertEqual(completed, list(range(1, 101)))
        self.assertEqual(loader.yielded, 200)
        self.assertEqual(checkpoints[-1][0], 100)
        self.assertEqual(trainer.global_step, 100)


if __name__ == "__main__":
    unittest.main()
