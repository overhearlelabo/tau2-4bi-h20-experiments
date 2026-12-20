"""Budget/judge failures must abort instead of becoming zero-reward training samples.

These tests use the real episode/generator functions with mocked environment and
framework imports, so they need no API, model, CUDA or installed SkyRL runtime.
"""

import asyncio
import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from opsd.tau2_bench import episode
from opsd.tau2_bench.budget import ApiBudgetExceededError
from opsd.tau2_bench.judge_guard import JudgeResponseError


def modules(names):
    return {name: types.ModuleType(name) for name in names}


@contextmanager
def mocked_generator():
    """Load the real generator while substituting only its unavailable framework imports."""
    fake = modules(("skyrl", "skyrl.train", "skyrl.train.generators",
                    "skyrl.train.generators.base", "skyrl.train.generators.utils",
                    "skyrl_gym", "skyrl_gym.envs", "skyrl_gym.envs.registration"))
    base = fake["skyrl.train.generators.base"]
    for name in ("GeneratorInput", "GeneratorOutput", "TrajectoryID"):
        setattr(base, name, dict)
    base.GeneratorInterface = object
    utilities = fake["skyrl.train.generators.utils"]
    utilities.get_response_ids_and_loss_mask_from_messages = Mock()
    utilities.get_rollout_metrics = Mock(return_value={})
    registry = fake["skyrl_gym.envs.registration"]
    registry.registry = {}
    registry.register = Mock()
    name = "opsd.tau2_bench.generator"
    previous = sys.modules.pop(name, None)
    try:
        with patch.dict(sys.modules, fake):
            generator = importlib.import_module(name)
            obj = generator.Tau2Generator.__new__(generator.Tau2Generator)
            obj.cfg = types.SimpleNamespace(max_concurrency=1, seed=42, max_steps=60,
                                            episode_timeout=None, evaluation_type="ALL",
                                            max_response_tokens=4096, trajectory_dir=None)
            obj.generator_cfg = types.SimpleNamespace(chat_template_kwargs={})
            obj.eval_user_spec = None
            obj.user_specs = [None]
            obj._executor = None
            obj._policy_spec = lambda _: None
            obj._task = lambda *_: None
            obj.tokenizer = types.SimpleNamespace(decode=lambda *args, **kwargs: "TEST_ONLY")
            obj.policy_enable_thinking = False
            obj.preserve_thinking = False
            batch = {"env_extras": [{"domain": "retail", "task_id": "one"}],
                     "trajectory_ids": [types.SimpleNamespace(repetition_id=0)]}
            yield generator, obj, batch
    finally:
        sys.modules.pop(name, None)
        if previous is not None:
            sys.modules[name] = previous


def episode_result(status, reward=0.0):
    return episode.Tau2EpisodeResult(
        domain="retail", task_id="one", task_index=0, trial=0, seed=42,
        reward=reward, status=status, termination_reason="USER_STOP",
        num_messages=2, num_agent_turns=1, num_tool_calls=0,
        num_user_tool_calls=0, num_tool_errors=0,
        error="test infrastructure failure" if status in episode.INFRASTRUCTURE_STATUSES else None,
    )


class BudgetPropagationTests(unittest.TestCase):
    def assert_episode_fatal(self, error):
        fake = modules(("tau2", "tau2.evaluator", "tau2.evaluator.evaluator",
                        "tau2.orchestrator", "tau2.orchestrator.orchestrator",
                        "tau2.runner", "tau2.runner.simulation"))
        fake["tau2.evaluator.evaluator"].EvaluationType = {"ALL": "ALL"}
        fake["tau2.orchestrator.orchestrator"].Orchestrator = Mock()
        fake["tau2.runner.simulation"].run_simulation = Mock(side_effect=error)
        task = types.SimpleNamespace(id="one")
        with patch.dict(sys.modules, fake), ThreadPoolExecutor(max_workers=1) as pool:
            kwargs = dict(domain="retail", task=task, task_index=0, trial=0, seed=42,
                          policy_spec=None, user_spec=None, executor=pool)
            with patch.object(episode, "create_environment", side_effect=error), \
                 patch.object(episode, "_failed") as failed:
                with self.assertRaises(type(error)) as caught:
                    asyncio.run(episode.run_episode(**kwargs))
                self.assertIs(caught.exception, error)
                failed.assert_not_called()
            with patch.object(episode, "create_environment", return_value=Mock()), \
                 patch.object(episode, "build_policy_agent"), \
                 patch.object(episode, "build_user_simulator"), \
                 patch.object(episode, "get_user_tools"), \
                 patch.object(episode, "_failed") as failed:
                with self.assertRaises(type(error)) as caught:
                    asyncio.run(episode.run_episode(**kwargs))
                self.assertIs(caught.exception, error)
                failed.assert_not_called()

    def test_episode_rethrows_setup_and_thread_budget_stop(self):
        self.assert_episode_fatal(ApiBudgetExceededError("cap"))

    def test_episode_rethrows_setup_and_thread_judge_failure(self):
        self.assert_episode_fatal(JudgeResponseError("attempts_exhausted"))

    def assert_worker_fatal(self, error):
        with mocked_generator() as (generator, obj, batch), \
             patch.object(generator, "check_budget"), \
             patch.object(generator, "run_episode", AsyncMock(side_effect=error)), \
             patch.object(generator, "encode_episode") as encode, \
             patch.object(obj, "_maybe_dump") as dump:
            with self.assertRaises(ExceptionGroup) as raised:
                asyncio.run(obj.generate(batch))
            self.assertEqual(len(raised.exception.exceptions), 1)
            self.assertIs(raised.exception.exceptions[0], error)
            encode.assert_not_called()
            dump.assert_not_called()
            generator.get_rollout_metrics.assert_not_called()

    def test_generator_budget_stop_is_fatal_before_encoding(self):
        self.assert_worker_fatal(ApiBudgetExceededError("cap"))

    def test_generator_judge_failure_is_fatal_before_encoding(self):
        self.assert_worker_fatal(JudgeResponseError("attempts_exhausted"))

    def test_infrastructure_batch_is_dumped_then_rejected_in_train_and_eval(self):
        for phase in ("train", "eval"):
            for status in episode.INFRASTRUCTURE_STATUSES:
                with self.subTest(phase=phase, status=status), tempfile.TemporaryDirectory() as directory, \
                     mocked_generator() as (generator, obj, batch), \
                     patch.dict(os.environ, {"TAU2_FAIL_ON_INFRA": "1", "TAU2_DUMP_FULL_N": "0", "TAU2_WANDB_TRAJ_N": "0"}):
                    obj.cfg.trajectory_dir = directory
                    batch["batch_metadata"] = types.SimpleNamespace(training_phase=phase, global_step=7)
                    result = episode_result(status)
                    encoded = generator.EncodedEpisode([1], [2], [0], 0.0, 0.0, "stop", result)
                    # Exercise the actual JSONL writer, not a mock that merely claims to dump.
                    with patch.object(generator, "check_budget"), \
                         patch.object(generator, "run_episode", AsyncMock(return_value=result)), \
                         patch.object(generator, "encode_episode", return_value=encoded), \
                         patch.object(obj, "_maybe_dump", wraps=obj._maybe_dump) as dump:
                        with self.assertRaisesRegex(RuntimeError, "Refusing .* batch: 1/1 infrastructure failures"):
                            asyncio.run(obj.generate(batch))
                        dump.assert_called_once_with([encoded], 7, phase == "train")
                        generator.get_rollout_metrics.assert_not_called()
                    rows = [json.loads(line) for line in (Path(directory) / f"step00007_{phase}.jsonl").read_text().splitlines()]
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0]["status"], status)
                    self.assertEqual(rows[0]["error"], result.error)

    def test_real_business_failure_is_not_rejected_or_masked_by_infra_guard(self):
        for phase in ("train", "eval"):
            with self.subTest(phase=phase), mocked_generator() as (generator, obj, batch), \
                 patch.dict(os.environ, {"TAU2_FAIL_ON_INFRA": "1"}):
                batch["batch_metadata"] = types.SimpleNamespace(training_phase=phase, global_step=7)
                result = episode_result("terminated_user_stop", reward=0.0)
                encoded = generator.EncodedEpisode([1], [2], [1], 0.0, 0.0, "stop", result)
                with patch.object(generator, "check_budget"), \
                     patch.object(generator, "run_episode", AsyncMock(return_value=result)), \
                     patch.object(generator, "encode_episode", return_value=encoded), \
                     patch.object(obj, "_maybe_dump") as dump:
                    output = asyncio.run(obj.generate(batch))
                self.assertEqual(output["rewards"], [0.0])
                self.assertEqual(output["loss_masks"], [[1]])
                self.assertEqual(output["env_metrics"][0]["status"], "terminated_user_stop")
                self.assertFalse(output["env_metrics"][0]["success"])
                self.assertEqual(output["rollout_metrics"]["tau2/infra_failures"], 0)
                dump.assert_called_once_with([encoded], 7, phase == "train")

    def test_infra_guard_is_opt_in_and_preserves_existing_disabled_behavior(self):
        with mocked_generator() as (generator, obj, batch), \
             patch.dict(os.environ, {"TAU2_FAIL_ON_INFRA": "0"}):
            result = episode_result("simulator_api_error")
            encoded = generator.EncodedEpisode([1], [2], [0], 0.0, 0.0, "stop", result)
            with patch.object(generator, "check_budget"), \
                 patch.object(generator, "run_episode", AsyncMock(return_value=result)), \
                 patch.object(generator, "encode_episode", return_value=encoded), \
                 patch.object(obj, "_maybe_dump"):
                output = asyncio.run(obj.generate(batch))
            self.assertEqual(output["loss_masks"], [[0]])
            self.assertEqual(output["rollout_metrics"]["tau2/infra_failures"], 1)


if __name__ == "__main__":
    unittest.main()
