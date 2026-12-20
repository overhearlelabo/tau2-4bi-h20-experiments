"""Shared-budget invariants, process concurrency and zero-retry transport checks; no live API."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from opsd.tau2_bench import budget, source


def request():
    return dict(
        model="openai/deepseek-flash", api_base="https://api.deepseek.com/v1",
        api_key="test-key", max_tokens=2048, timeout=300, num_retries=3,
        messages=[{"role": "user", "content": "TEST_ONLY"}],
    )


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        env = patch.dict(os.environ, {
            "TAU2_API_BUDGET_DIR": self.temp.name,
            "TAU2_API_BUDGET_CNY": "50", "TAU2_API_BUDGET_INITIAL_CNY": "0.000148",
            "TAU2_LOCAL_USER_BASE_URL": "", "TAU2_LOCAL_USER_MODEL": "",
        })
        env.start()
        self.addCleanup(env.stop)

    def ledger(self):
        return json.loads((self.directory / "ledger.json").read_text())

    def test_exact_peak_charge_and_initial_probe_cost(self):
        kwargs = request()
        reservation = budget.reserve_call("user", kwargs)
        self.assertEqual((kwargs["num_retries"], kwargs["max_retries"]), (0, 0))
        before = self.ledger()
        self.assertEqual(before["spent_units"], 14800)
        self.assertEqual(next(iter(before["pending"].values()))["amount_units"], 211353600)
        budget.settle(reservation, {"usage": {
            "prompt_tokens": 100, "completion_tokens": 10, "prompt_cache_hit_tokens": 80,
        }})
        self.assertEqual(self.ledger()["spent_units"], 14800 + 12320)
        self.assertFalse(self.ledger()["pending"])

    def test_unknown_cache_is_all_miss_and_missing_usage_retains_reservation(self):
        reservation = budget.reserve_call("judge", request())
        budget.settle(reservation, {"usage": {"prompt_tokens": 100, "completion_tokens": 10}})
        self.assertEqual(self.ledger()["spent_units"], 14800 + 28000)
        reservation = budget.reserve_call("user", request())
        budget.settle(reservation, {"usage": {"prompt_tokens": 100}})
        self.assertEqual(self.ledger()["spent_units"], 14800 + 28000 + 211353600)
        self.assertEqual(self.ledger()["retained_unknown_calls"], 1)

    def test_failed_request_is_retained_and_insufficient_budget_latches_stop(self):
        with patch.dict(os.environ, {"TAU2_API_BUDGET_CNY": "3"}):
            reservation = budget.reserve_call("user", request())
            budget.settle(reservation)  # failed request: provider may have billed it
            with self.assertRaises(budget.ApiBudgetExceededError):
                budget.reserve_call("user", request())
            self.assertTrue(self.ledger()["halted"])
            self.assertLess(self.ledger()["spent_units"], self.ledger()["limit_units"])
            with self.assertRaises(budget.ApiBudgetExceededError):
                budget.check_budget()

    def test_waiting_concurrent_threads_never_over_reserve(self):
        def work(_):
            reservation = budget.reserve_call("user", request())
            snapshot = self.ledger()
            self.assertLessEqual(
                snapshot["spent_units"] + sum(r["amount_units"] for r in snapshot["pending"].values()),
                snapshot["limit_units"],
            )
            time.sleep(.01)
            budget.settle(reservation, {"usage": {"prompt_tokens": 100, "completion_tokens": 10}})
        with patch.dict(os.environ, {"TAU2_API_BUDGET_CNY": "3"}):
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(work, range(12)))
        self.assertEqual(self.ledger()["settled_calls"], 12)
        self.assertFalse(self.ledger()["pending"])

    def test_shared_ledger_across_processes(self):
        code = (
            "import time; from opsd.tau2_bench import budget; "
            "k={'model':'deepseek-flash','api_base':'https://api.deepseek.com/v1','max_tokens':2048}; "
            "r=budget.reserve_call('user',k); time.sleep(.05); "
            "budget.settle(r,{'usage':{'prompt_tokens':100,'completion_tokens':10}})"
        )
        with patch.dict(os.environ, {"TAU2_API_BUDGET_CNY": "3"}):
            budget.check_budget()
            children = [subprocess.Popen([sys.executable, "-c", code]) for _ in range(4)]
            for child in children:
                self.assertEqual(child.wait(timeout=10), 0)
        self.assertEqual(self.ledger()["settled_calls"], 4)
        self.assertEqual(self.ledger()["spent_units"], 14800 + 4 * 28000)

    def test_missing_or_corrupt_existing_ledger_never_resets(self):
        budget.check_budget()
        ledger = self.directory / "ledger.json"
        ledger.unlink()
        with self.assertRaises(budget.ApiBudgetExceededError):
            budget.check_budget()
        self.assertFalse(ledger.exists())
        ledger.write_text("{bad")
        with self.assertRaises(budget.ApiBudgetExceededError):
            budget.check_budget()
        self.assertEqual(ledger.read_text(), "{bad")

    def test_expired_pending_keeps_upper_bound(self):
        reservation = budget.reserve_call("user", request())
        with budget._locked(reservation.config) as ledger:
            ledger["pending"][reservation.request_id]["expires_at"] = 0
        budget.check_budget()
        self.assertEqual(self.ledger()["spent_units"], 14800 + 211353600)
        budget.settle(reservation, {"usage": {"prompt_tokens": 1, "completion_tokens": 1}})
        self.assertEqual(self.ledger()["spent_units"], 14800 + 211353600)

    def test_wrong_provider_model_and_unbounded_output_are_blocked(self):
        for update in (
            {"api_base": "https://other.example/v1"}, {"model": "another-model"},
            {"max_tokens": None}, {"n": 2}, {"extra_body": {"max_tokens": 999999}},
        ):
            with self.subTest(update=update), self.assertRaises(budget.ApiBudgetExceededError):
                budget.reserve_call("user", {**request(), **update})
        self.assertIsNone(budget.reserve_call("agent", {"api_base": "http://localhost:8000/v1"}))

    def test_direct_call_sets_zero_retries_and_preserves_judge_thinking(self):
        captured = {}
        class Client:
            def __init__(self, **kwargs):
                captured["client"] = kwargs
                self.chat = types.SimpleNamespace(completions=self)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def create(self, **kwargs):
                captured["request"] = kwargs
                return "response"
        with patch.dict(sys.modules, {"openai": types.SimpleNamespace(OpenAI=Client)}):
            result = budget.direct_completion({**request(), "extra_body": {"thinking": {"type": "enabled"}}})
        self.assertEqual(result, "response")
        self.assertEqual(captured["client"]["max_retries"], 0)
        self.assertEqual(captured["request"]["extra_body"]["thinking"]["type"], "enabled")
        self.assertEqual(captured["request"]["model"], "deepseek-flash")
        self.assertNotIn("num_retries", captured["request"])

    def test_guard_bypasses_litellm_retries_and_retains_failed_call(self):
        fake = types.ModuleType("litellm")
        fake.completion = lambda **kwargs: self.fail("Paid call must not use LiteLLM's retrying inner function")
        with patch.dict(sys.modules, {"litellm": fake}):
            source.install_egress_guard(["https://api.deepseek.com/v1"])
            with patch.object(budget, "direct_completion", side_effect=RuntimeError("local test failure")) as direct:
                with self.assertRaises(RuntimeError):
                    fake.completion(**request(), metadata={"call_name": "user_response"})
                self.assertEqual(direct.call_count, 1)
        self.assertEqual(self.ledger()["retained_unknown_calls"], 1)
        self.assertFalse(self.ledger()["pending"])

    def test_external_cost_marker_is_narrow_and_does_not_fabricate_usd(self):
        original_calls = []
        llm_utils = types.ModuleType("tau2.utils.llm_utils")
        def original(response):
            original_calls.append(response)
            return 0.125
        llm_utils.get_response_cost = original
        fake_litellm = types.ModuleType("litellm")
        fake_litellm.ModelResponse = types.SimpleNamespace
        raw = types.SimpleNamespace(model_dump=lambda: {
            "model": "deepseek-flash", "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            "choices": [{"message": {"content": "unchanged"}}],
        })
        with patch.dict(sys.modules, {"litellm": fake_litellm, "tau2.utils.llm_utils": llm_utils}):
            converted = budget.to_tau2_response(raw)
            wrapper = llm_utils.get_response_cost
            self.assertEqual(wrapper(converted), 0.0)
            self.assertEqual(original_calls, [])
            self.assertEqual(converted.choices[0]["message"]["content"], "unchanged")
            self.assertEqual(converted.usage, {"prompt_tokens": 100, "completion_tokens": 10})
            self.assertEqual(converted._hidden_params["custom_llm_provider"], "deepseek")
            self.assertEqual(converted._hidden_params["tau2_external_cost_currency"], "CNY")
            self.assertNotIn("response_cost", converted._hidden_params)
            unmarked = types.SimpleNamespace(model="deepseek-flash", _hidden_params={})
            self.assertEqual(wrapper(unmarked), 0.125)
            self.assertEqual(original_calls, [unmarked])
            budget.to_tau2_response(raw)
            self.assertIs(llm_utils.get_response_cost, wrapper)
        self.assertFalse((self.directory / "ledger.json").exists())

    def test_zero_api_cost_only_for_allowlisted_local_policy(self):
        llm_utils = types.ModuleType("tau2.utils.llm_utils")
        llm_utils.get_response_cost = lambda response: 0.125
        allowed = {
            "127.0.0.1:8000", "localhost:8000", "10.160.4.89:18611", "[::1]:8000",
            "8.8.8.8:8000", "public.example", "api.openai.com", "localhost.example",
        }
        cases = [
            ("agent", "http://127.0.0.1:8000/v1", True),
            ("agent", "http://localhost:8000/v1", True),
            ("agent", "http://10.160.4.89:18611/v1", True),
            ("agent", "http://[::1]:8000/v1", True),
            ("user", "http://127.0.0.1:8000/v1", False),
            ("judge", "http://127.0.0.1:8000/v1", False),
            ("agent", "http://127.0.0.1:9999/v1", False),
            ("agent", "http://8.8.8.8:8000/v1", False),
            ("agent", "http://public.example/v1", False),
            ("agent", "https://api.openai.com/v1", False),
            ("agent", "http://localhost.example/v1", False),
        ]
        with patch.dict(sys.modules, {"tau2.utils.llm_utils": llm_utils}):
            for leg, url, should_mark in cases:
                with self.subTest(leg=leg, url=url):
                    response = types.SimpleNamespace(model="skyrl-lora", _hidden_params={"existing": "preserved"})
                    result = budget.mark_local_policy_response(
                        response, leg=leg, api_base=url, allowed_hosts=allowed,
                    )
                    self.assertIs(result, response)
                    self.assertEqual(result._hidden_params["existing"], "preserved")
                    self.assertEqual(result._hidden_params.get("tau2_local_policy_zero_api_cost", False), should_mark)
                    self.assertEqual(llm_utils.get_response_cost(result), 0.0 if should_mark else 0.125)
        self.assertFalse((self.directory / "ledger.json").exists())

    def test_local_user_exemption_requires_exact_private_endpoint_model_and_leg(self):
        local = {**request(), "api_base": "http://10.160.4.89:18730/v1", "model": "openai/local-test-user"}
        with self.assertRaises(budget.ApiBudgetExceededError):
            budget.reserve_call("user", dict(local))  # opt-in absent
        with patch.dict(os.environ, {
            "TAU2_LOCAL_USER_BASE_URL": local["api_base"], "TAU2_LOCAL_USER_MODEL": "local-test-user",
        }):
            self.assertIsNone(budget.reserve_call("user", dict(local)))
            self.assertFalse((self.directory / "ledger.json").exists())
            for leg, changes in (
                ("judge", {}), ("user", {"model": "openai/not-authorized"}),
                ("user", {"api_base": "http://10.160.4.89:18731/v1"}),
                ("user", {"api_base": "http://10.160.4.89:18730/other"}),
            ):
                with self.subTest(leg=leg, changes=changes), self.assertRaises(budget.ApiBudgetExceededError):
                    budget.reserve_call(leg, {**local, **changes})
            # The exact exemption must never exempt the paid DeepSeek judge.
            reservation = budget.reserve_call("judge", request())
            self.assertIsNotNone(reservation)
            budget.settle(reservation, {"usage": {"prompt_tokens": 100, "completion_tokens": 10}})
            self.assertEqual(self.ledger()["spent_units"], 14800 + 28000)
        for url in ("http://8.8.8.8:18730/v1", "https://public.example/v1"):
            with patch.dict(os.environ, {"TAU2_LOCAL_USER_BASE_URL": url, "TAU2_LOCAL_USER_MODEL": "local-test-user"}):
                with self.assertRaises(budget.ApiBudgetExceededError):
                    budget.reserve_call("user", {**local, "api_base": url})

    def test_local_user_egress_and_zero_cost_and_non_thinking_args(self):
        from opsd.tau2_bench.agent import UserSpec
        url = "http://10.160.4.89:18730/v1"
        fake = types.ModuleType("litellm")
        requests = []
        def completion(**kwargs):
            requests.append(kwargs)
            return types.SimpleNamespace(model="local-test-user", usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=2))
        fake.completion = completion
        llm_utils = types.ModuleType("tau2.utils.llm_utils")
        llm_utils.get_response_cost = lambda response: 0.125
        with patch.dict(os.environ, {"TAU2_LOCAL_USER_BASE_URL": url, "TAU2_LOCAL_USER_MODEL": "local-test-user"}):
            with patch.dict(sys.modules, {"litellm": fake, "tau2.utils.llm_utils": llm_utils}):
                source.install_egress_guard([url])
                # Train and eval both construct UserSpec; explicit False reaches the same template switch.
                for _phase in ("train", "eval"):
                    spec = UserSpec(model="local-test-user", base_url=url, enable_thinking=False)
                    kwargs = spec.llm_args()
                    self.assertIs(kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"], False)
                    response = fake.completion(model=spec.litellm_model, **kwargs)
                    self.assertIs(response._hidden_params["tau2_local_user_zero_api_cost"], True)
                    self.assertEqual(llm_utils.get_response_cost(response), 0.0)
                with self.assertRaises(source.EgressNotAllowedError):
                    fake.completion(**{**request(), "api_base": "http://10.160.4.90:18730/v1"}, metadata={"call_name": "user_response"})
        self.assertEqual(len(requests), 2)
        self.assertFalse((self.directory / "ledger.json").exists())

    @unittest.skipUnless(importlib.util.find_spec("openai"), "requires installed OpenAI SDK; no live API")
    def test_real_sdk_503_uses_one_mock_transport_request(self):
        import httpx
        import openai
        original = openai.OpenAI
        calls = []
        def transport(request):
            calls.append(1)
            return httpx.Response(503, json={"error": {"message": "local test", "type": "test"}})
        def client(**kwargs):
            return original(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(transport)))
        with patch.object(openai, "OpenAI", side_effect=client):
            with self.assertRaises(openai.InternalServerError):
                budget.direct_completion(request())
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
