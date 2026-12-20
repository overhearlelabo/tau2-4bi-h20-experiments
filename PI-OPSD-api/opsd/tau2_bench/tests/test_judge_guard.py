"""Offline judge validation, retry isolation, and real budget-wrapper accounting tests."""

import json
import os
import sys
import tempfile
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from opsd.tau2_bench import budget, source
from opsd.tau2_bench.judge_guard import (
    JudgeResponseError,
    install_nl_judge_guard,
    validate_judge_response,
)


def verdict(expected="required fact", met=True):
    return {"expectedOutcome": expected, "reasoning": "Test-only explanation.", "metExpectation": met}


def response(content, finish_reason="stop", output_tokens=10):
    raw = {
        "model": "deepseek-flash",
        "choices": [{"finish_reason": finish_reason, "message": {
            "role": "assistant", "content": content, "reasoning_content": "private test reasoning",
        }}],
        "usage": {"prompt_tokens": 100, "completion_tokens": output_tokens},
    }
    return types.SimpleNamespace(content=content, raw_data=raw, usage=raw["usage"])


def evaluator_module(generate, api_base="https://api.deepseek.com/v1"):
    """Retain the upstream parser behavior, including its dangerous empty-results default."""
    module = types.ModuleType("fake_nl_evaluator")
    module.generate = generate
    module.DEFAULT_LLM_NL_ASSERTIONS = "openai/deepseek-flash"
    module.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {
        "api_base": api_base, "api_key": "test-key", "max_tokens": 4096,
        "metadata": {"call_name": "nl_assertions_eval"}, "timeout": 30,
        "extra_body": {"thinking": {"type": "enabled"}},
        "response_format": {"type": "json_object"},
    }

    class Evaluator:
        @classmethod
        def evaluate_nl_assertions(cls, trajectory, nl_assertions):
            message = module.generate(
                model=module.DEFAULT_LLM_NL_ASSERTIONS,
                messages=[{"role": "user", "content": json.dumps(nl_assertions)}],
                **module.DEFAULT_LLM_NL_ASSERTIONS_ARGS,
            )
            data = json.loads(message.content)
            return data.get("results", [])

    module.NLAssertionsEvaluator = Evaluator
    return module


class JudgeValidationTests(unittest.TestCase):
    def test_valid_negative_verdict_remains_a_real_negative_verdict(self):
        data = {"results": [verdict(met=False)]}
        self.assertEqual(validate_judge_response(response(json.dumps(data)), ["required fact"]), data)

    def test_blank_and_truncated_are_distinct(self):
        cases = [(None, "stop", "empty_content"), ("   ", "stop", "empty_content"),
                 ("", "length", "truncated"), ('{"results":', "stop", "invalid_json")]
        for content, finish, expected in cases:
            with self.subTest(content=content, finish=finish), self.assertRaises(JudgeResponseError) as caught:
                validate_judge_response(response(content, finish), ["required fact"])
            self.assertEqual(caught.exception.code, expected)
            self.assertEqual(caught.exception._tau2_leg, "judge")
            self.assertTrue(caught.exception._tau2_fatal_judge_response)
            self.assertNotIn("private test reasoning", str(caught.exception))

    def test_even_parseable_json_at_length_limit_is_rejected(self):
        with self.assertRaises(JudgeResponseError) as caught:
            validate_judge_response(response(json.dumps({"results": [verdict()]}), "length"), ["required fact"])
        self.assertEqual(caught.exception.code, "truncated")

    def test_empty_results_missing_results_and_incomplete_coverage_cannot_pass(self):
        for data in ({}, {"results": []}, {"results": [verdict("wrong fact")]},
                     {"results": [verdict(), verdict()]}, [], {"results": "wrong"}):
            with self.subTest(data=data), self.assertRaises(JudgeResponseError):
                validate_judge_response(response(json.dumps(data)), ["required fact"])
        with self.assertRaises(JudgeResponseError):
            validate_judge_response(response(json.dumps({"results": [verdict(), verdict()]})), ["required fact", "second fact"])

    def test_schema_does_not_coerce_string_bool_or_accept_missing_explanation(self):
        cases = [dict(verdict(), metExpectation="false"), dict(verdict(), metExpectation=0),
                 dict(verdict(), reasoning=""), dict(verdict(), expectedOutcome=7),
                 {"expectedOutcome": "required fact", "metExpectation": True}, "not an object"]
        for row in cases:
            with self.subTest(row=row), self.assertRaises(JudgeResponseError):
                validate_judge_response(response(json.dumps({"results": [row]})), ["required fact"])

    def test_reordered_complete_assertions_are_allowed(self):
        data = {"results": [verdict("second fact"), verdict()]}
        self.assertEqual(validate_judge_response(response(json.dumps(data)), ["required fact", "second fact"]), data)

    def test_invalid_caps_rejected_without_call(self):
        module = evaluator_module(lambda **kwargs: self.fail("must not call"))
        for caps in ((True, 8192), (0, 8192), (8192, 4096)):
            with self.subTest(caps=caps), self.assertRaises(ValueError):
                install_nl_judge_guard(module, first_max_tokens=caps[0], retry_max_tokens=caps[1])


class JudgeHookTests(unittest.TestCase):
    def test_single_retry_uses_original_prompt_and_explicit_caps(self):
        calls = []
        replies = [response(" "), response(json.dumps({"results": [verdict()]}))]
        def generate(**kwargs):
            calls.append(kwargs)
            return replies.pop(0)
        module = evaluator_module(generate)
        install_nl_judge_guard(module)
        install_nl_judge_guard(module)  # no nested retry loops
        with self.assertLogs("opsd.tau2_bench.judge_guard", level="WARNING") as logs:
            result = module.NLAssertionsEvaluator.evaluate_nl_assertions([], ["required fact"])
        self.assertEqual(result, [verdict()])
        self.assertEqual([call["max_tokens"] for call in calls], [4096, 8192])
        self.assertEqual(calls[0]["messages"], calls[1]["messages"])
        self.assertNotIn("test-key", "".join(logs.output))
        self.assertNotIn("private test reasoning", "".join(logs.output))

    def test_two_invalid_replies_raise_and_context_is_reset(self):
        calls = []
        def generate(**kwargs):
            calls.append(kwargs)
            return response("{}")
        module = evaluator_module(generate)
        install_nl_judge_guard(module)
        with self.assertLogs("opsd.tau2_bench.judge_guard", level="WARNING"), self.assertRaises(JudgeResponseError) as caught:
            module.NLAssertionsEvaluator.evaluate_nl_assertions([], ["required fact"])
        self.assertEqual(caught.exception.code, "attempts_exhausted")
        self.assertEqual(len(calls), 2)
        module.generate(max_tokens=77)  # outside evaluator context, original behavior remains
        self.assertEqual(calls[-1]["max_tokens"], 77)

    def test_other_provider_behavior_is_unchanged(self):
        calls = []
        def generate(**kwargs):
            calls.append(kwargs)
            return response("{}")
        module = evaluator_module(generate, "https://other.example/v1")
        install_nl_judge_guard(module)
        self.assertEqual(module.NLAssertionsEvaluator.evaluate_nl_assertions([], ["required fact"]), [])
        self.assertEqual(len(calls), 1)

    def test_transport_and_budget_failures_are_not_retried(self):
        for error in (RuntimeError("transport unavailable"), budget.ApiBudgetExceededError("stopped")):
            calls = []
            def generate(**kwargs):
                calls.append(kwargs)
                raise error
            module = evaluator_module(generate)
            install_nl_judge_guard(module)
            with self.subTest(error=error), self.assertRaises(type(error)):
                module.NLAssertionsEvaluator.evaluate_nl_assertions([], ["required fact"])
            self.assertEqual(len(calls), 1)

    def test_parallel_evaluations_do_not_mix_assertion_contexts(self):
        barrier = threading.Barrier(2)
        def generate(**kwargs):
            expected = json.loads(kwargs["messages"][0]["content"])[0]
            barrier.wait(timeout=5)
            return response(json.dumps({"results": [verdict(expected)]}))
        module = evaluator_module(generate)
        install_nl_judge_guard(module)
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda fact: module.NLAssertionsEvaluator.evaluate_nl_assertions([], [fact]), ["one", "two"]))
        self.assertEqual([result[0]["expectedOutcome"] for result in results], ["one", "two"])

    def test_each_retry_is_separately_reserved_and_settled_by_real_guard(self):
        calls = []
        replies = [response("", "length", 4096), response(json.dumps({"results": [verdict()]}), output_tokens=20)]
        class Client:
            def __init__(self, **kwargs):
                self.client_kwargs = kwargs
                self.chat = types.SimpleNamespace(completions=self)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return None
            def create(self, **kwargs):
                calls.append((self.client_kwargs, kwargs))
                raw = replies.pop(0).raw_data
                return types.SimpleNamespace(**raw, model_dump=lambda: raw)
        litellm = types.ModuleType("litellm")
        litellm.completion = lambda **kwargs: self.fail("Paid request bypassed direct SDK accounting")
        litellm.ModelResponse = lambda **kwargs: types.SimpleNamespace(**kwargs)
        llm_utils = types.ModuleType("tau2.utils.llm_utils")
        llm_utils.get_response_cost = lambda response: 0.0
        def generate(**kwargs):
            raw = litellm.completion(**kwargs)
            return types.SimpleNamespace(content=raw.choices[0]["message"]["content"], raw_data={
                "choices": raw.choices, "usage": raw.usage,
            })
        module = evaluator_module(generate)
        install_nl_judge_guard(module)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "TAU2_API_BUDGET_DIR": directory, "TAU2_API_BUDGET_CNY": "50", "TAU2_API_BUDGET_INITIAL_CNY": "0",
            "TAU2_API_USAGE_DIR": "", "TAU2_LOCAL_USER_BASE_URL": "", "TAU2_LOCAL_USER_MODEL": "",
        }), patch.dict(sys.modules, {
            "litellm": litellm, "openai": types.SimpleNamespace(OpenAI=Client), "tau2.utils.llm_utils": llm_utils,
        }):
            source.install_egress_guard(["https://api.deepseek.com/v1"])
            with self.assertLogs("opsd.tau2_bench.judge_guard", level="WARNING"):
                result = module.NLAssertionsEvaluator.evaluate_nl_assertions([], ["required fact"])
            ledger = json.loads((Path(directory) / "ledger.json").read_text())
        self.assertEqual(result, [verdict()])
        self.assertEqual(ledger["settled_calls"], 2)
        self.assertEqual(ledger["pending"], {})
        self.assertEqual(ledger["retained_unknown_calls"], 0)
        self.assertEqual(ledger["spent_units"], 200 * budget.MISS_UNITS + (4096 + 20) * budget.OUTPUT_UNITS)
        self.assertEqual([kwargs["max_tokens"] for _, kwargs in calls], [4096, 8192])
        self.assertEqual([client["max_retries"] for client, _ in calls], [0, 0])
        self.assertTrue(all(kwargs["extra_body"]["thinking"]["type"] == "enabled" for _, kwargs in calls))


if __name__ == "__main__":
    unittest.main()
