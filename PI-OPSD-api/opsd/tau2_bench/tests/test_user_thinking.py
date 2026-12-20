"""Offline checks for the user simulator's private-reasoning boundary."""

import copy
import json
import os
import stat
import sys
import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from opsd.tau2_bench import source


class UserThinkingTests(unittest.TestCase):
    def setUp(self):
        names = (
            "tau2", "tau2.utils", "tau2.utils.llm_utils", "tau2.agent",
            "tau2.agent.llm_agent", "tau2.user", "tau2.user.user_simulator",
        )
        self.modules = {name: types.ModuleType(name) for name in names}
        for name, module in self.modules.items():
            if "." in name:
                parent, attr = name.rsplit(".", 1)
                setattr(self.modules[parent], attr, module)
        self.llm = self.modules["tau2.utils.llm_utils"]
        self.agent = self.modules["tau2.agent.llm_agent"]
        self.user = self.modules["tau2.user.user_simulator"]
        self.request = {"model": "openai/test-user", "metadata": {"call_name": "user_response"},
                        "messages": [{"role": "user", "content": "benchmark fixture"}]}
        def generate(**kwargs):
            source._capture_user_diagnostic_request(kwargs.get("diagnostic_request", self.request))
            if kwargs.get("raise_inner"):
                raise RuntimeError("original generation error")
            message = copy.deepcopy(self.message)
            if kwargs.get("diagnostic_request"):
                message.raw_data["id"] = kwargs["diagnostic_request"]["messages"][0]["content"]
            return message
        self.llm.generate = self.agent.generate = self.user.generate = generate
        environment = patch.dict(os.environ, {"TAU2_USER_DIAGNOSTICS_DIR": ""})
        environment.start()
        self.addCleanup(environment.stop)
        modules = patch.dict(sys.modules, self.modules)
        modules.start()
        self.addCleanup(modules.stop)
        source.install_thinking_normalization()

    def response(self, content, raw_data=None):
        self.message = types.SimpleNamespace(
            content=content,
            raw_data={"choices": [{"message": {}}]} if raw_data is None else raw_data,
        )
        return self.user.generate()

    def test_closed_block_keeps_only_final_stop(self):
        response = self.response("<think>private scenario</think>\n\n###STOP###")
        self.assertEqual(response.content, "###STOP###")
        self.assertEqual(response.raw_data["choices"][0]["message"]["reasoning_content"], "private scenario")

    def test_stop_mentioned_only_in_reasoning_does_not_stop(self):
        response = self.response("<think>Do not say ###STOP### yet.</think>\nPlease check the other item.")
        self.assertEqual(response.content, "Please check the other item.")
        self.assertNotIn("###STOP###", response.content)

    def test_unclosed_block_is_empty_for_existing_validation(self):
        response = self.response("<think>Consider ###STOP### but keep thinking")
        self.assertEqual(response.content, "")
        self.assertIn("###STOP###", response.raw_data["choices"][0]["message"]["reasoning_content"])

    def test_unclosed_block_does_not_leak_with_malformed_metadata(self):
        response = self.response("<think>private", {"choices": None})
        self.assertEqual(response.content, "")

    def test_parser_provided_reasoning_and_plain_content_unchanged(self):
        raw = {"choices": [{"message": {"reasoning_content": "already parsed"}}]}
        response = self.response("###STOP###", raw)
        self.assertEqual(response.content, "###STOP###")
        self.assertEqual(response.raw_data, raw)

    def test_policy_unclosed_block_behavior_unchanged(self):
        self.response("<think>unfinished policy thought")
        self.assertEqual(self.agent.generate().content, "<think>unfinished policy thought")

    def test_installation_is_idempotent(self):
        installed = self.user.generate
        source.install_thinking_normalization()
        self.assertIs(self.user.generate, installed)

    def test_diagnostic_preserves_response_and_exact_json_messages_without_credentials(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TAU2_USER_DIAGNOSTICS_DIR": directory}):
            self.request.update(api_key="NEVER_RECORD_THIS", headers={"Authorization": "NEVER_RECORD_THIS"},
                                max_tokens=4096, extra_body={"chat_template_kwargs": {"enable_thinking": True},
                                                           "api_key": "NEVER_RECORD_THIS"})
            raw = {"id": "completion-id", "model": "test-user", "api_key": "NEVER_RECORD_THIS",
                   "choices": [{"finish_reason": "length", "message": {"content": "<think>private ###STOP###"}}],
                   "usage": {"completion_tokens": 4096, "prompt_tokens": 123,
                             "completion_tokens_details": {"reasoning_tokens": 4096, "api_key": "NEVER_RECORD_THIS"}}}
            response = self.response("<think>private ###STOP###", raw)
            self.assertEqual(response.content, "")
            files = list(Path(directory).glob("*.json"))
            self.assertEqual(len(files), 1)
            record = json.loads(files[0].read_text())
            self.assertEqual(record["request"]["messages"], self.request["messages"])
            self.assertEqual(record["response"]["id"], "completion-id")
            self.assertEqual(record["response"]["finish_reason"], "length")
            self.assertEqual(record["response"]["usage"]["completion_tokens"], 4096)
            self.assertEqual(record["content_before_user_filter"], "<think>private ###STOP###")
            self.assertNotIn("NEVER_RECORD_THIS", files[0].read_text())
            self.assertEqual(stat.S_IMODE(files[0].stat().st_mode), 0o600)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])
            self.assertIsNone(source._USER_DIAGNOSTIC_CONTEXT.get())

    def test_diagnostic_only_records_invalid_output_and_is_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            self.response("<think>unfinished")
            self.assertEqual(list(Path(directory).iterdir()), [])
            with patch.dict(os.environ, {"TAU2_USER_DIAGNOSTICS_DIR": directory}):
                self.response("<think>reason</think>\nValid user answer")
                self.assertEqual(list(Path(directory).iterdir()), [])
                self.response("", {"choices": [{"message": {"content": None, "reasoning_content": "parsed thought"}, "finish_reason": "length"}]})
                record = json.loads(next(Path(directory).glob("*.json")).read_text())
                self.assertEqual(record["reason"], "empty_final_content")
                self.assertEqual(record["response"]["message"]["reasoning_content"], "parsed thought")

    def test_request_bound_omits_whole_messages_and_does_not_truncate_them(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TAU2_USER_DIAGNOSTICS_DIR": directory}):
            self.request["messages"] = [{"role": "user", "content": "x" * (1024 * 1024 + 1)}]
            self.response("<think>unfinished")
            path = next(Path(directory).glob("*.json"));record = json.loads(path.read_text())
            self.assertNotIn("messages", record["request"])
            self.assertIn("messages_sha256", record["request"])
            self.assertIn("messages_omitted", record["request"])
            self.assertLessEqual(path.stat().st_size, source._USER_DIAGNOSTIC_MAX_BYTES)

    def test_pathological_response_is_bounded_and_truncation_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TAU2_USER_DIAGNOSTICS_DIR": directory}):
            content = "<think>" + "x" * 100000
            self.response(content, {"choices": [{"message": {"content": content}}]})
            path = next(Path(directory).glob("*.json"));record = json.loads(path.read_text())
            self.assertLessEqual(path.stat().st_size, source._USER_DIAGNOSTIC_MAX_BYTES)
            self.assertEqual(record["response"]["message"]["content_truncated"]["original_chars"], len(content))
            self.assertEqual(record["content_before_user_filter_truncated"]["original_chars"], len(content))
            self.assertEqual(record["normalized_content"], "")

    def test_diagnostic_write_failure_preserves_empty_user_failure_and_context_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            not_a_directory = Path(directory) / "file";not_a_directory.write_text("fixture")
            with patch.dict(os.environ, {"TAU2_USER_DIAGNOSTICS_DIR": str(not_a_directory)}):
                self.assertEqual(self.response("<think>unfinished").content, "")
                with self.assertRaisesRegex(RuntimeError, "original generation error"):
                    self.user.generate(raise_inner=True)
                self.assertIsNone(source._USER_DIAGNOSTIC_CONTEXT.get())

    def test_concurrent_calls_keep_request_response_association(self):
        self.response("<think>unfinished")
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TAU2_USER_DIAGNOSTICS_DIR": directory}):
            def call(i):
                request = copy.deepcopy(self.request)
                request["messages"][0]["content"] = str(i)
                response = self.user.generate(diagnostic_request=request)
                self.assertIsNone(source._USER_DIAGNOSTIC_CONTEXT.get())
                return response.content
            with ThreadPoolExecutor(max_workers=8) as pool:
                self.assertEqual(list(pool.map(call, range(32))), [""] * 32)
            records = [json.loads(p.read_text()) for p in Path(directory).glob("*.json")]
            self.assertEqual(len(records), 32)
            for record in records:
                self.assertEqual(record["response"]["id"], record["request"]["messages"][0]["content"])
            self.assertEqual(len({r["diagnostic_id"] for r in records}), 32)


if __name__ == "__main__":
    unittest.main()
