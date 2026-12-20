"""Usage logging tests: pure local responses, no SDK imports or API calls required."""

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from opsd.tau2_bench import metering, source


class UsageMeteringTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        env = patch.dict(os.environ, {
            "TAU2_API_USAGE_DIR": self.directory.name,
            # Never inherit a launcher's real shared ledger or paid SDK route in these fake calls.
            "TAU2_API_BUDGET_CNY": "", "TAU2_API_BUDGET_DIR": "",
            "TAU2_LOCAL_USER_BASE_URL": "", "TAU2_LOCAL_USER_MODEL": "",
        })
        env.start()
        self.addCleanup(env.stop)

    def records(self):
        return [
            json.loads(line)
            for path in Path(self.directory.name).glob("api-usage-*.jsonl")
            for line in path.read_text().splitlines()
        ]

    def test_deepseek_usage_and_whitelist(self):
        response = types.SimpleNamespace(
            usage=types.SimpleNamespace(
                prompt_tokens=100, completion_tokens=12,
                prompt_cache_hit_tokens=80, prompt_cache_miss_tokens=20,
            ),
            content="DO_NOT_LOG_RESPONSE_CONTENT",
            api_key="DO_NOT_LOG_SECRET",
        )
        metering.record_api_usage(leg="user", model="openai/deepseek-flash", response=response)
        record, = self.records()
        self.assertEqual(set(record), {
            "ts", "pid", "leg", "model", "prompt_tokens", "completion_tokens",
            "prompt_cache_hit_tokens", "prompt_cache_miss_tokens",
        })
        self.assertEqual(record["prompt_cache_hit_tokens"], 80)
        self.assertEqual(record["prompt_cache_miss_tokens"], 20)
        self.assertEqual(record["pid"], os.getpid())
        self.assertNotIn("DO_NOT_LOG", json.dumps(record))

    def test_standard_cached_tokens_and_unknown_usage(self):
        metering.record_api_usage(leg="judge", model="model", response={"usage": {
            "prompt_tokens": 100, "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 70},
        }})
        metering.record_api_usage(leg="judge", model="model", response={"usage": {
            "prompt_tokens": 30, "completion_tokens": 0,
        }})
        metering.record_api_usage(leg="judge", model="model", response={})
        cached, no_cache, missing = self.records()
        self.assertEqual((cached["prompt_cache_hit_tokens"], cached["prompt_cache_miss_tokens"]), (70, 30))
        self.assertEqual(no_cache["completion_tokens"], 0)
        self.assertIsNone(no_cache["prompt_cache_hit_tokens"])
        self.assertIsNone(no_cache["prompt_cache_miss_tokens"])
        self.assertIsNone(missing["prompt_tokens"])
        self.assertIsNone(missing["completion_tokens"])

    def test_only_requested_legs_and_opt_in(self):
        for leg in ("agent", "other", None):
            metering.record_api_usage(leg=leg, model="model", response={"usage": {}})
        with patch.dict(os.environ, {"TAU2_API_USAGE_DIR": ""}):
            metering.record_api_usage(leg="user", model="model", response={"usage": {}})
        self.assertEqual(self.records(), [])

    def test_explicit_local_user_is_excluded_from_paid_usage(self):
        url = "http://10.160.4.89:18730/v1"
        with patch.dict(os.environ, {"TAU2_LOCAL_USER_BASE_URL": url, "TAU2_LOCAL_USER_MODEL": "local-test-user"}):
            metering.record_api_usage(
                leg="user", model="openai/local-test-user", api_base=url,
                response={"usage": {"prompt_tokens": 100, "completion_tokens": 10}},
            )
            self.assertEqual(self.records(), [])
            metering.record_api_usage(
                leg="judge", model="openai/deepseek-flash", api_base="https://api.deepseek.com",
                response={"usage": {"prompt_tokens": 40, "completion_tokens": 5}},
            )
        record, = self.records()
        self.assertEqual((record["leg"], record["prompt_tokens"], record["completion_tokens"]), ("judge", 40, 5))

    def test_concurrent_threads_and_processes(self):
        def record(index):
            metering.record_api_usage(
                leg="user", model="model", response={"usage": {"prompt_tokens": index}},
            )
        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(record, range(150)))
        self.assertEqual(sorted(r["prompt_tokens"] for r in self.records()), list(range(150)))
        code = (
            "from opsd.tau2_bench.metering import record_api_usage; "
            "record_api_usage(leg='judge', model='model', response={'usage': {'prompt_tokens': 999}})"
        )
        children = [subprocess.Popen([sys.executable, "-c", code]) for _ in range(2)]
        for child in children:
            self.assertEqual(child.wait(timeout=15), 0)
        self.assertEqual(len(list(Path(self.directory.name).glob("api-usage-*.jsonl"))), 3)
        self.assertEqual(len(self.records()), 152)

    def test_guard_records_direct_import_without_callback_install(self):
        fake_litellm = types.ModuleType("litellm")
        response = types.SimpleNamespace(usage=types.SimpleNamespace(prompt_tokens=21, completion_tokens=3))
        fake_litellm.completion = lambda **kwargs: response
        direct_importer = types.ModuleType("tau2.utils.llm_utils")
        direct_importer.completion = fake_litellm.completion
        with patch.dict(sys.modules, {"litellm": fake_litellm, "tau2.utils.llm_utils": direct_importer}):
            with patch.dict(source._CALL_STATS, {}, clear=True):
                source.install_egress_guard(["https://api.deepseek.com/v1"])
                returned = direct_importer.completion(
                    api_base="https://api.deepseek.com/v1", model="openai/deepseek-flash",
                    metadata={"call_name": "user_response"}, api_key="DO_NOT_LOG_KEY",
                    messages=[{"role": "user", "content": "DO_NOT_LOG_PROMPT"}],
                )
        self.assertIs(returned, response)
        record, = self.records()
        self.assertEqual(record["leg"], "user")
        self.assertEqual(record["prompt_tokens"], 21)
        self.assertNotIn("DO_NOT_LOG", json.dumps(record))


if __name__ == "__main__":
    unittest.main()
