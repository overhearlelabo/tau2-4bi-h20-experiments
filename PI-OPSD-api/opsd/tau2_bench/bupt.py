"""Chat Completions transport for the BUPT gateway used by τ²."""

import os
import time
from threading import BoundedSemaphore, Lock

BUPT_BASE_URL = "https://myai.bupt.edu.cn/llm-gw/v1"
BUPT_MODEL = "deepseek-v4.1-flash"
BUPT_API_KEY_ENV = "BUPT_API_KEY"

# The rollout threads share one generator process, including its NL judge.
_slots = BoundedSemaphore(12)
_cooldown_lock = Lock()
_retry_at = 0.0
_max_retries = 2


def is_bupt_gateway(base_url: str | None) -> bool:
    return str(base_url or "").rstrip("/") == BUPT_BASE_URL


def thinking_body(extra: dict, enable_thinking: bool | None) -> dict:
    body = {key: value for key, value in extra.items() if key not in {"thinking", "reasoning_effort"}}
    if enable_thinking is not None:
        template = dict(body.get("chat_template_kwargs") or {})
        template["enable_thinking"] = enable_thinking
        body["chat_template_kwargs"] = template
    return body


def _wait_for_cooldown() -> None:
    while True:
        with _cooldown_lock:
            delay = _retry_at - time.monotonic()
        if delay <= 0:
            return
        time.sleep(delay)


def _slow_down(retry_after: str | None, attempt: int) -> None:
    global _retry_at
    try:
        requested = float(retry_after or "0")
    except ValueError:
        requested = 0.0
    delay = max(2 ** (attempt + 1), min(requested, 60.0))
    with _cooldown_lock:
        _retry_at = max(_retry_at, time.monotonic() + delay)


def bupt_completion(kwargs: dict):
    from openai import APIError, APIStatusError, RateLimitError

    from .budget import direct_completion

    if str(kwargs.get("model") or "").removeprefix("openai/") != BUPT_MODEL:
        raise ValueError(f"BUPT gateway requires model {BUPT_MODEL}")
    key = os.environ.get(BUPT_API_KEY_ENV)
    if not key:
        raise RuntimeError(f"{BUPT_API_KEY_ENV} is unset in the τ² worker")

    request = {
        **kwargs,
        "api_base": BUPT_BASE_URL,
        "api_key": key,
        "extra_body": thinking_body(kwargs.get("extra_body") or {}, None),
    }
    for attempt in range(_max_retries + 1):
        with _slots:
            _wait_for_cooldown()
            try:
                return direct_completion(request)
            except RateLimitError as exc:
                _slow_down(exc.response.headers.get("Retry-After"), attempt)
            except APIStatusError as exc:
                # Upstream logs exception messages. Keep provider bodies out of those logs.
                raise RuntimeError(f"BUPT Chat Completions returned HTTP {exc.status_code}") from None
            except APIError as exc:
                raise RuntimeError(f"BUPT Chat Completions failed ({type(exc).__name__})") from None
    raise RuntimeError(f"BUPT Chat Completions returned HTTP 429 after {_max_retries + 1} attempts")
