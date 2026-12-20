"""Per-leg token/cost metering for τ² runs.

τ1 read cost straight off its own HTTP client (the ``x-litellm-response-cost`` header).  Here litellm
owns the socket, so we register a ``success_callback`` instead and attribute each completion to a leg
(``agent`` / ``user`` / ``judge``) by its ``call_name``.  Keeping the judge separate matters: it is an
*outbound frontier-model* cost incurred inside the reward function, and conflating it with the user
simulator hides it.

For provider billing, set ``TAU2_API_USAGE_DIR``. The completion wrapper synchronously writes a
whitelist of raw usage counts for user/judge responses, independently of the optional cost callback.
Each host/PID owns a JSONL file; no prompts, response text, credentials or estimated prices are saved.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# We tag each leg via a ``metadata={"call_name": ...}`` kwarg on its llm_args, because tau2's own
# ``call_name`` argument to generate() is consumed for logging and never reaches litellm.  The judge's
# real call_name upstream is "nl_assertions_eval" (verified against the pinned checkout).
_LEG_BY_CALL_NAME = {
    "agent_response": "agent",
    "user_response": "user",
    "nl_assertions": "judge",
    "nl_assertions_eval": "judge",
}

_lock = threading.Lock()
_totals: dict[str, dict[str, float]] = defaultdict(
    lambda: {"calls": 0.0, "prompt_tokens": 0.0, "completion_tokens": 0.0, "cost_usd": 0.0}
)

_usage_lock = threading.Lock()
_usage_warning_shown = False


def _reset_usage_lock() -> None:
    # A child must not inherit a lock held by a now-absent parent thread.
    global _usage_lock, _usage_warning_shown
    _usage_lock = threading.Lock()
    _usage_warning_shown = False


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_usage_lock)


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)


def _token_count(value: Any, name: str) -> int | None:
    count = _field(value, name)
    # Missing counts must stay unknown, not become a misleading zero-cost request.
    return count if isinstance(count, int) and not isinstance(count, bool) and count >= 0 else None


def record_api_usage(*, leg: str | None, model: str | None, response: Any, api_base: str | None = None) -> None:
    """Record one successful top-level simulator/judge response, without inspecting its text.

    This is called synchronously by the egress wrapper in training AND evaluation. It deliberately
    does not use success_callback: callbacks may finish after the batch metrics are collected.
    Retries that fail without returning usage cannot be counted here; these logs are not a billing
    receipt for such requests. An absent cache breakdown remains null for later cost bounds.
    """

    global _usage_warning_shown
    output_dir = os.environ.get("TAU2_API_USAGE_DIR", "").strip()
    if not output_dir or leg not in {"user", "judge"}:
        return
    # The explicit private simulator is GPU compute, not a paid API. Exclude it from this billing
    # stream rather than allowing downstream cost summaries to assign Flash prices to its tokens.
    from .budget import is_authorized_local_user

    if is_authorized_local_user(leg=leg, api_base=api_base, model=model):
        return
    try:
        usage = _field(response, "usage")
        prompt = _token_count(usage, "prompt_tokens")
        completion = _token_count(usage, "completion_tokens")
        hit = _token_count(usage, "prompt_cache_hit_tokens")
        miss = _token_count(usage, "prompt_cache_miss_tokens")
        if hit is None:
            hit = _token_count(_field(usage, "prompt_tokens_details"), "cached_tokens")
        if miss is None and prompt is not None and hit is not None and hit <= prompt:
            miss = prompt - hit
        if hit is None and prompt is not None and miss is not None and miss <= prompt:
            hit = prompt - miss
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "pid": os.getpid(),
            "leg": leg,
            "model": model,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "prompt_cache_hit_tokens": hit,
            "prompt_cache_miss_tokens": miss,
        }
        # Hostname prevents equal PIDs on different Ray nodes sharing the same file.
        host = "".join(c for c in socket.gethostname() if c.isalnum() or c in "-_.") or "host"
        line = json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n"
        with _usage_lock:
            directory = Path(output_dir)
            directory.mkdir(parents=True, exist_ok=True)
            # Open/close per record: flushed before returning, no inherited file handles after fork.
            with (directory / f"api-usage-{host}-{os.getpid()}.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(line)
    except Exception:  # noqa: BLE001 - instrumentation must not fail an otherwise valid episode
        if not _usage_warning_shown:
            _usage_warning_shown = True
            # Do not print exception text: it may contain sensitive provider/response information.
            print("[tau2] API usage logging failed; token totals may be incomplete.", file=sys.stderr, flush=True)


def _leg_for(kwargs: dict[str, Any]) -> str:
    name = kwargs.get("call_name")
    if not name:
        params = kwargs.get("litellm_params") or {}
        meta = params.get("metadata") or {}
        name = meta.get("call_name")
    return _LEG_BY_CALL_NAME.get(str(name), "other")


def _record(kwargs: dict[str, Any], response: Any) -> None:
    leg = _leg_for(kwargs)
    usage = getattr(response, "usage", None)
    cost = 0.0
    hidden = getattr(response, "_hidden_params", None) or {}
    if isinstance(hidden, dict):
        cost = float(hidden.get("response_cost") or 0.0)
    if not cost:
        slo = kwargs.get("standard_logging_object") or {}
        if isinstance(slo, dict):
            cost = float(slo.get("response_cost") or 0.0)
    with _lock:
        bucket = _totals[leg]
        bucket["calls"] += 1
        bucket["prompt_tokens"] += float(getattr(usage, "prompt_tokens", 0) or 0)
        bucket["completion_tokens"] += float(getattr(usage, "completion_tokens", 0) or 0)
        bucket["cost_usd"] += cost


def install() -> None:
    """Register the cost callback (idempotent)."""

    import litellm

    def success_callback(kwargs, response, start_time, end_time):  # noqa: ANN001
        try:
            _record(kwargs, response)
        except Exception:  # noqa: BLE001 - metering must never break a run
            pass

    for existing in litellm.success_callback:
        if getattr(existing, "_tau2_metering", False):
            return
    success_callback._tau2_metering = True  # type: ignore[attr-defined]
    litellm.success_callback = [*litellm.success_callback, success_callback]


def snapshot() -> dict[str, dict[str, float]]:
    """Cumulative per-leg usage since process start."""

    with _lock:
        return {leg: dict(vals) for leg, vals in _totals.items()}


def flat_metrics(prefix_map: dict[str, str] | None = None) -> dict[str, float]:
    """Flatten to W&B-style keys, e.g. ``sim/api_cost_usd_total``, ``judge/calls_total``."""

    prefix_map = prefix_map or {"agent": "policy", "user": "sim", "judge": "judge", "other": "other"}
    out: dict[str, float] = {}
    for leg, vals in snapshot().items():
        prefix = prefix_map.get(leg, leg)
        out[f"{prefix}/api_cost_usd_total"] = vals["cost_usd"]
        out[f"{prefix}/calls_total"] = vals["calls"]
        out[f"{prefix}/prompt_tokens_total"] = vals["prompt_tokens"]
        out[f"{prefix}/completion_tokens_total"] = vals["completion_tokens"]
    return out
