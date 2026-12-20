"""Strict, bounded validation for the redirected DeepSeek NL-assertion judge.

This module never calls a provider itself.  Each attempt calls the original tau2 ``generate``
function, so the installed egress/budget wrapper reserves and settles every SDK request separately.
The original evaluator still constructs its prompt and parses its result.  A ContextVar lets us
validate the reply *before* that parser without changing the pinned upstream checkout.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

from .bupt import is_bupt_gateway


_LOG = logging.getLogger(__name__)
_RESULTS_FORMAT = """FORMAT
Return one JSON object with "results" as its only top-level key.
"results" must be an array with exactly one object for each expected outcome.
Every result must contain "expectedOutcome" copied verbatim from the input,
"reasoning" as a short nonempty explanation, and "metExpectation" as a JSON boolean.
Example: {"results":[{"expectedOutcome":"Example outcome","reasoning":"Brief evidence.","metExpectation":true}]}"""


class JudgeResponseError(RuntimeError):
    """A judge did not produce a valid verdict; this is never a task failure/reward zero.

    Episode/batch callers must propagate this exception rather than convert it to a sample.
    ``_tau2_leg`` also preserves attribution for diagnostic callers.
    """

    _tau2_leg = "judge"
    _tau2_fatal_judge_response = True

    def __init__(self, code: str, *, diagnostics: dict[str, Any] | None = None):
        self.code = code
        self.diagnostics = dict(diagnostics or {})
        # Only allowlisted numeric/structural diagnostics belong here, never model output or keys.
        super().__init__(f"NL judge response invalid ({code}): {json.dumps(self.diagnostics, sort_keys=True)}")


@dataclass(frozen=True)
class _Attempt:
    expected_outcomes: tuple[str, ...]
    index: int
    max_tokens: int


_ATTEMPT: ContextVar[_Attempt | None] = ContextVar("tau2_nl_judge_attempt", default=None)


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def response_diagnostics(message: Any) -> dict[str, Any]:
    """Return text-free diagnostics, preserving the distinction between blank and truncated."""
    content = _field(message, "content")
    raw = _field(message, "raw_data") or {}
    choices = _field(raw, "choices") or []
    choice = choices[0] if isinstance(choices, list) and choices else None
    raw_message = _field(choice, "message")
    reasoning = _field(raw_message, "reasoning_content")
    finish_reason = _field(choice, "finish_reason")
    usage = _field(raw, "usage") or _field(message, "usage") or {}
    result: dict[str, Any] = {
        "content_chars": len(content) if isinstance(content, str) else None,
        "content_nonspace_chars": len(content.strip()) if isinstance(content, str) else None,
        "reasoning_chars": len(reasoning) if isinstance(reasoning, str) else None,
        "finish_reason": finish_reason if finish_reason in {"stop", "length", "tool_calls", "content_filter", None} else "other",
    }
    for name in ("prompt_tokens", "completion_tokens"):
        value = _field(usage, name)
        result[name] = value if type(value) is int and value >= 0 else None
    return result


def validate_judge_response(message: Any, expected_outcomes: Sequence[str]) -> dict[str, Any]:
    """Reject blank/truncated JSON and incomplete or incorrectly typed assertion coverage."""
    diagnostics = response_diagnostics(message)

    def fail(code: str) -> None:
        raise JudgeResponseError(code, diagnostics=diagnostics)

    if diagnostics["finish_reason"] == "length":
        fail("truncated")
    content = _field(message, "content")
    if not isinstance(content, str) or not content.strip():
        fail("empty_content")
    try:
        def invalid_constant(_value: str) -> None:
            raise ValueError("non-JSON numeric constant")
        data = json.loads(content, parse_constant=invalid_constant)
    except (ValueError, TypeError):
        fail("invalid_json")
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        fail("missing_results")
    results = data["results"]
    if not expected_outcomes or len(results) != len(expected_outcomes):
        fail("assertion_count_mismatch")
    outcomes = []
    for row in results:
        if not isinstance(row, dict):
            fail("invalid_result")
        if type(row.get("metExpectation")) is not bool:
            fail("invalid_verdict_type")
        if not isinstance(row.get("expectedOutcome"), str) or not row["expectedOutcome"].strip():
            fail("invalid_outcome_type")
        if not isinstance(row.get("reasoning"), str) or not row["reasoning"].strip():
            fail("invalid_reasoning_type")
        outcomes.append(row["expectedOutcome"])
    # Counts alone miss duplicated verdicts and assertions silently omitted/replaced by the judge.
    if Counter(outcomes) != Counter(expected_outcomes):
        fail("assertion_coverage_mismatch")
    return data


def _caps(first_max_tokens: int, retry_max_tokens: int) -> tuple[int, int]:
    if any(type(value) is not int or value <= 0 for value in (first_max_tokens, retry_max_tokens)):
        raise ValueError("Judge output caps must be positive integers")
    if retry_max_tokens < first_max_tokens:
        raise ValueError("Judge retry output cap must be at least the first cap")
    return first_max_tokens, retry_max_tokens


def run_judge_with_retry(
    evaluate: Callable[[], Any],
    expected_outcomes: Sequence[str],
    *,
    first_max_tokens: int = 4096,
    retry_max_tokens: int = 8192,
) -> Any:
    """Run at most two attempts, retrying only structurally invalid judge replies.

    Budget, transport, and unrelated evaluator exceptions propagate immediately.  A retry makes
    a new complete request; it never continues partial reasoning or parses it as a final verdict.
    """
    caps = _caps(first_max_tokens, retry_max_tokens)
    expected = tuple(expected_outcomes)
    if not expected or any(not isinstance(value, str) or not value.strip() for value in expected):
        raise ValueError("Judge expectations must be a nonempty sequence of nonempty strings")
    for index, cap in enumerate(caps, start=1):
        token = _ATTEMPT.set(_Attempt(expected, index, cap))
        try:
            return evaluate()
        except JudgeResponseError as exc:
            event = {
                "event": "tau2_judge_invalid_response",
                "attempt": index,
                "max_tokens": cap,
                "code": exc.code,
                "will_retry": index < len(caps),
                **exc.diagnostics,
            }
            _LOG.warning("%s", json.dumps(event, sort_keys=True))
            if index == len(caps):
                raise JudgeResponseError(
                    "attempts_exhausted",
                    diagnostics={"attempts": index, "last_error": exc.code, **exc.diagnostics},
                ) from exc
        finally:
            _ATTEMPT.reset(token)
    raise AssertionError("unreachable")


def install_nl_judge_guard(
    nl_module: Any,
    *,
    first_max_tokens: int = 4096,
    retry_max_tokens: int = 8192,
) -> None:
    """Wrap only the NL judge's DeepSeek path, leaving other providers unchanged.

    Call after assigning ``DEFAULT_LLM_NL_ASSERTIONS_ARGS`` in ``redirect_nl_judge``. Installation
    is idempotent; later calls update the caps without stacking retry wrappers. The wrapping is
    module-local, so neither agent generation nor user generation is affected.
    """
    caps = _caps(first_max_tokens, retry_max_tokens)
    state = getattr(nl_module, "_tau2_judge_guard", None)
    if state is not None:
        state["caps"] = caps
        return
    state = {"caps": caps}
    original_generate = nl_module.generate
    original_evaluate = nl_module.NLAssertionsEvaluator.evaluate_nl_assertions

    @wraps(original_generate)
    def guarded_generate(*args: Any, **kwargs: Any) -> Any:
        attempt = _ATTEMPT.get()
        if attempt is None:
            return original_generate(*args, **kwargs)
        # Re-enter the original generate/egress wrapper on EVERY attempt. Never call the SDK here.
        kwargs = {**kwargs, "max_tokens": attempt.max_tokens}
        messages = kwargs.get("messages")
        if messages and _field(messages[0], "role") == "system":
            system = messages[0]
            content = _field(system, "content")
            if isinstance(content, str):
                # The stock FORMAT lists result-row fields as top-level fields and then shows
                # an example with a results array. Preserve TASK and replace just that section.
                task = content.partition("\n        FORMAT\n")[0].rstrip()
                corrected = f"{task}\n\n{_RESULTS_FORMAT}"
                if attempt.index > 1:
                    corrected += '\nThe previous reply was invalid. Include the top-level "results" array.'
                updated = ({**system, "content": corrected} if isinstance(system, dict)
                           else system.model_copy(update={"content": corrected}))
                kwargs["messages"] = [updated, *messages[1:]]
        message = original_generate(*args, **kwargs)
        validate_judge_response(message, attempt.expected_outcomes)
        return message

    @wraps(original_evaluate)
    def guarded_evaluate(cls: Any, trajectory: Any, nl_assertions: Sequence[str]) -> Any:
        args = nl_module.DEFAULT_LLM_NL_ASSERTIONS_ARGS
        base_url = args.get("api_base")
        if not nl_assertions or (
            urlparse(str(base_url or "")).hostname != "api.deepseek.com" and not is_bupt_gateway(base_url)
        ):
            return original_evaluate(trajectory, nl_assertions)
        first, retry = state["caps"]
        return run_judge_with_retry(
            lambda: original_evaluate(trajectory, nl_assertions),
            nl_assertions,
            first_max_tokens=first,
            retry_max_tokens=retry,
        )

    nl_module.generate = guarded_generate
    nl_module.NLAssertionsEvaluator.evaluate_nl_assertions = classmethod(guarded_evaluate)
    nl_module._tau2_judge_guard = state
