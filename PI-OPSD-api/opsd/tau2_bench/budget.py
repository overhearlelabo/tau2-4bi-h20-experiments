"""Fail-closed, shared CNY cap for direct DeepSeek Flash simulator/judge calls.

Both experiment arms must share TAU2_API_BUDGET_DIR. Amounts use integer 1e-8 CNY units, so all
peak-price token charges are exact. Reservations cover the model's full 1,048,576-token context
plus the explicit output cap. Failed/unknown requests keep their entire reservation; never reset
or delete the ledger to resume an exhausted run. No prompts, responses or credentials are stored.
"""

from __future__ import annotations

import fcntl
import importlib
import ipaddress
import json
import os
import socket
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
from functools import wraps
from pathlib import Path
from urllib.parse import urlparse

from .metering import _field, _token_count


UNITS_PER_CNY = 100_000_000
MAX_INPUT_TOKENS = 1_048_576
HIT_UNITS = 4     # CNY 0.04 / 1M tokens, peak price
MISS_UNITS = 200  # CNY 2 / 1M tokens, peak price
OUTPUT_UNITS = 800  # CNY 8 / 1M tokens, INCLUDING reasoning tokens
FLASH_MODELS = {"deepseek-flash", "deepseek-v4-flash"}
POLL_SECONDS = 0.1
_EXTERNAL_COST_MARKER = "tau2_shared_cny_budget_ledger"


class ApiBudgetExceededError(RuntimeError):
    """Stop the entire run: budget exhausted or reliable accounting cannot be guaranteed."""


def _units(value: str, *, limit=False) -> int:
    try:
        amount = Decimal(value)
        if not amount.is_finite() or amount < 0:
            raise ValueError
        return int((amount * UNITS_PER_CNY).to_integral_value(rounding=ROUND_FLOOR if limit else ROUND_CEILING))
    except (InvalidOperation, ValueError):
        raise ApiBudgetExceededError("Invalid API budget amount; no request was allowed.") from None


def _config():
    cap = os.environ.get("TAU2_API_BUDGET_CNY", "").strip()
    directory = os.environ.get("TAU2_API_BUDGET_DIR", "").strip()
    if not cap and not directory:
        return None
    if not cap or not directory:
        raise ApiBudgetExceededError("API budget requires both TAU2_API_BUDGET_CNY and TAU2_API_BUDGET_DIR.")
    initial = _units(os.environ.get("TAU2_API_BUDGET_INITIAL_CNY", "0.000148"))
    return Path(directory), _units(cap, limit=True), initial


def _save(directory: Path, ledger: dict) -> None:
    temporary = directory / f".ledger-{os.getpid()}-{uuid.uuid4().hex}.tmp"
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(ledger, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, directory / "ledger.json")
        (directory / "ledger.initialized").touch(exist_ok=True)
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def _reap_pending(ledger: dict) -> None:
    """Charge crashed/expired requests at their upper bound; never release uncertain charges."""
    host, now = socket.gethostname(), time.time()
    for request_id, pending in list(ledger["pending"].items()):
        dead = False
        if pending["host"] == host:
            try:
                os.kill(pending["pid"], 0)
            except ProcessLookupError:
                dead = True
            except PermissionError:
                pass
        if dead or now >= pending["expires_at"]:
            ledger["spent_units"] += pending["amount_units"]
            ledger["retained_unknown_calls"] += 1
            del ledger["pending"][request_id]


@contextmanager
def _locked(config):
    directory, limit, initial = config
    try:
        directory.mkdir(parents=True, exist_ok=True)
        fd = os.open(directory / "ledger.lock", os.O_RDWR | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            path = directory / "ledger.json"
            if path.exists():
                ledger = json.loads(path.read_text())
                if ledger["version"] != 1 or ledger["limit_units"] != limit:
                    raise ApiBudgetExceededError("Existing API budget ledger/config mismatch; no reset was performed.")
                if any(
                    not isinstance(ledger[key], int) or isinstance(ledger[key], bool) or ledger[key] < 0
                    for key in ("spent_units", "initial_units", "settled_calls", "retained_unknown_calls")
                ):
                    raise ApiBudgetExceededError("Invalid API budget ledger amounts; no reset was performed.")
                if initial > ledger["initial_units"]:
                    ledger["spent_units"] += initial - ledger["initial_units"]
                    ledger["initial_units"] = initial
            else:
                if (directory / "ledger.initialized").exists():
                    raise ApiBudgetExceededError("Initialized API budget ledger is missing; no reset was performed.")
                ledger = {
                    "version": 1, "units_per_cny": UNITS_PER_CNY, "limit_units": limit,
                    "initial_units": initial, "spent_units": initial, "pending": {},
                    "settled_calls": 0, "retained_unknown_calls": 0, "halted": False,
                }
            _reap_pending(ledger)
            try:
                yield ledger
            finally:
                _save(directory, ledger)
    except ApiBudgetExceededError:
        raise
    except Exception:
        # Do not log provider exception strings, credentials, prompts or response content.
        raise ApiBudgetExceededError("API budget ledger is unavailable or invalid; requests stopped safely.") from None


def _assert_open(ledger):
    if ledger["halted"] or ledger["spent_units"] >= ledger["limit_units"]:
        raise ApiBudgetExceededError("Shared API budget exhausted; both experiment arms must stop.")


def check_budget():
    """Read/check the shared cap before an arm or batch; does not reserve or call an API."""
    config = _config()
    if config is None:
        return None
    with _locked(config) as ledger:
        _assert_open(ledger)
        return {
            "limit_cny": ledger["limit_units"] / UNITS_PER_CNY,
            "spent_cny": ledger["spent_units"] / UNITS_PER_CNY,
            "pending_cny": sum(p["amount_units"] for p in ledger["pending"].values()) / UNITS_PER_CNY,
        }


@dataclass(frozen=True)
class Reservation:
    config: tuple
    request_id: str
    max_output_tokens: int


def is_authorized_local_user(*, leg, api_base, model) -> bool:
    """Explicitly configured private simulator replicas are exempt from the paid API cap."""
    if leg != "user":
        return False
    allowed_urls = {
        item.strip().rstrip("/")
        for item in os.environ.get("TAU2_LOCAL_USER_BASE_URL", "").split(",")
        if item.strip()
    }
    allowed_model = os.environ.get("TAU2_LOCAL_USER_MODEL", "").strip()
    if not allowed_urls or not allowed_model:
        return False
    url = str(api_base or "")
    # The openai/ prefix selects the client protocol; the served model name must match exactly.
    if url.rstrip("/") not in allowed_urls or str(model or "").removeprefix("openai/") != allowed_model:
        return False
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password or parsed.query or parsed.fragment:
        return False
    try:
        address = ipaddress.ip_address(parsed.hostname or "")
    except ValueError:
        return False  # do not trust/resolve a public or ambiguous DNS name for a cost exemption
    return address.is_private or address.is_loopback


def reserve_call(leg: str | None, kwargs: dict) -> Reservation | None:
    """Reserve atomically BEFORE calling LiteLLM; waits only for already-budgeted requests."""
    config = _config()
    if config is None:
        return None
    if is_authorized_local_user(leg=leg, api_base=kwargs.get("api_base"), model=kwargs.get("model")):
        return None
    host = urlparse(str(kwargs.get("api_base") or "")).hostname
    if leg == "agent" and host != "api.deepseek.com":
        return None  # local policy generation is not a paid DeepSeek call
    if leg not in {"user", "judge"} or host != "api.deepseek.com":
        raise ApiBudgetExceededError("Shared API budget only permits direct DeepSeek user/judge calls.")
    model = str(kwargs.get("model") or "").rsplit("/", 1)[-1].lower()
    if model not in FLASH_MODELS:
        raise ApiBudgetExceededError("Shared API budget has prices only for DeepSeek Flash; request blocked.")
    maximum = kwargs.get("max_tokens")
    if not isinstance(maximum, int) or isinstance(maximum, bool) or not 0 < maximum <= MAX_INPUT_TOKENS:
        raise ApiBudgetExceededError("Budgeted calls require an explicit, bounded max_tokens.")
    extra = kwargs.get("extra_body") or {}
    if (
        kwargs.get("n", 1) != 1 or kwargs.get("stream", False) or kwargs.get("client") is not None
        or kwargs.get("max_completion_tokens") is not None
        or any(key in extra for key in ("max_tokens", "max_completion_tokens", "n", "stream"))
    ):
        raise ApiBudgetExceededError("Unsupported call configuration would invalidate the API budget bound.")
    try:
        timeout = float(kwargs.get("timeout", 300))
        if not 0 < timeout <= 3600:
            raise ValueError
    except (TypeError, ValueError):
        raise ApiBudgetExceededError("Budgeted calls require a finite request timeout of at most one hour.") from None
    # Set BOTH LiteLLM's outer retry policy and the OpenAI SDK retry configuration.
    kwargs["num_retries"] = 0
    kwargs["max_retries"] = 0
    amount = MAX_INPUT_TOKENS * MISS_UNITS + maximum * OUTPUT_UNITS
    request_id = uuid.uuid4().hex
    while True:
        with _locked(config) as ledger:
            _assert_open(ledger)
            if ledger["spent_units"] + amount > ledger["limit_units"]:
                ledger["halted"] = True
                raise ApiBudgetExceededError("Remaining shared budget cannot cover one worst-case API request; both arms must stop.")
            held = sum(pending["amount_units"] for pending in ledger["pending"].values())
            if ledger["spent_units"] + held + amount <= ledger["limit_units"]:
                ledger["pending"][request_id] = {
                    "amount_units": amount, "pid": os.getpid(), "host": socket.gethostname(),
                    "created_at": time.time(), "expires_at": time.time() + timeout + 60,
                    "leg": leg, "model": model,
                }
                return Reservation(config, request_id, maximum)
        time.sleep(POLL_SECONDS)


def settle(reservation: Reservation | None, response=None) -> None:
    """Settle known usage at peak prices; keep the full hold for failures or missing usage."""
    if reservation is None:
        return
    usage = _field(response, "usage")
    prompt = _token_count(usage, "prompt_tokens")
    output = _token_count(usage, "completion_tokens")
    hit = _token_count(usage, "prompt_cache_hit_tokens")
    if hit is None:
        hit = _token_count(_field(usage, "prompt_tokens_details"), "cached_tokens")
    with _locked(reservation.config) as ledger:
        pending = ledger["pending"].pop(reservation.request_id, None)
        if pending is None:
            return  # already retained after expiry/crash or settled; never refund unknown requests
        known = prompt is not None and output is not None
        if known:
            cached = hit if hit is not None and hit <= prompt else 0
            charge = cached * HIT_UNITS + (prompt - cached) * MISS_UNITS + output * OUTPUT_UNITS
            if prompt > MAX_INPUT_TOKENS or output > reservation.max_output_tokens or charge > pending["amount_units"]:
                ledger["spent_units"] += max(charge, pending["amount_units"])
                ledger["halted"] = True
                raise ApiBudgetExceededError("Provider usage exceeded the declared token bound; further API calls stopped.")
            ledger["spent_units"] += charge
            ledger["settled_calls"] += 1
        else:
            ledger["spent_units"] += pending["amount_units"]
            ledger["retained_unknown_calls"] += 1


def direct_completion(kwargs: dict, *, max_retries: int = 0):
    """One paid SDK request, bypassing LiteLLM's internal reformatted-message retry loops.

    The caller has already reserved this request. Returning the RAW SDK response lets budget and
    usage logging see provider cache counts before a LiteLLM response adapter can normalize them.
    """
    import random
    import time
    from openai import (
        APIConnectionError,
        APIStatusError,
        APITimeoutError,
        InternalServerError,
        OpenAI,
        RateLimitError,
    )

    allowed = (
        "messages", "max_tokens", "temperature", "top_p", "presence_penalty", "frequency_penalty",
        "stop", "response_format", "tools", "tool_choice", "parallel_tool_calls", "seed",
        "logprobs", "top_logprobs", "extra_body",
    )
    request = {key: kwargs[key] for key in allowed if key in kwargs and kwargs[key] is not None}
    request["model"] = str(kwargs["model"]).removeprefix("openai/")
    extra_retries = 0
    if max_retries > 0:
        try:
            extra_retries = max(0, int(os.environ.get("TAU2_DIRECT_TRANSIENT_RETRIES", "0") or 0))
        except ValueError:
            extra_retries = 0
    # reasoning_effort='none' is a LiteLLM/OpenAI knob, not DeepSeek's switch. The latter stays in
    # extra_body.thinking (user disabled; judge may be enabled within its same max_tokens cap).
    with OpenAI(
        api_key=kwargs.get("api_key"), base_url=kwargs["api_base"],
        max_retries=max_retries, timeout=kwargs.get("timeout", 300),
    ) as client:
        for attempt in range(extra_retries + 1):
            try:
                return client.chat.completions.create(**request)
            except (InternalServerError, RateLimitError, APIConnectionError, APITimeoutError):
                if attempt >= extra_retries:
                    raise
            except APIStatusError as exc:
                status = getattr(exc, "status_code", None)
                if status not in {408, 429, 500, 502, 503, 504} or attempt >= extra_retries:
                    raise
            delay = min(30.0, 2.0 * (2 ** attempt)) + random.uniform(0.0, 0.5)
            time.sleep(delay)


def _install_tau2_external_cost_compat() -> None:
    """Handle explicitly tagged external CNY accounting or local policy zero API fees.

    Pinned tau2 calls completion_cost directly, which does NOT consume response_cost metadata.
    Its old behavior on this unknown Flash model was to log an ERROR and return 0.0. Preserve that
    numeric behavior without the repeated error; 0 here means external accounting, not a free API.
    Local policy calls have zero external API fees (GPU compute is not an API charge). Every
    response without either explicit marker still follows tau2's original estimator.
    """
    llm_utils = importlib.import_module("tau2.utils.llm_utils")
    original = llm_utils.get_response_cost
    if getattr(original, "_tau2_external_cost_compat", False):
        return

    @wraps(original)
    def get_response_cost(response, *args, **kwargs):
        hidden = getattr(response, "_hidden_params", None)
        if isinstance(hidden, dict):
            if hidden.get("tau2_external_cost_accounting") == _EXTERNAL_COST_MARKER:
                return 0.0
            if hidden.get("tau2_local_policy_zero_api_cost") is True:
                return 0.0
            if hidden.get("tau2_local_user_zero_api_cost") is True:
                return 0.0
        return original(response, *args, **kwargs)

    get_response_cost._tau2_external_cost_compat = True
    llm_utils.get_response_cost = get_response_cost


def to_tau2_response(raw_response):
    """Adapt only a budgeted SDK response; accounting has already consumed its original usage."""
    from litellm import ModelResponse

    response = ModelResponse(**raw_response.model_dump())
    hidden = dict(getattr(response, "_hidden_params", None) or {})
    hidden.update({
        "custom_llm_provider": "deepseek",
        "tau2_external_cost_accounting": _EXTERNAL_COST_MARKER,
        "tau2_external_cost_currency": "CNY",
    })
    # Do not set response_cost: LiteLLM interprets that field as USD, while our ledger uses CNY
    # peak-price upper bounds. Converting one into the other would fabricate an actual USD bill.
    response._hidden_params = hidden
    _install_tau2_external_cost_compat()
    return response


def mark_local_policy_response(response, *, leg, api_base, allowed_hosts):
    """Tag only an allowlisted policy call to loopback/private IP as zero external API cost.

    A public HTTP endpoint is not necessarily self-hosted. Unlike sampling-parameter detection,
    this cost decision therefore does NOT treat every http:// URL as local; unrecognized DNS
    names and public addresses retain tau2's original estimator.
    """
    if leg != "agent":
        return response
    parsed = urlparse(str(api_base or ""))
    if parsed.netloc not in allowed_hosts or parsed.scheme not in {"http", "https"}:
        return response
    host = parsed.hostname or ""
    local = host == "localhost"
    if not local:
        try:
            address = ipaddress.ip_address(host)
            local = address.is_loopback or address.is_private
        except ValueError:
            pass
    if not local:
        return response
    hidden = dict(getattr(response, "_hidden_params", None) or {})
    hidden["tau2_local_policy_zero_api_cost"] = True
    response._hidden_params = hidden
    _install_tau2_external_cost_compat()
    return response


def mark_local_user_response(response, *, leg, api_base, model, allowed_hosts):
    """Mark the explicitly authorized private user simulator, never the paid judge."""
    if urlparse(str(api_base or "")).netloc not in allowed_hosts:
        return response
    if not is_authorized_local_user(leg=leg, api_base=api_base, model=model):
        return response
    hidden = dict(getattr(response, "_hidden_params", None) or {})
    hidden["tau2_local_user_zero_api_cost"] = True
    response._hidden_params = hidden
    _install_tau2_external_cost_compat()
    return response
