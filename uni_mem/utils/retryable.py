"""Transient-vs-permanent error classification + a bounded-backoff retry helper.

Why this exists
===============
The teacher/eval rollouts talk to an OpenAI-compatible relay that occasionally
drops a request mid-flight — ``APIConnectionError: Connection error.`` (a proxy
reset, a TLS blip, a brief 5xx/429). Before this module, two places handled that
badly:

  * ``teacher_client.chat`` retried EVERY exception the same way, so a permanent
    400 (malformed request / context-length) still burned the full backoff budget
    before failing.
  * The episode loop treated ANY ``chat`` failure as terminal — one transient
    blip aborted a multi-hour episode and scored it on a half-built store.

``is_transient`` splits errors into "retry, the relay may recover" vs "give up,
retrying can't help". ``call_with_retry`` wraps a call in bounded exponential
backoff gated on that classification. The ``chat`` clients use it for fast
in-call retries; the rollouts wrap the whole ``chat`` in a second, longer-backoff
layer so an expensive episode survives a multi-minute outage instead of dying.

Classification is by class NAME + ``status_code`` only (never imports ``openai``
/ ``httpx`` at module scope), so this stays importable in the GPU-less local env
where those SDKs may be absent. Unknown errors default to PERMANENT — we only
retry what we are confident is a transient network/server condition.
"""
from __future__ import annotations

import logging
import time
from typing import Callable, TypeVar

_logger = logging.getLogger(__name__)

T = TypeVar("T")

# Class names that always mean "the request never got a real answer; retry".
# Covers the OpenAI SDK (APIConnectionError / APITimeoutError / RateLimitError /
# InternalServerError), httpx transport errors, and stdlib socket errors — matched
# by bare name so we never import the SDKs here.
_TRANSIENT_NAMES = frozenset({
    "APIConnectionError",
    "APITimeoutError",
    "APIConnectionResetError",
    "RateLimitError",
    "InternalServerError",
    "ServiceUnavailableError",
    "APIResponseValidationError",
    # httpx / anyio transport layer
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "ReadError",
    "WriteError",
    "RemoteProtocolError",
    "ProtocolError",
    "NetworkError",
    # stdlib
    "ConnectionError",
    "ConnectionResetError",
    "TimeoutError",
})

# Class names that always mean "the request was rejected on its merits; a retry
# will fail identically". A 400 for context-length, a 401 for a bad key, etc.
_PERMANENT_NAMES = frozenset({
    "BadRequestError",
    "InvalidRequestError",
    "AuthenticationError",
    "PermissionDeniedError",
    "NotFoundError",
    "UnprocessableEntityError",
    "ConflictError",
})


def _status_code(exc: BaseException) -> int | None:
    """Best-effort HTTP status for an exception (OpenAI puts it on the error;
    httpx puts it on ``.response``). Defensive getattr — never raises."""
    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _classify_one(exc: BaseException) -> bool | None:
    """Classify a SINGLE exception: True=transient, False=permanent, None=unknown.

    Status code wins when present (429 / 408 / 5xx → transient, other 4xx →
    permanent), then class name, else unknown (caller walks the cause chain).
    """
    status = _status_code(exc)
    if status is not None:
        if status in (408, 429) or status >= 500:
            return True
        if 400 <= status < 500:
            return False
    name = type(exc).__name__
    if name in _TRANSIENT_NAMES:
        return True
    if name in _PERMANENT_NAMES:
        return False
    return None


def is_transient(exc: BaseException, *, max_depth: int = 5) -> bool:
    """True if ``exc`` (or a shallow cause/context ancestor) is worth retrying.

    Walks ``__cause__``/``__context__`` a few levels because a relay wrapper can
    bury the real connection error under a generic error. The first level with a
    definite verdict wins; if the whole chain is unknown, default to PERMANENT so
    we never spin on an error we don't understand.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    depth = 0
    while cur is not None and depth < max_depth and id(cur) not in seen:
        seen.add(id(cur))
        verdict = _classify_one(cur)
        if verdict is not None:
            return verdict
        cur = cur.__cause__ or cur.__context__
        depth += 1
    return False


def call_with_retry(
    fn: Callable[[], T],
    *,
    retries: int,
    backoff_base: float = 1.0,
    backoff_cap: float = 60.0,
    logger: logging.Logger | None = None,
    label: str = "",
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``fn()``, retrying TRANSIENT failures with bounded exponential backoff.

    Returns ``fn()``'s result on success. Re-raises the ORIGINAL exception (chain
    intact, so ``_exc_chain_summary`` / an outer ``is_transient`` still work) when
    the error is permanent OR the retry budget is exhausted.

    ``retries`` is the number of RETRIES after the first attempt (so total attempts
    = ``retries + 1``). Wait before retry ``k`` (0-indexed) is
    ``min(backoff_cap, backoff_base * 2**k)``. ``sleep`` is injectable so tests
    run without real delays.
    """
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if attempt >= retries or not is_transient(e):
                raise
            wait = min(backoff_cap, backoff_base * (2 ** attempt))
            if logger is not None:
                logger.warning(
                    "%stransient error (%s: %s); retry %d/%d after %.0fs",
                    f"{label}: " if label else "",
                    type(e).__name__, e, attempt + 1, retries, wait,
                )
            sleep(wait)
            attempt += 1
