"""Generic retry-with-exponential-backoff helpers.

Mirrors the inline loop in ``external_answerer.py`` so the three external-call
sites in ``run_mem0_baseline`` and ``llm_judge`` don't grow copy-paste retry
code. Last attempt failure re-raises the original exception (no wrapping) —
callers decide whether to halt or fall back.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")

_default_logger = logging.getLogger(__name__)


def _delay_for(attempt: int, initial: float, cap: float) -> float:
    return min(initial * (2 ** attempt), cap)


def retry_call(
    fn: Callable[[], T],
    *,
    max_retries: int,
    backoff_initial: float = 1.0,
    backoff_max: float = 60.0,
    retriable_exc: type[BaseException] | tuple[type[BaseException], ...] = Exception,
    logger: logging.Logger | None = None,
    what: str = "op",
) -> T:
    if int(max_retries) < 1:
        raise ValueError(f"max_retries must be >= 1 (got {max_retries})")
    log = logger or _default_logger
    last_exc: BaseException | None = None
    for attempt in range(int(max_retries)):
        try:
            return fn()
        except retriable_exc as e:  # noqa: PERF203
            last_exc = e
            if attempt == max_retries - 1:
                break
            delay = _delay_for(attempt, backoff_initial, backoff_max)
            log.warning(
                "%s failed (attempt %d/%d): %s — retrying in %.1fs",
                what, attempt + 1, max_retries, e, delay,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


async def retry_call_async(
    afn: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
    backoff_initial: float = 1.0,
    backoff_max: float = 60.0,
    retriable_exc: type[BaseException] | tuple[type[BaseException], ...] = Exception,
    logger: logging.Logger | None = None,
    what: str = "op",
) -> T:
    if int(max_retries) < 1:
        raise ValueError(f"max_retries must be >= 1 (got {max_retries})")
    log = logger or _default_logger
    last_exc: BaseException | None = None
    for attempt in range(int(max_retries)):
        try:
            return await afn()
        except retriable_exc as e:  # noqa: PERF203
            last_exc = e
            if attempt == max_retries - 1:
                break
            delay = _delay_for(attempt, backoff_initial, backoff_max)
            log.warning(
                "%s failed (attempt %d/%d): %s — retrying in %.1fs",
                what, attempt + 1, max_retries, e, delay,
            )
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc
