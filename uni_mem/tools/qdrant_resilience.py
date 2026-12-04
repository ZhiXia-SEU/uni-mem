"""Qdrant read resilience for the shared Mem0 worker service.

Mem0 2.0.6 fans one entity-aware search out to as many as four concurrent
Qdrant REST requests.  Under rollout load a remote Qdrant service can close a
keep-alive connection before sending response headers; qdrant-client wraps the
resulting httpx transport error but does not retry it.  Entity boost then
silently loses that entity for the current ranking pass.

Only idempotent query methods are wrapped here.  Writes deliberately keep their
original fail-fast behavior so an ambiguous transport failure cannot duplicate
or reorder mutations.
"""

from __future__ import annotations

import functools
import logging
import os
import time
from collections.abc import Callable
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

_T = TypeVar("_T")
_DEFAULT_MAX_CONNECTIONS = 4
_DEFAULT_READ_RETRIES = 2
_RETRY_BACKOFF_INITIAL = 0.05
_RETRY_BACKOFF_MAX = 0.5
_RETRIABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _env_int(name: str, default: int, *, minimum: int) -> int:
    raw = os.environ.get(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _is_retriable_qdrant_read_error(exc: Exception) -> bool:
    """Recognize wrapped httpx transport errors and transient HTTP statuses."""
    try:
        import httpx

        transport_errors: tuple[type[BaseException], ...] = (httpx.TransportError,)
        try:
            import httpcore

            # qdrant-client normally receives httpx's translated exception, but
            # accepting the underlying httpcore classes makes this robust to
            # alternate transports and preserves the same read-only retry rule.
            transport_errors += (httpcore.NetworkError, httpcore.ProtocolError)
        except ImportError:
            pass
    except ImportError:  # qdrant-client normally guarantees httpx is present
        transport_errors = ()

    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if transport_errors and isinstance(current, transport_errors):
            return True
        if getattr(current, "status_code", None) in _RETRIABLE_STATUS_CODES:
            return True
        current = (
            getattr(current, "source", None) or current.__cause__ or current.__context__
        )
    return False


def _retry_qdrant_read(
    fn: Callable[[], _T],
    *,
    operation: str,
    retries: int | None = None,
) -> _T:
    """Retry one idempotent Qdrant read and re-raise the original terminal error."""
    if retries is None:
        retries = _env_int(
            "RL4MEM_QDRANT_READ_RETRIES", _DEFAULT_READ_RETRIES, minimum=0
        )
    elif retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries}")

    for retry_index in range(retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            if retry_index >= retries or not _is_retriable_qdrant_read_error(exc):
                raise
            delay = min(
                _RETRY_BACKOFF_INITIAL * (2**retry_index),
                _RETRY_BACKOFF_MAX,
            )
            logger.debug(
                "Qdrant %s transport failure; retrying %d/%d in %.2fs: %s",
                operation,
                retry_index + 1,
                retries,
                delay,
                exc,
            )
            time.sleep(delay)

    raise AssertionError("unreachable")


def _wrap_read_method(client: Any, method_name: str) -> None:
    original = getattr(client, method_name, None)
    if not callable(original) or getattr(original, "_rl4mem_retry_wrapped", False):
        return

    @functools.wraps(original)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        return _retry_qdrant_read(
            lambda: original(*args, **kwargs), operation=method_name
        )

    _wrapped._rl4mem_retry_wrapped = True  # type: ignore[attr-defined]
    setattr(client, method_name, _wrapped)


def build_resilient_qdrant_client(host: str, port: int) -> Any:
    """Build one bounded client and install retries on idempotent query APIs."""
    import httpx
    from qdrant_client import QdrantClient

    max_connections = _env_int(
        "RL4MEM_QDRANT_MAX_CONNECTIONS",
        _DEFAULT_MAX_CONNECTIONS,
        minimum=1,
    )
    _env_int("RL4MEM_QDRANT_READ_RETRIES", _DEFAULT_READ_RETRIES, minimum=0)
    # qdrant-client intentionally disables keep-alive for loopback endpoints;
    # preserve that behavior while still bounding the number of open sockets.
    keepalive_connections = (
        0 if str(host) in {"localhost", "127.0.0.1", "::1"} else max_connections
    )
    limits = httpx.Limits(
        max_connections=max_connections,
        max_keepalive_connections=keepalive_connections,
    )
    client = QdrantClient(host=str(host), port=int(port), limits=limits)
    _wrap_read_method(client, "query_points")
    _wrap_read_method(client, "query_batch_points")
    # `_retry_qdrant_read` reads the env again so a test or supervisor can still
    # override it between calls without rebuilding the client.
    return client
