"""Regression tests for transient Qdrant read recovery in Mem0 workers."""

from __future__ import annotations

import pytest

httpx = pytest.importorskip("httpx")
httpcore = pytest.importorskip("httpcore")
qdrant_exceptions = pytest.importorskip("qdrant_client.http.exceptions")
ResponseHandlingException = qdrant_exceptions.ResponseHandlingException
UnexpectedResponse = qdrant_exceptions.UnexpectedResponse

from uni_mem.tools import qdrant_resilience as resilience


def _disconnect() -> ResponseHandlingException:
    return ResponseHandlingException(
        httpx.RemoteProtocolError("Server disconnected without sending a response.")
    )


def test_retry_qdrant_read_recovers_wrapped_remote_disconnect(monkeypatch):
    attempts = 0
    sleeps = []

    def flaky():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise _disconnect()
        return "ok"

    monkeypatch.setattr(resilience.time, "sleep", sleeps.append)

    assert (
        resilience._retry_qdrant_read(flaky, operation="query_points", retries=2)
        == "ok"
    )
    assert attempts == 3
    assert sleeps == [0.05, 0.1]


def test_retry_qdrant_read_accepts_underlying_httpcore_disconnect(monkeypatch):
    monkeypatch.setattr(resilience.time, "sleep", lambda _: None)
    attempts = 0

    def flaky():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ResponseHandlingException(
                httpcore.RemoteProtocolError(
                    "Server disconnected without sending a response."
                )
            )
        return "ok"

    assert (
        resilience._retry_qdrant_read(flaky, operation="query_points", retries=1)
        == "ok"
    )
    assert attempts == 2


def test_retry_qdrant_read_does_not_retry_non_transient_error(monkeypatch):
    attempts = 0
    sleeps = []

    def invalid_query():
        nonlocal attempts
        attempts += 1
        raise ValueError("bad filter")

    monkeypatch.setattr(resilience.time, "sleep", sleeps.append)

    with pytest.raises(ValueError, match="bad filter"):
        resilience._retry_qdrant_read(
            invalid_query, operation="query_points", retries=2
        )
    assert attempts == 1
    assert sleeps == []


def test_retry_qdrant_read_retries_transient_http_status(monkeypatch):
    attempts = 0

    def overloaded():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise UnexpectedResponse(
                503, "Service Unavailable", b"busy", httpx.Headers()
            )
        return "ok"

    monkeypatch.setattr(resilience.time, "sleep", lambda _: None)

    assert (
        resilience._retry_qdrant_read(overloaded, operation="query_points", retries=1)
        == "ok"
    )
    assert attempts == 2


def test_build_client_bounds_pool_and_wraps_only_query_methods(monkeypatch):
    import qdrant_client

    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def query_points(self):
            raise _disconnect()

        def query_batch_points(self):
            return "batch"

        def upsert(self):
            return "write"

    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeClient)
    monkeypatch.setenv("RL4MEM_QDRANT_MAX_CONNECTIONS", "3")
    monkeypatch.setenv("RL4MEM_QDRANT_READ_RETRIES", "1")
    monkeypatch.setattr(resilience.time, "sleep", lambda _: None)

    client = resilience.build_resilient_qdrant_client("qdrant.internal", 6333)

    assert captured["host"] == "qdrant.internal"
    assert captured["port"] == 6333
    assert captured["limits"].max_connections == 3
    assert getattr(client.query_points, "_rl4mem_retry_wrapped", False) is True
    assert getattr(client.query_batch_points, "_rl4mem_retry_wrapped", False) is True
    assert getattr(client.upsert, "_rl4mem_retry_wrapped", False) is False

    with pytest.raises(ResponseHandlingException):
        client.query_points()
