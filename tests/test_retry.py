"""Tests for ``rl4memory/utils/retry.py``.

Covers:
- retry_call: success first try / retry-then-success / retry exhausted.
- retry_call_async: same shape with awaitables.
- Backoff sequence matches ``min(initial * 2**attempt, cap)``.
- Non-retriable exceptions propagate immediately.
"""
from __future__ import annotations

import asyncio

import pytest

from uni_mem.utils.retry import retry_call, retry_call_async


def test_retry_call_succeeds_first_try(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("uni_mem.utils.retry.time.sleep", lambda s: sleeps.append(s))

    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        return "ok"

    out = retry_call(fn, max_retries=5)
    assert out == "ok"
    assert calls["n"] == 1
    assert sleeps == []


def test_retry_call_retries_then_succeeds(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("uni_mem.utils.retry.time.sleep", lambda s: sleeps.append(s))

    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError(f"boom {calls['n']}")
        return "ok"

    out = retry_call(fn, max_retries=5, backoff_initial=1.0, backoff_max=30.0)
    assert out == "ok"
    assert calls["n"] == 3
    # attempts 0 and 1 slept; attempt 2 succeeded so no trailing sleep.
    assert sleeps == [1.0, 2.0]


def test_retry_call_backoff_is_capped(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("uni_mem.utils.retry.time.sleep", lambda s: sleeps.append(s))

    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] < 6:
            raise ConnectionError("x")
        return "ok"

    out = retry_call(
        fn, max_retries=10, backoff_initial=1.0, backoff_max=8.0,
    )
    assert out == "ok"
    # 1, 2, 4, 8 (cap hit), 8 (cap held)
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 8.0]


def test_retry_call_raises_after_exhaustion(monkeypatch):
    monkeypatch.setattr("uni_mem.utils.retry.time.sleep", lambda s: None)

    calls = {"n": 0}
    boom = ConnectionError("perma")

    def fn():
        calls["n"] += 1
        raise boom

    with pytest.raises(ConnectionError) as exc_info:
        retry_call(fn, max_retries=3)
    assert exc_info.value is boom  # original exception, not wrapped
    assert calls["n"] == 3


def test_retry_call_non_retriable_propagates_immediately(monkeypatch):
    monkeypatch.setattr("uni_mem.utils.retry.time.sleep", lambda s: None)

    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise TypeError("nope")

    with pytest.raises(TypeError):
        retry_call(fn, max_retries=5, retriable_exc=ConnectionError)
    assert calls["n"] == 1


def test_retry_call_requires_positive_max_retries():
    with pytest.raises(ValueError, match="max_retries"):
        retry_call(lambda: None, max_retries=0)


def test_retry_call_async_retries_then_succeeds(monkeypatch):
    sleeps: list[float] = []

    async def _fake_sleep(s):
        sleeps.append(s)

    monkeypatch.setattr("uni_mem.utils.retry.asyncio.sleep", _fake_sleep)

    calls = {"n": 0}

    async def afn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("boom")
        return "ok"

    out = asyncio.run(retry_call_async(afn, max_retries=5, backoff_initial=1.0, backoff_max=30.0))
    assert out == "ok"
    assert calls["n"] == 3
    assert sleeps == [1.0, 2.0]


def test_retry_call_async_raises_after_exhaustion(monkeypatch):
    async def _fake_sleep(s):
        pass

    monkeypatch.setattr("uni_mem.utils.retry.asyncio.sleep", _fake_sleep)

    boom = ConnectionError("perma")

    async def afn():
        raise boom

    with pytest.raises(ConnectionError) as exc_info:
        asyncio.run(retry_call_async(afn, max_retries=3))
    assert exc_info.value is boom
