"""Unit tests for ``uni_mem.utils.retryable`` — the transient/permanent error
classifier + bounded-backoff retry helper that keeps the teacher/eval rollouts
alive across a transient relay drop (see teacher_rollout.py / sft/rollout.py).

Pure Python; classification is by class name + status_code so no SDK is needed.
"""
from __future__ import annotations

import pytest

from uni_mem.utils.retryable import call_with_retry, is_transient


# --- fakes named to match the classifier's name-based rules ------------------


class APIConnectionError(Exception):
    """Same NAME as the OpenAI SDK error; classifier matches by name."""


class APITimeoutError(Exception):
    pass


class BadRequestError(Exception):
    def __init__(self, msg: str = "bad", status_code: int = 400):
        super().__init__(msg)
        self.status_code = status_code


class _StatusError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"status {status_code}")
        self.status_code = status_code


# --- is_transient ------------------------------------------------------------


def test_connection_error_is_transient():
    assert is_transient(APIConnectionError("Connection error.")) is True


def test_timeout_is_transient():
    assert is_transient(APITimeoutError("timed out")) is True


@pytest.mark.parametrize("code", [429, 408, 500, 502, 503, 504])
def test_5xx_429_408_are_transient(code):
    assert is_transient(_StatusError(code)) is True


@pytest.mark.parametrize("code", [400, 401, 403, 404, 422])
def test_4xx_are_permanent(code):
    assert is_transient(_StatusError(code)) is False


def test_bad_request_is_permanent():
    assert is_transient(BadRequestError()) is False


def test_unknown_error_defaults_permanent():
    # We only retry what we are confident is transient; an unknown error must not
    # trigger a retry spin.
    assert is_transient(RuntimeError("simulated API failure")) is False


def test_status_code_wins_over_name():
    # A 400 stays permanent even if the class name looks connection-y.
    class APIConnectionError(Exception):  # shadow, but with a 400 status
        status_code = 400

    assert is_transient(APIConnectionError()) is False


def test_transient_buried_in_cause_chain_is_found():
    try:
        try:
            raise APIConnectionError("Connection error.")
        except APIConnectionError as inner:
            raise RuntimeError("relay wrapper") from inner
    except RuntimeError as e:
        assert is_transient(e) is True


# --- call_with_retry ---------------------------------------------------------


def _no_sleep(_seconds):  # inject to avoid real backoff delays
    pass


def test_returns_on_first_success():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        return "ok"

    assert call_with_retry(fn, retries=3, sleep=_no_sleep) == "ok"
    assert calls["n"] == 1


def test_retries_transient_then_succeeds():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise APIConnectionError("Connection error.")
        return "recovered"

    assert call_with_retry(fn, retries=5, sleep=_no_sleep) == "recovered"
    assert calls["n"] == 3  # 2 failures + 1 success


def test_permanent_error_not_retried():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise BadRequestError()

    with pytest.raises(BadRequestError):
        call_with_retry(fn, retries=5, sleep=_no_sleep)
    assert calls["n"] == 1  # fast fail, no retry


def test_transient_budget_exhausted_reraises():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise APIConnectionError("Connection error.")

    with pytest.raises(APIConnectionError):
        call_with_retry(fn, retries=2, sleep=_no_sleep)
    assert calls["n"] == 3  # 1 initial + 2 retries


def test_backoff_waits_are_bounded_and_capped():
    waits: list[float] = []

    def fn():
        raise APIConnectionError("Connection error.")

    with pytest.raises(APIConnectionError):
        call_with_retry(
            fn, retries=4, backoff_base=5.0, backoff_cap=20.0, sleep=waits.append
        )
    # min(20, 5 * 2**k) for k = 0..3
    assert waits == [5.0, 10.0, 20.0, 20.0]
