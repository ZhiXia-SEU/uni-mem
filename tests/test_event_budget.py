"""Tests for the shared per-event output-token budget derivation.

The same derivation feeds run_eval's ``--max-event-output-tokens`` resolver and
the RL entry's ``rllm.env.max_event_output_tokens`` knob, so the reserve /
floor / three-state semantics are pinned here once.
"""
from __future__ import annotations

from uni_mem.utils.event_budget import (
    EVENT_OUTPUT_BUDGET_FLOOR_TOKENS,
    EVENT_OUTPUT_BUDGET_RESERVE_TOKENS,
    derive_event_output_budget,
)


def test_negative_derives_from_prompt_length():
    # -1 = derive: max_prompt_length - reserve.
    assert derive_event_output_budget(-1, 128000) == 128000 - EVENT_OUTPUT_BUDGET_RESERVE_TOKENS
    assert derive_event_output_budget(-1, 32768) == 32768 - EVENT_OUTPUT_BUDGET_RESERVE_TOKENS


def test_zero_disables_verbatim():
    # 0 = off; passed through unchanged (env reads <=0 as OFF).
    assert derive_event_output_budget(0, 128000) == 0


def test_positive_used_verbatim():
    assert derive_event_output_budget(5000, 128000) == 5000


def test_derive_floored_for_tiny_prompt_budget():
    # A prompt budget below reserve+floor can't silently disable the guard by
    # deriving a non-positive value — it's floored.
    assert derive_event_output_budget(-1, 4000) == EVENT_OUTPUT_BUDGET_FLOOR_TOKENS
    assert derive_event_output_budget(-1, 0) == EVENT_OUTPUT_BUDGET_FLOOR_TOKENS


def test_any_negative_treated_as_derive():
    assert derive_event_output_budget(-99, 32768) == 32768 - EVENT_OUTPUT_BUDGET_RESERVE_TOKENS


def test_run_eval_resolver_delegates(monkeypatch):
    # run_eval's _resolve_max_event_output_tokens must produce the same value.
    from types import SimpleNamespace

    from uni_mem.eval.legacy_runner import _resolve_max_event_output_tokens

    args = SimpleNamespace(max_event_output_tokens=-1, max_prompt_length=128000)
    assert _resolve_max_event_output_tokens(args) == 128000 - EVENT_OUTPUT_BUDGET_RESERVE_TOKENS
    args = SimpleNamespace(max_event_output_tokens=0, max_prompt_length=128000)
    assert _resolve_max_event_output_tokens(args) == 0
    args = SimpleNamespace(max_event_output_tokens=3000, max_prompt_length=128000)
    assert _resolve_max_event_output_tokens(args) == 3000
