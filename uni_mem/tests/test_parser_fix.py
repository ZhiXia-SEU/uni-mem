"""Unit tests for the engine-side parser fix (``trainer/parser_fix.py``).

The pure ``parse_qwen_tool_calls_safe`` must tolerate the exact inputs that crash
rllm's ``QwenToolParser.parse_qwen_tool_calls`` (``tool_parser.py:241``): a legal
no-``arguments`` call, a null ``arguments``, and a nameless entry. Every returned
dict must carry both ``name`` and ``arguments`` so the downstream
``ToolCall(name=tc["name"], arguments=tc["arguments"])`` (``tool_parser.py:210``)
can't KeyError.
"""
from __future__ import annotations

from uni_mem.trainer.parser_fix import apply, is_applied, parse_qwen_tool_calls_safe


def test_missing_arguments_defaults_to_empty_dict():
    out = parse_qwen_tool_calls_safe('<tool_call>{"name": "finish_event"}</tool_call>')
    assert out == [{"name": "finish_event", "arguments": {}}]


def test_null_arguments_defaults_to_empty_dict():
    out = parse_qwen_tool_calls_safe('<tool_call>{"name": "finish_event", "arguments": null}</tool_call>')
    assert out == [{"name": "finish_event", "arguments": {}}]


def test_well_formed_call_unchanged():
    out = parse_qwen_tool_calls_safe('<tool_call>{"name": "create_memory", "arguments": {"content": "x"}}</tool_call>')
    assert out == [{"name": "create_memory", "arguments": {"content": "x"}}]


def test_nameless_entry_skipped_not_crashed():
    out = parse_qwen_tool_calls_safe('<tool_call>{"arguments": {"content": "x"}}</tool_call>')
    assert out == []


def test_multiple_calls_mixed_arg_presence():
    text = (
        '<tool_call>{"name": "memory_search", "arguments": {"query": "dog"}}</tool_call>\n'
        '<tool_call>{"name": "finish_event"}</tool_call>'
    )
    out = parse_qwen_tool_calls_safe(text)
    assert [c["name"] for c in out] == ["memory_search", "finish_event"]
    assert all("arguments" in c for c in out)


def test_every_returned_dict_has_both_keys():
    """The downstream list-comp indexes both keys unconditionally."""
    for text in (
        '<tool_call>{"name": "a"}</tool_call>',
        '<tool_call>{"name": "b", "arguments": {"k": 1}}</tool_call>',
        '<tool_call>{"name": "c", "arguments": null}</tool_call>',
    ):
        for c in parse_qwen_tool_calls_safe(text):
            assert "name" in c and "arguments" in c
            assert isinstance(c["arguments"], dict)


def test_no_tool_call_returns_empty():
    assert parse_qwen_tool_calls_safe("just prose, no tool call") == []


def test_apply_matches_rllm_presence():
    # No rllm → apply() no-ops False, is_applied() False (never raises). With rllm
    # present (A800) the patch really arms — the same assertion validates both.
    import importlib.util

    have_rllm = importlib.util.find_spec("rllm") is not None
    assert apply() is have_rllm
    assert is_applied() is have_rllm
