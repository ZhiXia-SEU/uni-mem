"""Round-trip tests: OpenAI tool_calls â?Qwen text â?parse_qwen_tool_calls."""
from __future__ import annotations

import json


from uni_mem.sft.format_convert import (
    NormalizedToolCall,
    assistant_message_for_sft,
    normalize_openai_tool_calls,
    openai_tool_calls_to_qwen_text,
)
from uni_mem.utils.mock_llm import parse_qwen_tool_calls


# ---------------------------------------------------------- rendering


def test_render_single_tool_call_uses_canonical_format():
    tc = NormalizedToolCall(name="create_memory", arguments={"content": "alice likes coffee"})
    out = openai_tool_calls_to_qwen_text([tc])
    # Single line, exact prefix/suffix. Single-line is what tool_parser.py:217 documents.
    assert out.startswith("<tool_call>")
    assert out.endswith("</tool_call>")
    assert "\n" not in out
    inner = out[len("<tool_call>") : -len("</tool_call>")]
    payload = json.loads(inner)
    assert payload == {"name": "create_memory", "arguments": {"content": "alice likes coffee"}}


def test_render_multiple_calls_concatenates_with_newline():
    calls = [
        NormalizedToolCall(name="create_memory", arguments={"content": "fact 1"}),
        NormalizedToolCall(name="create_memory", arguments={"content": "fact 2"}),
    ]
    out = openai_tool_calls_to_qwen_text(calls)
    assert out.count("<tool_call>") == 2
    assert out.count("</tool_call>") == 2
    # Parser must round-trip both calls back out.
    parsed = parse_qwen_tool_calls(out)
    assert len(parsed) == 2
    assert parsed[0]["function"]["name"] == "create_memory"
    assert parsed[0]["function"]["arguments"] == {"content": "fact 1"}
    assert parsed[1]["function"]["arguments"] == {"content": "fact 2"}


def test_render_unicode_arguments_not_escaped():
    tc = NormalizedToolCall(name="create_memory", arguments={"content": "ç¨æ·åæ¬¢åå¡"})
    out = openai_tool_calls_to_qwen_text([tc])
    # ensure_ascii=False keeps human-readable unicode in the parquet.
    assert "ç¨æ·åæ¬¢åå¡" in out
    parsed = parse_qwen_tool_calls(out)
    assert parsed[0]["function"]["arguments"]["content"] == "ç¨æ·åæ¬¢åå¡"


def test_render_nested_arguments_round_trip():
    tc = NormalizedToolCall(
        name="memory_search",
        arguments={"query": "hobby", "filters": {"speaker": "alice", "min_score": 0.5}},
    )
    out = openai_tool_calls_to_qwen_text([tc])
    parsed = parse_qwen_tool_calls(out)
    assert parsed[0]["function"]["arguments"] == {
        "query": "hobby",
        "filters": {"speaker": "alice", "min_score": 0.5},
    }


def test_render_empty_arguments_renders_empty_dict():
    tc = NormalizedToolCall(name="complete_ingestion", arguments={})
    out = openai_tool_calls_to_qwen_text([tc])
    parsed = parse_qwen_tool_calls(out)
    assert parsed[0]["function"]["name"] == "complete_ingestion"
    assert parsed[0]["function"]["arguments"] == {}


def test_render_no_calls_returns_empty_string():
    assert openai_tool_calls_to_qwen_text([]) == ""


# ---------------------------------------------------------- assistant message


def test_assistant_message_tool_calls_only():
    tcs = [NormalizedToolCall(name="create_memory", arguments={"content": "x"})]
    msg = assistant_message_for_sft(text=None, tool_calls=tcs)
    assert msg["role"] == "assistant"
    assert msg["content"].startswith("<tool_call>")
    assert isinstance(msg["content"], str)


def test_assistant_message_text_only():
    msg = assistant_message_for_sft(text="I think the answer is 42.", tool_calls=[])
    assert msg["content"] == "I think the answer is 42."


def test_assistant_message_text_and_tool_calls_combined():
    tcs = [NormalizedToolCall(name="memory_search", arguments={"query": "hobby"})]
    msg = assistant_message_for_sft(text="Let me search.", tool_calls=tcs)
    # Reasoning text before the tool call, separated by newline.
    assert msg["content"].startswith("Let me search.\n")
    assert msg["content"].endswith("</tool_call>")
    parsed = parse_qwen_tool_calls(msg["content"])
    assert parsed[0]["function"]["name"] == "memory_search"


def test_assistant_message_never_returns_none_content():
    """process_trajectories drops messages where str(content).strip() is falsy
    (rllm-0.2.1.post1/rllm/trainer/agent_sft_trainer.py:99). Defensive: even
    with no text and no tool calls we return an empty string, not None.
    """
    msg = assistant_message_for_sft(text=None, tool_calls=[])
    assert msg["content"] == ""
    assert isinstance(msg["content"], str)


# ---------------------------------------------------------- normalize OpenAI shape


def test_normalize_openai_dict_shape():
    raw = [
        {
            "id": "call_abc",
            "type": "function",
            "function": {
                "name": "create_memory",
                "arguments": '{"content": "alice likes coffee"}',  # OpenAI sends string
            },
        }
    ]
    out = normalize_openai_tool_calls(raw)
    assert len(out) == 1
    assert out[0].name == "create_memory"
    assert out[0].arguments == {"content": "alice likes coffee"}
    assert out[0].id == "call_abc"


def test_normalize_openai_object_shape_via_dataclass_stub():
    """OpenAI SDK returns objects with attribute access. Simulate with a stub."""

    class _Fn:
        def __init__(self, name, arguments):
            self.name = name
            self.arguments = arguments

    class _TC:
        def __init__(self, id, function):
            self.id = id
            self.function = function

    raw = [_TC("call_1", _Fn("complete_ingestion", "{}"))]
    out = normalize_openai_tool_calls(raw)
    assert out[0].name == "complete_ingestion"
    assert out[0].arguments == {}


def test_normalize_handles_malformed_arguments():
    raw = [{"id": "x", "function": {"name": "create_memory", "arguments": "not json"}}]
    out = normalize_openai_tool_calls(raw)
    # Don't crash; surface the raw string for debugging.
    assert out[0].arguments == {"_raw_arguments_string": "not json"}


def test_normalize_skips_calls_without_name():
    raw = [{"id": "x", "function": {"arguments": "{}"}}]
    out = normalize_openai_tool_calls(raw)
    assert out == []


def test_normalize_empty_input():
    assert normalize_openai_tool_calls([]) == []
    assert normalize_openai_tool_calls(None) == []  # type: ignore[arg-type]


# ---------------------------------------------------------- end-to-end pipeline


def test_pipeline_openai_dict_to_action_dicts():
    """The full conversion: OpenAI raw â?normalized â?Qwen text â?action dicts
    that MemoryEnv.step accepts."""
    raw = [
        {
            "id": "c1",
            "function": {"name": "create_memory", "arguments": '{"content": "fact"}'},
        },
        {
            "id": "c2",
            "function": {"name": "complete_ingestion", "arguments": "{}"},
        },
    ]
    normalized = normalize_openai_tool_calls(raw)
    msg = assistant_message_for_sft(text=None, tool_calls=normalized)
    actions = parse_qwen_tool_calls(msg["content"])
    assert [a["function"]["name"] for a in actions] == ["create_memory", "complete_ingestion"]
    assert actions[0]["function"]["arguments"] == {"content": "fact"}
    assert actions[1]["function"]["arguments"] == {}
