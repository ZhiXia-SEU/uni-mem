"""Convert provider-specific tool calls (OpenAI / Anthropic) into the Qwen
``<tool_call>{"name": ..., "arguments": {...}}</tool_call>`` wire format that
QwenToolParser consumes (rllm-0.3.0-pre/rllm/parser/tool_parser.py:213-250).

The SFT pipeline writes parquet rows of ``{"messages": [{"role","content"}]}``;
``AgentSFTTrainer.process_trajectories`` collapses each message to role+content
only and discards any structured ``tool_calls`` field
(rllm-0.3.0-pre/rllm/trainer/agent_sft_trainer.py:99). So whatever the policy
needs to learn must already live INSIDE the ``content`` string at SFT time.

Pure functions, no I/O.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class NormalizedToolCall:
    """Provider-agnostic tool call.

    ``arguments`` is always a dict (not a JSON-encoded string). Provider
    adapters (OpenAITeacherClient / AnthropicTeacherClient) are responsible for
    parsing JSON-string arguments to dict before constructing this.
    """

    name: str
    arguments: dict[str, Any]
    id: str | None = None  # provider call id, kept for round-tripping if ever needed


def openai_tool_calls_to_qwen_text(tool_calls: Sequence[NormalizedToolCall]) -> str:
    """Render a list of normalized tool calls as Qwen wire-format text.

    Format per call: ``<tool_call>{"name":"...","arguments":{...}}</tool_call>``
    Multiple calls are joined by a newline (the parser tolerates whitespace
    between calls — verified by reading rllm/parser/tool_parser.py:230-248).
    """
    parts: list[str] = []
    for tc in tool_calls:
        payload = {"name": tc.name, "arguments": tc.arguments or {}}
        parts.append(
            f"<tool_call>{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}</tool_call>"
        )
    return "\n".join(parts)


def assistant_message_for_sft(
    text: str | None, tool_calls: Sequence[NormalizedToolCall]
) -> dict[str, str]:
    """Build the ``{"role": "assistant", "content": ...}`` dict for SFT parquet.

    Content rules:
      * tool calls only          → content is the joined ``<tool_call>...`` blocks
      * text + tool calls        → content is ``text + "\\n" + qwen_blocks``
      * text only                → content is text
      * neither (defensive)      → content is empty string

    ``content`` is always a non-None string so downstream
    ``AgentSFTTrainer.process_trajectories`` doesn't drop the message
    (it filters on ``str(content).strip()`` truthiness — agent_sft_trainer.py:99).
    """
    qwen = openai_tool_calls_to_qwen_text(tool_calls) if tool_calls else ""
    text_part = (text or "").strip()
    if text_part and qwen:
        content = f"{text_part}\n{qwen}"
    else:
        content = text_part or qwen or ""
    return {"role": "assistant", "content": content}


def normalize_openai_tool_calls(raw_tool_calls: Sequence[Any]) -> list[NormalizedToolCall]:
    """Convert OpenAI SDK ``ChatCompletionMessageToolCall`` objects (or dicts
    in the same shape) into ``NormalizedToolCall``.

    OpenAI's ``.function.arguments`` is a JSON-encoded string; we parse it.
    """
    out: list[NormalizedToolCall] = []
    for tc in raw_tool_calls or []:
        # Attribute access first (SDK objects), fall back to dict access.
        fn = getattr(tc, "function", None)
        if fn is None and isinstance(tc, dict):
            fn = tc.get("function") or {}
        name = getattr(fn, "name", None) if fn is not None else None
        if name is None and isinstance(fn, dict):
            name = fn.get("name")
        if not name:
            continue
        args_raw = getattr(fn, "arguments", None) if fn is not None else None
        if args_raw is None and isinstance(fn, dict):
            args_raw = fn.get("arguments")
        args = _coerce_arguments(args_raw)
        call_id = getattr(tc, "id", None) if not isinstance(tc, dict) else tc.get("id")
        out.append(NormalizedToolCall(name=name, arguments=args, id=call_id))
    return out


def _coerce_arguments(args_raw: Any) -> dict[str, Any]:
    if args_raw is None:
        return {}
    if isinstance(args_raw, dict):
        return args_raw
    if isinstance(args_raw, str):
        if not args_raw.strip():
            return {}
        try:
            parsed = json.loads(args_raw)
        except json.JSONDecodeError:
            # Malformed teacher output — preserve raw string so caller can debug.
            return {"_raw_arguments_string": args_raw}
        return parsed if isinstance(parsed, dict) else {"_value": parsed}
    return {"_value": args_raw}
