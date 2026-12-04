"""Qwen tool-call parsing the workflow owns — tolerant of a missing ``arguments``.

Two consumers of tool-call text exist in the new stack:

1. **The workflow itself** parses the model's ``content`` to decide the env
   action. This module is that parser. It returns the env-action shape
   ``[{"function": {"name": ..., "arguments": {...}}}]`` that
   ``AgenticMemoryEnv.step`` consumes (same shape as
   ``uni_mem.utils.mock_llm.parse_qwen_tool_calls``).

2. **rllm's own engine** (``VerlEngine.assemble_model_output`` →
   ``chat_parser.parse_completion`` → ``QwenToolParser.parse``) also parses the
   completion, unavoidably, before the workflow ever sees the output. That path
   still hard-indexes ``call_data["arguments"]`` and crashes on a legal no-arg
   call like ``{"name": "finish_event"}`` (``rllm/parser/tool_parser.py:241`` —
   NOT fixed upstream on main). So this module is necessary but NOT sufficient;
   the engine-side crash is fixed separately by ``trainer.parser_fix`` (R-3).

The tolerant ``<tool_call>`` loop itself lives in
``trainer.parser_fix.parse_qwen_tool_calls_safe`` — a single copy, shared with
the engine-side patch so the two parses can never drift (design review
2026-07-18; previously this module carried its own hand-synced copy of the loop
from ``rl4memory/rl/toolparser_patch.py:54-96``). This module only wraps it into
the env-action shape and adds the ``__raw_text__`` fallback.
"""
from __future__ import annotations

from typing import Any

from ..trainer.parser_fix import parse_qwen_tool_calls_safe

_RAW_TEXT_TOOL = "__raw_text__"


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract tool calls, tolerating a missing/null ``arguments`` key.

    Returns env-action dicts ``{"function": {"name", "arguments"}}``. Guards are
    ``parse_qwen_tool_calls_safe``'s: a missing or JSON-``null`` ``arguments``
    becomes ``{}`` (legal for all-optional-param tools like ``finish_event``); an
    entry without a usable ``name`` (or non-dict JSON) is skipped; a bad-JSON
    block is skipped after logging through the lazily-resolved tool_parser
    printer (so the eval driver's quiet shim governs it).

    When no ``<tool_call>`` block parses to a named call, returns the single
    ``__raw_text__`` fallback action — same convention as
    ``mock_llm.parse_qwen_tool_calls`` — so the env can decide what bare text means
    in the current phase (usually an invalid action that doesn't advance the event).
    """
    calls = [{"function": tc} for tc in parse_qwen_tool_calls_safe(text or "")]
    if not calls:
        return [{"function": {"name": _RAW_TEXT_TOOL, "arguments": {"text": text or ""}}}]
    return calls
