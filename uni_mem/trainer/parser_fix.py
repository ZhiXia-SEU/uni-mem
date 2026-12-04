"""Engine-side fix (R-3): make rllm's Qwen parser tolerate a missing ``arguments``.

Problem (unchanged from the old stack, NOT fixed upstream on rllm main):
``QwenToolParser.parse_qwen_tool_calls`` hard-indexes ``call_data["arguments"]``
(``rllm/parser/tool_parser.py:241``) inside a ``try`` that only catches
``json.JSONDecodeError``. A legal all-optional-param call such as
``<tool_call>{"name": "finish_event"}</tool_call>`` is valid JSON with no
``arguments`` key → uncaught ``KeyError`` deep inside ``VerlEngine`` (
``assemble_model_output`` → ``chat_parser.parse_completion`` → ``parse`` →
``parse_qwen_tool_calls``). rllm wraps that as episode ERROR → retries exhaust →
the batch aborts. This fires *inside the engine* before the workflow ever sees
the output, so parsing tool calls ourselves in the workflow is not enough — the
engine-side parser must be patched.

Placement (R-3): the KeyError triggers in the **VerlTaskRunner Ray actor**
process, which a patch armed in the entry/driver process cannot reach. This
module's ``apply()`` is therefore called at import time of
``uni_mem.workflow.memory_workflow`` — the workflow module is necessarily
imported inside the TaskRunner actor (it is the ``workflow_class``), and rllm is
loaded by then. Idempotent; a no-op returning False when rllm is absent
(local / eval). A 1-line upstream PR (``call_data.get("arguments", {})``) should
also be filed.

The pure ``parse_qwen_tool_calls_safe`` mirrors the old
``rl4memory/rl/toolparser_patch.py`` fix and is unit-testable without rllm.
"""
from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

_TOOL_CALL_BEGIN = "<tool_call>"
_TOOL_CALL_END = "</tool_call>"

_PATCHED = False


def _decode_error_print():
    """Resolve the printer for decode errors at CALL time, not import time.

    The eval driver's ``_quiet_rllm_tool_parser`` shim rebinds
    ``rllm.parser.tool_parser.print`` to a truncating/logging shim; the old
    ``_harden_rllm_tool_parser`` kept that coupling alive with a lazy
    ``getattr(tool_parser, "print", print)``. Same here — otherwise the quiet
    knob (and ``--debug-tool-parse``) is silently dead once this patch replaces
    the parser method. Falls back to builtins when rllm is absent (local tests).
    """
    try:
        from rllm.parser import tool_parser as _tp  # type: ignore

        return getattr(_tp, "print", print)
    except Exception:  # noqa: BLE001 — rllm absent: builtin print
        return print


def parse_qwen_tool_calls_safe(
    text: str,
    tool_call_begin: str = _TOOL_CALL_BEGIN,
    tool_call_end: str = _TOOL_CALL_END,
) -> list[dict[str, Any]]:
    """Faithful copy of rllm's ``parse_qwen_tool_calls`` with two guards.

    1. A missing (or JSON ``null``) ``arguments`` becomes ``{}`` instead of raising
       ``KeyError`` — legal for all-optional-param tools.
    2. An entry with no ``name`` (or non-dict JSON) is skipped, not crashed.

    Every returned dict carries both ``name`` and ``arguments`` so the
    ``ToolCall(name=tc["name"], arguments=tc["arguments"])`` list-comp in
    ``QwenToolParser.parse`` (``tool_parser.py:210``) stays safe.
    """
    tool_calls: list[dict[str, Any]] = []
    if tool_call_begin not in text:
        return tool_calls

    while tool_call_begin in text:
        start = text.find(tool_call_begin) + len(tool_call_begin)
        end = text.find(tool_call_end)
        if end == -1:
            break
        json_content = text[start:end].strip()
        try:
            call_data = json.loads(json_content)
        except json.JSONDecodeError:
            _decode_error_print()(f"Error parsing tool call: {json_content}")
            text = text[end + len(tool_call_end):]
            continue
        if isinstance(call_data, dict) and call_data.get("name"):
            tool_calls.append(
                {
                    "name": call_data["name"],
                    "arguments": call_data.get("arguments") or {},
                }
            )
        text = text[end + len(tool_call_end):]

    return tool_calls


def _patched_parse_qwen_tool_calls(self, text: str) -> list[dict[str, Any]]:
    """Bound-method shim delegating to the pure function with the instance delimiters."""
    return parse_qwen_tool_calls_safe(text, self.tool_call_begin, self.tool_call_end)


def apply() -> bool:
    """Patch ``QwenToolParser.parse_qwen_tool_calls`` to tolerate missing arguments.

    Returns True if applied (idempotent). No-op returning False when rllm is absent
    (local / eval), so callers can gate on the result.
    """
    global _PATCHED
    if _PATCHED:
        return True
    try:
        from rllm.parser.tool_parser import QwenToolParser  # type: ignore
    except Exception:  # noqa: BLE001 — rllm absent (local / eval): no-op
        return False

    QwenToolParser.parse_qwen_tool_calls = _patched_parse_qwen_tool_calls
    QwenToolParser._rl4mem_toolparser_safe = True  # sentinel for is_applied / smoke check
    _PATCHED = True
    logger.info(
        "uni_mem toolparser patch applied "
        "(QwenToolParser.parse_qwen_tool_calls tolerates missing 'arguments')"
    )
    return True


def is_applied() -> bool:
    try:
        from rllm.parser.tool_parser import QwenToolParser  # type: ignore
    except Exception:  # noqa: BLE001
        return False
    return bool(getattr(QwenToolParser, "_rl4mem_toolparser_safe", False))
