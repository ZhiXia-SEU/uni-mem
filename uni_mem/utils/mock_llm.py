"""MockLLM: scripted-response stand-in driven by tests.

Pairs with `parse_qwen_tool_calls` (mirrors rllm.parser.tool_parser.QwenToolParser)
so smoke tests can build a "model output" script in plain Qwen format and feed
it through MemoryEnv as if a real Qwen-tuned model were producing the responses.
"""
from __future__ import annotations

import json
import re
from typing import Iterable

_TOOLCALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


class MockLLM:
    """Returns a pre-canned response per call. Out-of-script calls raise IndexError."""

    def __init__(self, script: Iterable[str]):
        self._script = list(script)
        self._idx = 0

    def reset(self):
        self._idx = 0

    def __len__(self) -> int:
        return len(self._script)

    @property
    def remaining(self) -> int:
        return max(0, len(self._script) - self._idx)

    def generate(self, *_args, **_kwargs) -> str:
        if self._idx >= len(self._script):
            raise IndexError(f"MockLLM script exhausted after {self._idx} calls")
        out = self._script[self._idx]
        self._idx += 1
        return out


def parse_qwen_tool_calls(text: str) -> list[dict]:
    """Extract tool calls from Qwen <tool_call>{json}</tool_call> blocks.

    Output shape matches what rllm.ToolAgent.update_from_model emits and what
    MemoryEnv.step expects: [{"function": {"name": ..., "arguments": {...}}}].
    If no tool call is present, the raw text is returned as a phase-local
    fallback action. MemoryEnv decides what that means in the current phase.
    """
    calls: list[dict] = []
    for m in _TOOLCALL_RE.finditer(text or ""):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or "name" not in obj:
            continue
        calls.append(
            {
                "function": {
                    "name": obj["name"],
                    "arguments": obj.get("arguments", {}),
                }
            }
        )
    if not calls:
        return [{"function": {"name": "__raw_text__", "arguments": {"text": text}}}]
    return calls


def make_tool_call_str(name: str, **arguments) -> str:
    """Helper to build a Qwen-formatted tool call string for use in scripts."""
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": arguments})}\n</tool_call>'
