"""TeacherClient: provider-agnostic chat-with-tools wrapper for SFT rollouts.

Four implementations:
  * ``OpenAITeacherClient``  — uses the OpenAI Python SDK (>=1.x).
  * ``AnthropicTeacherClient`` — uses the Anthropic Python SDK; converts the
    OpenAI-shape tools schema and ``tool_use`` blocks back to OpenAI-canonical.
  * ``ApiTeacherClient`` (``api_teacher_client.py``) — a hosted OpenAI-compatible
    endpoint serving a THINKING model. Subclasses the OpenAI client to add
    reasoning-trace handling, streaming reassembly and per-family profiles.
  * ``MockTeacherClient``    — scripted responses for local smoke tests; no SDK deps.

API contract::

    response = client.chat(messages, tools)
    # messages: list of {"role": "system|user|assistant|tool", "content": str}
    #          (OpenAI canonical; we don't pass structured tool_calls back to the
    #           teacher — prior turns appear as plain text containing the Qwen
    #           ``<tool_call>...`` blocks the teacher itself emitted)
    # tools:    list of OpenAI-shape function definitions (each Tool's `.json`)

    response.content       # str | None — free-form text
    response.tool_calls    # list[NormalizedToolCall] — structured calls
    response.finish_reason # 'stop' | 'tool_calls' | 'length' | 'other'

This sidesteps full provider-native tool round-tripping (which would require
two parallel message histories). Cost: the teacher sees its prior tool calls
as plain Qwen-format text in the assistant turn, which it can still reason
about. Benefit: rollout.py keeps a single message history that maps 1:1 to
the SFT parquet.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol, Sequence

from ..utils.retryable import call_with_retry
from .format_convert import NormalizedToolCall, normalize_openai_tool_calls

DEFAULT_OPENAI_MODEL = "gpt-4o-2024-11-20"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-5"


@dataclass
class TeacherResponse:
    content: str | None
    tool_calls: list[NormalizedToolCall] = field(default_factory=list)
    finish_reason: str = "stop"


class TeacherClient(Protocol):
    def chat(
        self, messages: Sequence[dict], tools: Sequence[dict]
    ) -> TeacherResponse: ...


# ------------------------------------------------------------------ OpenAI


class OpenAITeacherClient:
    def __init__(
        self,
        model: str = DEFAULT_OPENAI_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        max_retries: int = 3,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        extra_body: dict | None = None,
    ):
        from openai import OpenAI  # lazy import

        self._client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
            timeout=timeout,
            max_retries=0,  # we handle retries ourselves so we can log/backoff uniformly
        )
        self.model = model
        self.max_retries = int(max_retries)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        # Vendor-specific request-body fields (no named SDK kwarg). Deliberately
        # named ``_extra_body``, NOT ``extra_body``: the ``ApiTeacherClient``
        # subclass owns a PUBLIC ``self.extra_body`` built from its profile, and
        # a shared name would make the two silently clobber each other. Both are
        # merged in ``_build_kwargs`` (subclass wins on key collision).
        # None → the kwarg is omitted and the request is byte-identical to before.
        self._extra_body = dict(extra_body) if extra_body else None

    # ``chat`` is split into three overridable steps so a subclass can change the
    # REQUEST (extra sampling params, no tool_choice) or the RESPONSE handling
    # (drop a thinking model's reasoning) without re-implementing the retry
    # plumbing. ``ApiTeacherClient`` (api_teacher_client.py) overrides
    # ``_build_kwargs`` + ``_to_response``; this class's behavior is unchanged.

    def _build_kwargs(self, messages: Sequence[dict], tools: Sequence[dict]) -> dict:
        kwargs = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            kwargs["tools"] = list(tools)
            kwargs["tool_choice"] = "auto"
        # getattr, not attribute access: this field is OPTIONAL state, and tests
        # (and the api_teacher_client subclass's fixtures) build clients via
        # __new__ to bypass SDK construction, so it may legitimately be absent.
        extra_body = getattr(self, "_extra_body", None)
        if extra_body:
            kwargs["extra_body"] = dict(extra_body)
        return kwargs

    def _create(self, kwargs: dict):
        # Retry only transient failures (connection reset / 429 / 5xx); a permanent
        # 4xx (malformed request / context-length) short-circuits instead of burning
        # the backoff budget. The rollout wraps this in a second, longer-backoff
        # layer so an episode survives a multi-minute outage.
        return call_with_retry(
            lambda: self._client.chat.completions.create(**kwargs),
            retries=self.max_retries,
            backoff_base=1.0,
        )

    def _to_response(self, resp) -> TeacherResponse:
        choice = resp.choices[0]
        msg = choice.message
        return TeacherResponse(
            content=getattr(msg, "content", None),
            tool_calls=normalize_openai_tool_calls(getattr(msg, "tool_calls", None) or []),
            finish_reason=getattr(choice, "finish_reason", "stop") or "stop",
        )

    def chat(
        self, messages: Sequence[dict], tools: Sequence[dict]
    ) -> TeacherResponse:
        return self._to_response(self._create(self._build_kwargs(messages, tools)))


# ------------------------------------------------------------------ Anthropic


class AnthropicTeacherClient:
    def __init__(
        self,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        api_key: str | None = None,
        max_retries: int = 3,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: float = 60.0,
    ):
        from anthropic import Anthropic  # lazy import

        self._client = Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            timeout=timeout,
            max_retries=0,
        )
        self.model = model
        self.max_retries = int(max_retries)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)

    def chat(
        self, messages: Sequence[dict], tools: Sequence[dict]
    ) -> TeacherResponse:
        system_prompt, anthro_messages = self._convert_messages(messages)
        anthro_tools = [self._openai_tool_to_anthropic(t) for t in (tools or [])]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": anthro_messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if anthro_tools:
            kwargs["tools"] = anthro_tools

        # Same transient-only retry policy as the OpenAI client (see there).
        resp = call_with_retry(
            lambda: self._client.messages.create(**kwargs),  # 解包过程
            retries=self.max_retries,
            backoff_base=1.0,
        )

        text_parts: list[str] = []
        tool_calls: list[NormalizedToolCall] = []
        for block in getattr(resp, "content", []) or []:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(getattr(block, "text", "") or "")
            elif btype == "tool_use":
                tool_calls.append(
                    NormalizedToolCall(
                        name=getattr(block, "name", "") or "",
                        arguments=dict(getattr(block, "input", {}) or {}),
                        id=getattr(block, "id", None),
                    )
                )

        finish_reason = getattr(resp, "stop_reason", "stop") or "stop"
        # Map anthropic stop_reason to canonical names rollout.py uses.
        if finish_reason == "tool_use":
            finish_reason = "tool_calls"
        elif finish_reason == "max_tokens":
            finish_reason = "length"
        elif finish_reason == "end_turn":
            finish_reason = "stop"

        return TeacherResponse(
            content="\n".join(t for t in text_parts if t) or None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
        )

    # ------------------- helpers -------------------

    @staticmethod
    def _convert_messages(messages: Iterable[dict]) -> tuple[str, list[dict]]:
        """Lift system messages, drop 'tool' role into user-prefixed text."""
        system_chunks: list[str] = []
        out: list[dict] = []
        for m in messages:
            role = m.get("role")
            content = m.get("content", "")
            if role == "system":
                if isinstance(content, str) and content.strip():
                    system_chunks.append(content)
                continue
            if role == "tool":
                # Anthropic doesn't have a 'tool' role at the top level. Demote
                # to a user turn with explicit prefix so the teacher can still
                # see what came back.
                out.append(
                    {
                        "role": "user",
                        "content": f"Tool result: {content}",
                    }
                )
                continue
            if role in ("user", "assistant"):
                out.append({"role": role, "content": str(content) if content is not None else ""})
                continue
            # Unknown roles → treat as user.
            out.append({"role": "user", "content": str(content) if content is not None else ""})
        return ("\n\n".join(system_chunks), out)

    @staticmethod
    def _openai_tool_to_anthropic(tool_def: dict) -> dict:
        """Convert ``{"type":"function","function":{"name","description","parameters"}}``
        to ``{"name", "description", "input_schema"}``."""
        fn = tool_def.get("function") or {}
        return {
            "name": fn.get("name", tool_def.get("name", "")),
            "description": fn.get("description", tool_def.get("description", "")),
            "input_schema": fn.get("parameters", tool_def.get("parameters", {"type": "object", "properties": {}})),
        }


# ------------------------------------------------------------------ Mock


class MockTeacherClient:
    """Returns scripted ``TeacherResponse`` objects in order. For tests + CLI smoke."""

    def __init__(self, script: Iterable[TeacherResponse]):
        self._script = list(script)
        self._idx = 0
        self.calls_received: list[tuple[list[dict], list[dict]]] = []

    def reset(self):
        self._idx = 0
        self.calls_received.clear()

    def chat(
        self, messages: Sequence[dict], tools: Sequence[dict]
    ) -> TeacherResponse:
        self.calls_received.append((list(messages), list(tools)))
        if self._idx >= len(self._script):
            raise IndexError(
                f"MockTeacherClient script exhausted after {self._idx} calls"
            )
        out = self._script[self._idx]
        self._idx += 1
        return out


# ------------------------------------------------------------------ Factory


def build_teacher(
    kind: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    max_retries: int = 3,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    extra_body: dict | None = None,
    timeout: float | None = None,
    **api_kwargs,
) -> TeacherClient:
    kind = kind.lower()
    if kind == "openai":
        return OpenAITeacherClient(
            model=model or DEFAULT_OPENAI_MODEL,
            api_key=api_key,
            base_url=base_url,
            max_retries=max_retries,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
            # None → keep the class default (60s). Worth raising against a relay
            # that intermittently stalls on first byte: the resulting
            # APITimeoutError IS retried (it is transient), but each stall burns
            # the full timeout first, so a too-small value just wastes wall clock.
            **({"timeout": float(timeout)} if timeout is not None else {}),
        )
    if kind == "anthropic":
        if extra_body:
            raise ValueError(
                "extra_body is an OpenAI-protocol escape hatch; the Anthropic "
                "client has no equivalent field. Drop it or use kind='openai'."
            )
        return AnthropicTeacherClient(
            model=model or DEFAULT_ANTHROPIC_MODEL,
            api_key=api_key,
            max_retries=max_retries,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    if kind == "api":
        # Hosted OpenAI-compatible endpoint serving a THINKING model (Qwen3-*-Thinking,
        # GLM-4.x). Lives in its own module because the handling it needs — reasoning
        # -field drop, <think> strip, streaming reassembly, per-family sampling
        # profiles — is substantial and must not weigh down the plain OpenAI path.
        from .api_teacher_client import build_api_teacher

        # For the api kind, extra_body means "REPLACE the profile's extra_body"
        # (ApiTeacherClient's own semantics). None → keep the profile value, so
        # forwarding unconditionally is safe. api_kwargs may also carry it when a
        # caller passes it through the **kwargs route; let that win to avoid a
        # duplicate-keyword TypeError.
        api_kwargs.setdefault("extra_body", extra_body)
        return build_api_teacher(
            model=model,
            api_key=api_key,
            base_url=base_url,
            max_retries=max_retries,
            temperature=temperature,
            max_tokens=max_tokens,
            **api_kwargs,
        )
    if kind == "mock":
        # A bare MockTeacherClient with no script; caller must inject one.
        return MockTeacherClient(script=[])
    raise ValueError(
        f"Unknown teacher kind: {kind!r} (expected openai | anthropic | api | mock)"
    )
