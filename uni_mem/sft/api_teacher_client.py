"""Teacher client for a HOSTED OpenAI-compatible endpoint serving a THINKING model.

Targets relay-served Qwen3-*-Thinking-2507 and GLM-4.x thinking. The plain
``OpenAITeacherClient`` speaks the right protocol but breaks on three things a
thinking model does that a hosted non-thinking model does not:

1. **It emits a reasoning trace**, which must reach neither the SFT parquet nor
   the request history (details below).
2. **It may refuse non-streaming requests.** DashScope-family thinking-only
   deployments reject a non-streaming call with a 400 saying ``enable_thinking``
   must be false for non-streaming — and a thinking-2507 checkpoint cannot turn
   thinking off, so streaming is effectively mandatory. Streaming also avoids
   gateway timeouts on generations that run for minutes. In a stream there is no
   ``choices[0].message`` at all: tool calls arrive as ``delta.tool_calls``
   fragments that must be reassembled by index.
3. **It needs different sampling.** The 1024-token default truncates virtually
   every thinking turn, and ``top_k`` / ``min_p`` / ``enable_thinking`` are
   vendor extensions that must travel in ``extra_body``, not at the top level.

Why the reasoning trace must be stripped here
=============================================
``teacher_rollout.record_assistant_message`` puts whatever survives in
``resp.content`` into the recorded assistant turn, and that turn IS the SFT
training target. The student is a non-thinking instruct model, so a leaked
``<think>`` block would teach it to produce reasoning it was never meant to.
(``sft/analyze_token_lengths.py`` carries a standing ``<think>`` self-check for
this failure.) Separately, Qwen's guidance is to keep previous-turn thinking out
of multi-turn history.

Stripping at the CLIENT boundary covers both at once: ``teacher_rollout`` derives
its two histories (``record_messages`` → parquet, ``api_messages`` → next request)
from this single ``TeacherResponse``, so nothing downstream needs to change.

Two sources of thinking, both handled:

* **Separated** — the endpoint's reasoning parser returns it in its own
  ``reasoning_content`` field and ``content`` is already clean. We never read
  that field (only count it, so the run log can prove the parser was on).
* **Inline** — no parser, or a relay that drops it. ``strip_thinking`` removes
  the block. Note Qwen3-2507's chat template PRE-FILLS the opening ``<think>``,
  so raw output carries only the CLOSING ``</think>``; a paired-tag regex alone
  silently passes the whole trace through.

Stripping before parsing ``<tool_call>`` prose is also a correctness win: thinking
models routinely draft candidate calls inside the trace, and those drafts would
otherwise be picked up and executed as real actions.

Adding a model family
---------------------
Everything family-specific is DATA in ``API_TEACHER_PROFILES``. Supporting a new
hosted thinking model should be a new entry, not new code.
"""
from __future__ import annotations

import json
import re
import threading
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

from ..utils.mock_llm import parse_qwen_tool_calls
from .format_convert import NormalizedToolCall, normalize_openai_tool_calls
from .teacher_client import OpenAITeacherClient, TeacherResponse

__all__ = [
    "StripResult",
    "strip_thinking",
    "TeacherProfile",
    "API_TEACHER_PROFILES",
    "DEFAULT_PROFILE",
    "resolve_profile",
    "profile_with_overrides",
    "TeacherStats",
    "ApiTeacherClient",
    "build_api_teacher",
]

# Response fields a relay may use for a separated reasoning trace. vLLM/DashScope
# use `reasoning_content`; some gateways use `reasoning`.
REASONING_FIELDS = ("reasoning_content", "reasoning")

# A 400 whose message matches this is the "thinking model rejects non-streaming"
# error. It is the ONE permanent error worth reacting to rather than surfacing:
# the fix (switch to streaming) is mechanical and needs no human.
_NEEDS_STREAM_RE = re.compile(r"enable_thinking|non-?stream|stream.*(?:true|required)", re.I)


# ---------------------------------------------------------------- think stripping

_THINK_PAIR_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think\s*>", re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think\b[^>]*>", re.IGNORECASE)


@dataclass(frozen=True)
class StripResult:
    """Outcome of one strip pass.

    ``unterminated`` means an opening tag had no closing tag — generation was cut
    mid-trace, so everything after the tag was discarded and the turn almost
    certainly carries no usable action.
    """

    text: str
    stripped: bool = False
    unterminated: bool = False


def strip_thinking(text: str | None, mode: str = "think_tag") -> StripResult:
    """Remove a thinking trace from raw assistant text. Pure; no I/O.

    ``mode="none"`` is a passthrough (non-thinking model, or a relay whose parser
    already separated the trace out).

    ``mode="think_tag"`` handles the three shapes seen in practice, in order:

    1. ``<think>…</think>`` paired blocks — removed wherever they appear.
    2. A LEFTOVER closing ``</think>`` with no opener. This is the normal
       Qwen3-2507 shape: the chat template emits the opening tag itself, so the
       model's own output starts mid-trace. Everything up to and including the
       FIRST such tag is the trace and is dropped.
    3. A LEFTOVER opening ``<think>`` with no closer — generation ran out of
       budget mid-trace. Everything from the tag onward is dropped and
       ``unterminated`` is set so the caller can escalate the token budget.

    A trace truncated before ANY tag was emitted is indistinguishable from plain
    prose here; that case is caught by ``finish_reason == "length"`` in
    ``ApiTeacherClient``, not by this function.
    """
    if not text or mode == "none":
        return StripResult(text or "")
    if mode != "think_tag":
        raise ValueError(f"Unknown strip mode: {mode!r} (expected none | think_tag)")

    original = text
    unterminated = False

    out = _THINK_PAIR_RE.sub("", text)

    close = _THINK_CLOSE_RE.search(out)
    if close is not None:
        out = out[close.end():]

    open_tag = _THINK_OPEN_RE.search(out)
    if open_tag is not None:
        out = out[: open_tag.start()]
        unterminated = True

    out = out.strip()
    return StripResult(out, stripped=(out != original.strip()), unterminated=unterminated)


def _has_tool_call(content: str | None, tool_calls: Sequence[Any]) -> bool:
    """True if this response carries an actionable tool call in EITHER transport.

    Mirrors what ``teacher_rollout.normalized_tool_calls`` will find: the
    structured field, or a ``<tool_call>`` block in the text.
    ``parse_qwen_tool_calls`` returns a ``__raw_text__`` sentinel when there is no
    real call, so that is filtered out.
    """
    if tool_calls:
        return True
    for p in parse_qwen_tool_calls(content or ""):
        if (p.get("function") or {}).get("name") not in (None, "", "__raw_text__"):
            return True
    return False


# ---------------------------------------------------------------- profiles


@dataclass(frozen=True)
class TeacherProfile:
    """Per-model-family defaults. Pure data — adding a family adds an entry here.

    ``endpoint_hint`` is not used by the code; the CLI prints it so the deployment
    facts a profile assumes stay next to the profile itself.
    """

    name: str
    strip_mode: str = "think_tag"
    temperature: float = 0.6
    top_p: float | None = 0.95
    max_tokens: int = 8192
    extra_body: dict = field(default_factory=dict)
    tool_transport: str = "native"  # native | prose
    stream: bool = True
    endpoint_hint: str = ""


API_TEACHER_PROFILES: dict[str, TeacherProfile] = {
    # Qwen3-*-Thinking-2507 (e.g. qwen3-235b-a22b-thinking-2507). Sampling values
    # are the model card's recommendation for the thinking variants; the card also
    # warns AGAINST greedy decoding (temperature 0), which degrades into endless
    # repetition. Streaming on: thinking-only deployments reject non-streaming.
    "qwen3-thinking": TeacherProfile(
        name="qwen3-thinking",
        strip_mode="think_tag",
        temperature=0.6,
        top_p=0.95,
        max_tokens=8192,
        extra_body={"top_k": 20, "min_p": 0.0},
        tool_transport="native",
        stream=True,
        endpoint_hint="thinking-only model: streaming required, temperature 0 discouraged",
    ),
    # GLM-4.5 / 4.6 thinking. Same <think> delimiters as Qwen; thinking is gated
    # through the chat template rather than baked into the checkpoint.
    "glm-thinking": TeacherProfile(
        name="glm-thinking",
        strip_mode="think_tag",
        temperature=0.6,
        top_p=0.95,
        max_tokens=8192,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        tool_transport="native",
        stream=True,
        endpoint_hint="thinking gated by chat_template_kwargs.enable_thinking",
    ),
    # Escape hatch: no family assumptions, no thinking handling.
    "plain": TeacherProfile(
        name="plain",
        strip_mode="none",
        temperature=0.2,
        top_p=None,
        max_tokens=2048,
        extra_body={},
        tool_transport="native",
        stream=False,
        endpoint_hint="no thinking handling; plain OpenAI-compatible chat",
    ),
}

DEFAULT_PROFILE = "qwen3-thinking"


def resolve_profile(name: str | None) -> TeacherProfile:
    key = (name or DEFAULT_PROFILE).lower()
    if key not in API_TEACHER_PROFILES:
        raise ValueError(
            f"Unknown teacher profile {name!r}; known: {sorted(API_TEACHER_PROFILES)}"
        )
    return API_TEACHER_PROFILES[key]


def profile_with_overrides(prof: TeacherProfile, **over) -> TeacherProfile:
    """Return a copy of ``prof`` with only the non-None overrides applied.

    Lets the CLI use ``default=None`` for every sampling flag, so "not passed"
    means "keep the profile value" rather than silently re-imposing an argparse
    default that would shadow the profile.
    """
    clean = {k: v for k, v in over.items() if v is not None}
    return replace(prof, **clean) if clean else prof


# ---------------------------------------------------------------- stats


class TeacherStats:
    """Thread-safe counters aggregated across every per-episode teacher client.

    ``generate_sft_data`` builds a FRESH teacher per episode and runs episodes in
    worker threads, so per-instance counters would be scattered and lost. One
    shared object, handed to each client by the factory, makes an end-of-run
    self-check possible — in particular ``reasoning_field`` being 0 is the signal
    that the relay is NOT separating the trace, so the run is relying entirely on
    the text-level fallback.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._c: Counter = Counter()

    def bump(self, key: str, n: int = 1) -> None:
        with self._lock:
            self._c[key] += n

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._c)

    def format_report(self) -> str:
        s = self.snapshot()
        calls = s.get("calls", 0)
        lines = [
            f"[api-teacher] calls={calls} streamed={s.get('streamed', 0)} "
            f"reasoning_field={s.get('reasoning_field', 0)} "
            f"think_stripped={s.get('think_stripped', 0)} "
            f"think_unterminated={s.get('think_unterminated', 0)}",
            f"[api-teacher] truncated_no_action={s.get('truncated_no_action', 0)} "
            f"escalated={s.get('escalated', 0)} "
            f"escalation_recovered={s.get('escalation_recovered', 0)} "
            f"escalation_failed={s.get('escalation_failed', 0)}",
            f"[api-teacher] native_tool_calls={s.get('native_tool_calls', 0)} "
            f"prose_tool_calls={s.get('prose_tool_calls', 0)} "
            f"no_tool_call={s.get('no_tool_call', 0)}",
        ]
        if s.get("stream_fallback"):
            lines.append(
                "[api-teacher] NOTE: the endpoint rejected non-streaming and this run "
                "auto-switched to streaming. Pass --teacher-stream on to skip the probe."
            )
        if calls and not s.get("reasoning_field"):
            lines.append(
                "[api-teacher] WARNING: no response carried a reasoning field. Either the "
                "model is non-thinking, or the relay does not separate the trace (it then "
                "arrives inline and is only removed by the text fallback — check "
                "think_stripped above is non-zero)."
            )
        if calls and not s.get("native_tool_calls") and s.get("prose_tool_calls"):
            lines.append(
                "[api-teacher] WARNING: every tool call arrived as PROSE, none structured. "
                "The endpoint is not doing tool-call parsing; the run is on the soft path."
            )
        return "\n".join(lines)


# ---------------------------------------------------------------- streaming


def _reasoning_of(obj: Any) -> str | None:
    """Read a separated reasoning trace off a message or a delta, whatever it's called.

    Pydantic v2 exposes unknown response fields as attributes AND in
    ``model_extra``; a plain dict (tests, odd relays) needs item access. Try all
    three so the counter is honest across shapes.
    """
    for fname in REASONING_FIELDS:
        val = getattr(obj, fname, None)
        if val is None:
            extra = getattr(obj, "model_extra", None)
            if isinstance(extra, dict):
                val = extra.get(fname)
        if val is None and isinstance(obj, dict):
            val = obj.get(fname)
        if val:
            return str(val)
    return None


def _get(obj: Any, name: str, default=None):
    """Attribute-or-item access, for SDK objects and plain dicts alike."""
    val = getattr(obj, name, None)
    if val is None and isinstance(obj, dict):
        val = obj.get(name)
    return default if val is None else val


@dataclass
class _StreamAccumulator:
    """Reassembles a token stream into the fields a non-streaming response has.

    A stream has no ``message`` object. Text arrives as ``delta.content`` chunks,
    the reasoning trace as ``delta.reasoning_content`` chunks, and each tool call
    as a series of ``delta.tool_calls`` fragments carrying an ``index`` plus
    partial ``id`` / ``function.name`` / ``function.arguments`` STRINGS. Arguments
    in particular are split across arbitrarily many chunks and are only valid JSON
    once concatenated, so accumulation must be by index and parsing must wait
    until the stream ends.
    """

    content: list[str] = field(default_factory=list)
    saw_reasoning: bool = False
    finish_reason: str | None = None
    # index -> {"id": str, "name": str, "arguments": str}
    tool_calls: dict[int, dict] = field(default_factory=dict)

    def feed_chunk(self, chunk: Any) -> None:
        choices = _get(chunk, "choices", []) or []
        if not choices:
            return
        choice = choices[0]

        fr = _get(choice, "finish_reason")
        if fr:
            self.finish_reason = str(fr)

        delta = _get(choice, "delta")
        if delta is None:
            return

        if _reasoning_of(delta):
            # Counted, never accumulated — the trace must not reach `content`.
            self.saw_reasoning = True

        text = _get(delta, "content")
        if text:
            self.content.append(str(text))

        for frag in _get(delta, "tool_calls", []) or []:
            idx = _get(frag, "index", 0)
            try:
                idx = int(idx)
            except (TypeError, ValueError):
                idx = 0
            slot = self.tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            fid = _get(frag, "id")
            if fid:
                slot["id"] = str(fid)
            fn = _get(frag, "function")
            if fn is not None:
                fname = _get(fn, "name")
                if fname:
                    slot["name"] = str(fname)
                fargs = _get(fn, "arguments")
                if fargs:
                    slot["arguments"] += str(fargs)

    def finish(self) -> tuple[str, list[NormalizedToolCall], str, bool]:
        """(content, tool_calls, finish_reason, saw_reasoning) — the message shape."""
        calls: list[NormalizedToolCall] = []
        for idx in sorted(self.tool_calls):
            slot = self.tool_calls[idx]
            if not slot["name"]:
                continue
            raw = slot["arguments"].strip()
            try:
                args = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                # A stream cut mid-arguments leaves invalid JSON. Preserve the raw
                # string (same convention as format_convert._coerce_arguments) so
                # the failure is debuggable instead of vanishing.
                args = {"_raw_arguments_string": raw}
            if not isinstance(args, dict):
                args = {"_value": args}
            calls.append(
                NormalizedToolCall(name=slot["name"], arguments=args, id=slot["id"] or None)
            )
        return ("".join(self.content), calls, self.finish_reason or "stop", self.saw_reasoning)


# ---------------------------------------------------------------- client


class ApiTeacherClient(OpenAITeacherClient):
    """Hosted OpenAI-compatible client for a thinking model.

    Overrides the two hooks ``OpenAITeacherClient`` exposes plus ``chat``:

    * ``_build_kwargs`` — adds ``top_p`` / ``extra_body`` / ``stream``, and in
      ``prose`` transport omits ``tool_choice`` while still sending ``tools``.
    * ``_to_response`` — drops the reasoning field, strips any inline trace, and
      records what it saw. Handles both a non-streaming response object and the
      synthetic one ``_stream_response`` builds.
    * ``chat`` — adds the streaming path, the non-streaming→streaming fallback,
      and the truncation escalation.

    Retry/backoff and the ``TeacherResponse`` contract are inherited unchanged.
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        profile: TeacherProfile | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict | None = None,
        strip_mode: str | None = None,
        tool_transport: str | None = None,
        stream: str | bool = "auto",
        max_retries: int = 3,
        timeout: float = 600.0,
        truncate_escalate: bool = True,
        truncate_escalate_cap: int = 32768,
        stats: TeacherStats | None = None,
    ):
        prof = profile or resolve_profile(DEFAULT_PROFILE)
        super().__init__(
            model=model,
            api_key=api_key,
            base_url=base_url,
            max_retries=max_retries,
            temperature=prof.temperature if temperature is None else temperature,
            max_tokens=prof.max_tokens if max_tokens is None else max_tokens,
            # A thinking turn generates thousands of tokens; the SDK's 60s default
            # would abort perfectly healthy generations and burn a retry.
            timeout=timeout,
        )
        self.profile = prof
        self.top_p = prof.top_p if top_p is None else top_p
        self.extra_body = dict(prof.extra_body if extra_body is None else extra_body)
        self.strip_mode = prof.strip_mode if strip_mode is None else strip_mode
        self.tool_transport = prof.tool_transport if tool_transport is None else tool_transport
        if self.tool_transport not in ("native", "prose"):
            raise ValueError(
                f"Unknown tool_transport {self.tool_transport!r} (expected native | prose)"
            )
        # 'auto' takes the profile's value but keeps the one-way fallback armed;
        # an explicit on/off is a user decision and disables the probe.
        if stream == "auto":
            self.stream = prof.stream
            self._allow_stream_fallback = not prof.stream
        else:
            self.stream = bool(stream)
            self._allow_stream_fallback = False
        self.truncate_escalate = bool(truncate_escalate)
        self.truncate_escalate_cap = int(truncate_escalate_cap)
        self.stats = stats or TeacherStats()

    # ------------------------------------------------------------- request

    def _build_kwargs(self, messages: Sequence[dict], tools: Sequence[dict]) -> dict:
        kwargs = super()._build_kwargs(messages, tools)
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if self.tool_transport == "prose":
            # Keep `tools` (the chat template needs them to describe the tool set)
            # but drop `tool_choice`: some endpoints reject tool_choice="auto"
            # when server-side tool parsing is unavailable. The model then emits
            # <tool_call> prose, which teacher_rollout already parses.
            kwargs.pop("tool_choice", None)
        if self.extra_body:
            # Merge over whatever the base class put there from its own
            # ``_extra_body`` (see OpenAITeacherClient.__init__ on why the two
            # fields are deliberately named differently). Profile values win on a
            # key collision — the profile is the more specific, model-family-aware
            # source. Base-only and subclass-only keys both survive.
            kwargs["extra_body"] = {**(kwargs.get("extra_body") or {}), **self.extra_body}
        if self.stream:
            kwargs["stream"] = True
        return kwargs

    # ------------------------------------------------------------- response

    def _stream_response(self, kwargs: dict):
        """Consume a stream into a plain object shaped like a non-streaming response.

        Returning the SAME shape means ``_to_response`` stays single-path: it never
        has to know whether the bytes arrived in one piece or a thousand.
        """
        acc = _StreamAccumulator()
        stream = self._create(kwargs)
        try:
            for chunk in stream:
                acc.feed_chunk(chunk)
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001 — never let cleanup mask a real error
                    pass

        content, calls, finish_reason, saw_reasoning = acc.finish()
        self.stats.bump("streamed")
        return _SyntheticResponse(
            content=content or None,
            tool_calls=calls,
            finish_reason=finish_reason,
            saw_reasoning=saw_reasoning,
        )

    def _to_response(self, resp) -> TeacherResponse:
        if isinstance(resp, _SyntheticResponse):
            raw_content = resp.content
            tool_calls = list(resp.tool_calls)
            finish_reason = resp.finish_reason
            saw_reasoning = resp.saw_reasoning
        else:
            choice = _get(resp, "choices", [])[0]
            msg = _get(choice, "message")
            # NOTE: the reasoning field is read ONLY to count it. It is deliberately
            # never merged into `content` — that is the whole point of this client.
            saw_reasoning = bool(_reasoning_of(msg))
            raw_content = _get(msg, "content")
            tool_calls = normalize_openai_tool_calls(_get(msg, "tool_calls", []) or [])
            finish_reason = str(_get(choice, "finish_reason", "stop") or "stop")

        if saw_reasoning:
            self.stats.bump("reasoning_field")

        stripped = strip_thinking(raw_content, self.strip_mode)
        if stripped.stripped:
            self.stats.bump("think_stripped")
        if stripped.unterminated:
            self.stats.bump("think_unterminated")

        out = TeacherResponse(
            content=stripped.text or None,
            tool_calls=tool_calls,
            finish_reason=finish_reason or "stop",
        )

        self.stats.bump("calls")
        if tool_calls:
            self.stats.bump("native_tool_calls")
        elif _has_tool_call(out.content, ()):
            self.stats.bump("prose_tool_calls")
        else:
            self.stats.bump("no_tool_call")
        return out

    # ------------------------------------------------------------- chat

    def _dispatch(self, kwargs: dict) -> TeacherResponse:
        """One request/response round, transparently handling the stream switch."""
        if self.stream:
            return self._to_response(self._stream_response(kwargs))
        try:
            return self._to_response(self._create(kwargs))
        except Exception as e:  # noqa: BLE001
            if not (self._allow_stream_fallback and _NEEDS_STREAM_RE.search(str(e))):
                raise
            # A thinking-only deployment refusing non-streaming. The fix is
            # mechanical, so make it stick for this client rather than failing an
            # expensive episode over a deployment detail.
            self.stream = True
            self._allow_stream_fallback = False
            self.stats.bump("stream_fallback")
            return self._to_response(self._stream_response({**kwargs, "stream": True}))

    def _is_truncated_without_action(self, resp: TeacherResponse) -> bool:
        return resp.finish_reason == "length" and not _has_tool_call(
            resp.content, resp.tool_calls
        )

    def chat(self, messages: Sequence[dict], tools: Sequence[dict]) -> TeacherResponse:
        kwargs = self._build_kwargs(messages, tools)
        out = self._dispatch(kwargs)

        if not self._is_truncated_without_action(out):
            return out

        # The turn spent its whole budget thinking and produced no action. Left as
        # is, the env sees an invalid action and (after --max-consecutive-invalid)
        # force-advances the event, losing it. One retry at double the budget
        # recovers the ordinary "thought a bit too long" case; a genuinely stuck
        # model still fails, just once.
        self.stats.bump("truncated_no_action")
        if not self.truncate_escalate:
            return out

        current = int(kwargs.get("max_tokens", 0))
        bumped = min(self.truncate_escalate_cap, current * 2)
        if bumped <= current:
            return out

        self.stats.bump("escalated")
        # A NEW kwargs dict, not a mutation: the first request already went out with
        # the original budget, and mutating would retroactively rewrite what any
        # observer (logging, a test double) saw.
        retry = self._dispatch({**kwargs, "max_tokens": bumped})
        self.stats.bump(
            "escalation_failed"
            if self._is_truncated_without_action(retry)
            else "escalation_recovered"
        )
        return retry


@dataclass
class _SyntheticResponse:
    """A reassembled stream, shaped like the parts of a response we consume."""

    content: str | None
    tool_calls: list[NormalizedToolCall]
    finish_reason: str
    saw_reasoning: bool


# ---------------------------------------------------------------- factory


def build_api_teacher(
    *,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    max_retries: int = 3,
    temperature: float | None = None,
    max_tokens: int | None = None,
    profile: str | TeacherProfile | None = None,
    **kwargs,
) -> ApiTeacherClient:
    """Build an API teacher from a profile name plus optional per-flag overrides.

    Reached from ``teacher_client.build_teacher(kind="api", ...)`` and from
    ``generate_sft_data_api``. ``model`` is required: which thinking model a relay
    serves is a deployment fact with no sensible default.
    """
    if not model:
        raise ValueError(
            "build_api_teacher requires an explicit model (e.g. "
            "qwen3-235b-a22b-thinking-2507); there is no default."
        )
    prof = profile if isinstance(profile, TeacherProfile) else resolve_profile(profile)
    return ApiTeacherClient(
        model=model,
        base_url=base_url,
        api_key=api_key,
        profile=prof,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=max_retries,
        **kwargs,
    )
