"""External LLM answerer for MemoryEnv.

In external-answerer mode, the RL agent only manages memory ops. When it calls
`complete_retrieval`, MemoryEnv hands the question + retrieved memories to this client,
which posts to an OpenAI-compatible endpoint at temperature=0 and returns the
synthesized answer string.

Why temperature=0 is mandatory:
  GRPO group-relative advantage requires that within a sibling group the only
  source of reward variance is the policy. If the answerer samples (T>0), two
  trajectories that retrieved identical memories can score different F1 — this
  is exactly the same class of bug fixed in commit de5535a (per-prompt QA
  subset freeze). Asserted in __init__.

Failure handling:
  Up to ``max_retries`` attempts with exponential backoff. Covers
  timeout / 5xx / connection / unparseable responses. On terminal failure the
  call raises ``ExternalAnswererError`` (chained ``__cause__``) — this bubbles
  out of env.step() and halts the trainer loudly. We intentionally do NOT
  swallow to reward=0; silent reward corruption is worse than a halted run.

  ONE deliberate carve-out: the upstream content-management filter (Azure-style
  400 with error code ``content_filter`` — possibly re-wrapped by a relay — or
  an HTTP 200 whose ``finish_reason`` is ``content_filter``). Its verdict is a
  function of the request CONTENT, not of infra health: identical prompts get
  (approximately) identical verdicts, so unlike transient infra noise it cannot
  inject random variance into GRPO group-relative advantage; and unlike infra
  failures it never heals by waiting — failing loud would permanently strand
  the run on any LoCoMo content the filter dislikes. Residual relay-routing
  flakiness ("sometimes the same prompt passes") is absorbed by a DEDICATED
  retry budget, decoupled from ``max_retries``: up to
  ``content_filter_max_retries`` filtered attempts, spaced by the FLAT
  ``content_filter_backoff`` (exponential backoff is pointless here — waiting
  longer doesn't change routing luck, only re-rolling does, so retry fast and
  spend the budget on count, not on wait). If still filtered, the call logs
  loudly and returns ``content_filter_fallback`` (default ``"unknown"``, the
  in-band "cannot answer" token — that QA scores F1≈0 / judge-WRONG instead of
  killing the run). Set ``content_filter_fallback=None`` to restore fail-loud:
  filtered attempts then count toward ``max_retries`` like any other error.

Construction shape mirrors ``rl4memory/sft/teacher_client.OpenAITeacherClient``
(api_key/base_url env fallbacks, max_retries=0 on the SDK so we own the loop).

Memory rendering follows mem0's official LoCoMo benchmark prompt
(``reference_packages/memory-benchmarks/benchmarks/locomo/prompts.py``):
  - cap at MEM0_MEMORY_LIMIT (200, mirroring ANSWERER_MEMORY_LIMIT) by slicing
    the retriever's already-score-sorted output first
  - then sort by raw ``created_at`` string (mem0 emits ISO-8601; empty string
    sorts smallest so undated items come first — same as reference)
  - render as ``(<human-readable date>) <memory text>`` with the
    ``%A, %B %d, %Y`` format (e.g. "Monday, May 08, 2023")
  - prompt ends with the literal ``ANSWER:`` sentinel; ``synthesize`` strips
    everything before the last ``ANSWER:`` so the 7-step reasoning doesn't
    leak into the final answer.
"""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime
from typing import Literal
from typing import Sequence

from ..prompts.answerer import (
    ANSWERER_STRICT_FALLBACK_CLAUSE,
    ANSWERER_SYSTEM_PROMPT,
    get_answerer_prompt,
)


MEM0_MEMORY_LIMIT = 200  # mirrors mem0/benchmarks/locomo/prompts.py:ANSWERER_MEMORY_LIMIT

_logger = logging.getLogger(__name__)

# Content-filter retry defaults, shared by ExternalAnswerer / FullContextAnswerer
# and surfaced as the run_eval flag / trainer yaml defaults. The budget is
# deliberately deep (relay routing decides pass/fail, so more rolls genuinely
# help) and the spacing flat (see module docstring).
DEFAULT_CONTENT_FILTER_MAX_RETRIES = 8
DEFAULT_CONTENT_FILTER_BACKOFF = 3.0


class ExternalAnswererError(RuntimeError):
    """Raised when the answerer exhausts retries. Original exception is chained."""


class _CompletionContentFiltered(ValueError):
    """HTTP 200 whose completion was filtered (``finish_reason=content_filter``).

    Subclasses ValueError so the existing retriable tuple catches it; tagged as
    a distinct type so ``_is_content_filter_error`` can route it to the
    content-filter fallback instead of the fail-loud path.
    """


def _field(obj: object, name: str, default=None):
    """Read a field from an OpenAI SDK object or a dict-shaped test response."""
    value = getattr(obj, name, None)
    if value is None and isinstance(obj, dict):
        value = obj.get(name)
    return default if value is None else value


def _text_length(value: object) -> int:
    """Return a bounded diagnostic length without logging response content."""
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value)
    try:
        return len(value)  # type: ignore[arg-type]
    except TypeError:
        return len(str(value))


def _usage_summary(usage: object) -> dict[str, object] | None:
    """Extract stable token counters from an SDK usage object, if present."""
    if usage is None:
        return None
    fields = ("prompt_tokens", "completion_tokens", "total_tokens")
    out = {name: _field(usage, name) for name in fields}
    return out if any(value is not None for value in out.values()) else None


def _empty_completion_diagnostics(
    response: object,
    choice: object,
    message: object,
    *,
    model: str,
    question: str,
    memories: Sequence[dict],
    messages: Sequence[dict],
    extra_body: dict | None,
    max_tokens: int,
    temperature: float,
    memory_time_field: str,
    answerer_prompt: str,
    elapsed_ms: int,
) -> str:
    """Build a response-shape-only diagnostic for an empty successful completion.

    Do not include question text, memory text, API credentials, or reasoning text:
    the diagnostic is intended for production logs and only needs response shape,
    sizes, and token accounting to distinguish truncation from relay defects.
    """
    user_chars = _text_length(messages[1].get("content")) if len(messages) > 1 else 0
    system_chars = _text_length(messages[0].get("content")) if messages else 0
    content = _field(message, "content")
    reasoning_content = _field(message, "reasoning_content")
    reasoning = _field(message, "reasoning")
    choice_count = _field(response, "choices", [])
    try:
        n_choices = len(choice_count or [])
    except TypeError:
        n_choices = -1
    return (
        "answerer returned empty content"
        f"; model={_field(response, 'model', model)!r}"
        f"; response_id={_field(response, 'id')!r}"
        f"; choices={n_choices}"
        f"; finish_reason={_field(choice, 'finish_reason')!r}"
        f"; content_type={type(content).__name__}"
        f"; content_len={_text_length(content)}"
        f"; reasoning_content_len={_text_length(reasoning_content)}"
        f"; reasoning_len={_text_length(reasoning)}"
        f"; usage={_usage_summary(_field(response, 'usage'))!r}"
        f"; question_len={len(question)}"
        f"; memories={len(memories)}"
        f"; system_chars={system_chars}"
        f"; user_chars={user_chars}"
        f"; max_tokens={max_tokens}"
        f"; temperature={temperature}"
        f"; memory_time_field={memory_time_field!r}"
        f"; answerer_prompt={answerer_prompt!r}"
        f"; elapsed_ms={elapsed_ms}"
        f"; extra_body_keys={sorted(str(key) for key in extra_body) if extra_body else []!r}"
    )


def _is_content_filter_error(exc: BaseException) -> bool:
    """True iff ``exc`` is the upstream content-management filter rejecting the
    request (Azure-style ``code: content_filter``, possibly re-wrapped by a
    relay) or our marker for a filtered completion.

    Checks, in order: our marker type; the openai SDK's parsed ``.code``
    attribute; the parsed error ``.body``; finally a substring match on the
    stringified exception (relays that mangle the body still embed the raw
    JSON in the message).
    """
    if isinstance(exc, _CompletionContentFiltered):
        return True
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code.strip().lower() == "content_filter":
        return True
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict) and str(err.get("code", "")).strip().lower() == "content_filter":
            return True
    return "content_filter" in str(exc)


class ExternalAnswerer:
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_retries: int = 10,
        backoff_initial: float = 1.0,
        backoff_max: float = 60.0,
        timeout: float = 60.0,
        max_tokens: int = 512,
        strict_unknown_fallback: bool = False,
        memory_time_field: Literal["created_at", "updated_at"] = "created_at",
        answerer_prompt: str = "default",
        content_filter_max_retries: int = DEFAULT_CONTENT_FILTER_MAX_RETRIES,
        content_filter_backoff: float = DEFAULT_CONTENT_FILTER_BACKOFF,
        content_filter_fallback: str | None = "unknown",
        extra_body: dict | None = None,
    ):
        if float(temperature) != 0.0:
            raise ValueError(
                f"ExternalAnswerer requires temperature=0.0 (got {temperature}). "
                "Non-zero answerer temperature contaminates GRPO group-relative "
                "advantage with answerer noise — same class of bug as commit de5535a."
            )
        if int(max_retries) < 1:
            raise ValueError(f"max_retries must be >= 1 (got {max_retries})")
        if int(content_filter_max_retries) < 1:
            raise ValueError(
                f"content_filter_max_retries must be >= 1 (got {content_filter_max_retries})"
            )
        if float(content_filter_backoff) < 0.0:
            raise ValueError(
                f"content_filter_backoff must be >= 0 (got {content_filter_backoff})"
            )
        if memory_time_field not in {"created_at", "updated_at"}:
            raise ValueError(
                "memory_time_field must be 'created_at' or 'updated_at' "
                f"(got {memory_time_field!r})"
            )
        # Resolve eagerly so an unknown name fails at construction (driver-side)
        # rather than inside a Ray worker on the first synthesize().
        system_template = get_answerer_prompt(answerer_prompt)

        # Defer OpenAI client construction. The SDK wraps an httpx connection
        # pool whose internal threading.RLock is non-picklable, which breaks
        # Ray cloudpickle when this object is shipped into a TaskRunner actor
        # via env_args. We resolve env vars here (driver-side) and rebuild the
        # client lazily per worker. See __getstate__ below.
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self._timeout = float(timeout)
        self._client = None
        self.model = str(model)
        self.temperature = 0.0
        self.max_retries = int(max_retries)
        self.backoff_initial = float(backoff_initial)
        self.backoff_max = float(backoff_max)
        self.max_tokens = int(max_tokens)
        # Mem0-aligned answerer prompt is "commit to an answer, never say unknown".
        # Legacy behavior (unknown on no-retrieval) is preserved behind this flag
        # so users who relied on unknown→F1=0 for their reward signal can opt in.
        self.strict_unknown_fallback = bool(strict_unknown_fallback)
        self.memory_time_field = memory_time_field
        # Name kept for logging/repr; the resolved text is what synthesize uses
        # (both are plain strings, so cloudpickle into Ray actors is unaffected).
        self.answerer_prompt = str(answerer_prompt)
        self._system_template = system_template
        self.content_filter_max_retries = int(content_filter_max_retries)
        self.content_filter_backoff = float(content_filter_backoff)
        self.content_filter_fallback = (
            None if content_filter_fallback is None else str(content_filter_fallback)
        )
        # Vendor-specific request fields the OpenAI SDK forwards verbatim in the
        # request body (it has no named kwarg for them). Endpoint-SPECIFIC on
        # purpose: some relay-served models REQUIRE one (Qwen3-30B-A3B rejects a
        # non-streaming call outright with "parameter.enable_thinking must be set
        # to false for non-streaming calls"), while OpenAI models REJECT the very
        # same field ("Unrecognized request argument supplied: enable_thinking").
        # So it can never be a global default. Left None → the kwarg is omitted
        # entirely and the request is byte-identical to before this existed.
        self._extra_body = dict(extra_body) if extra_body else None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI  # lazy: keep package import side-effect-free

            self._client = OpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout=self._timeout,
                max_retries=0,
            )
        return self._client

    def __getstate__(self):
        # Drop the live OpenAI client (httpx pool holds a threading.RLock) so
        # this object can be cloudpickled into Ray actors. Workers rebuild a
        # fresh client lazily on first synthesize().
        state = self.__dict__.copy()
        state["_client"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def synthesize(
        self,
        question: str,
        memories: Sequence[dict],
        *,
        reference_date: str = "",
    ) -> str:
        """Call the external LLM. Raises ExternalAnswererError after retries.

        Exception: a persistent upstream content filter returns
        ``content_filter_fallback`` instead of raising (see module docstring;
        disable with ``content_filter_fallback=None``).

        ``reference_date`` is the latest session date of the source conversation;
        it's injected into the mem0-aligned TEMPORAL GROUNDING step so the
        answerer doesn't hallucinate 2025/2026 dates. Defaults to ``"2023"``
        when empty — matches the mem0 official prompt's anchor for LoCoMo
        (2022-2024 timeframe).
        """
        from openai import APIConnectionError, APIError, APITimeoutError  # lazy

        # All templates take {strict_fallback}; "default" and all our_pro variants
        # take {reference_date}. str.format ignores unused kwargs, so one call serves
        # all (the longmemeval port deliberately dropped its date anchor — see
        # prompts/answerer.py deviation 1 for the revert point).
        system_prompt = self._system_template.format(
            reference_date=reference_date or "2023",
            strict_fallback=(
                ANSWERER_STRICT_FALLBACK_CLAUSE if self.strict_unknown_fallback else ""
            ),
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": _format_user_prompt(
                    question,
                    memories,
                    time_field=self.memory_time_field,
                ),
            },
        ]

        last_exc: Exception | None = None
        retriable = (APIConnectionError, APITimeoutError, APIError, ValueError)
        # Two DECOUPLED budgets: infra errors get max_retries attempts with
        # exponential backoff; content-filter hits get their own (deeper)
        # content_filter_max_retries budget with a flat, short delay — so a
        # small answerer max_retries never silently truncates the filter
        # re-roll budget, and filter re-rolls never inflate the infra backoff.
        infra_failures = 0
        content_filter_hits = 0
        attempt = 0
        empty_content_attempts = 0
        last_empty_content_diagnostic: str | None = None

        while True:
            attempt += 1
            attempt_started = time.monotonic()
            try:
                resp = self._get_client().chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    **({"extra_body": dict(self._extra_body)} if self._extra_body else {}),
                )
                choice = resp.choices[0]
                content = choice.message.content
                if not content or not content.strip():
                    if getattr(choice, "finish_reason", None) == "content_filter":
                        raise _CompletionContentFiltered(
                            "completion filtered by upstream content policy "
                            "(finish_reason=content_filter)"
                        )
                    diagnostic = _empty_completion_diagnostics(
                        resp,
                        choice,
                        choice.message,
                        model=self.model,
                        question=question,
                        memories=memories,
                        messages=messages,
                        extra_body=self._extra_body,
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                        memory_time_field=self.memory_time_field,
                        answerer_prompt=self.answerer_prompt,
                        elapsed_ms=int((time.monotonic() - attempt_started) * 1000),
                    ) + f"; attempt={attempt}"
                    empty_content_attempts += 1
                    last_empty_content_diagnostic = diagnostic
                    raise ValueError(diagnostic)
                return _strip_to_answer(content.strip())
            except retriable as e:
                last_exc = e
                # Content-dependent verdict, not infra noise — see module
                # docstring. With the fallback disabled (None) filter errors
                # drop into the infra branch and count toward max_retries.
                if self.content_filter_fallback is not None and _is_content_filter_error(e):
                    content_filter_hits += 1
                    if content_filter_hits >= self.content_filter_max_retries:
                        print(
                            "[external-answerer] content_filter persisted after "
                            f"{content_filter_hits} filtered attempt(s); returning "
                            f"fallback answer {self.content_filter_fallback!r} for "
                            f"question: {question[:120]!r}",
                            flush=True,
                        )
                        return self.content_filter_fallback
                    delay = self.content_filter_backoff
                else:
                    infra_failures += 1
                    if infra_failures >= self.max_retries:
                        if empty_content_attempts:
                            _logger.warning(
                                "[external-answerer] terminal empty-content diagnostics: "
                                "empty_content_attempts=%d; last=%s",
                                empty_content_attempts,
                                last_empty_content_diagnostic or str(last_exc),
                            )
                        break
                    delay = min(
                        self.backoff_initial * (2 ** (infra_failures - 1)),
                        self.backoff_max,
                    )
                time.sleep(delay)

        raise ExternalAnswererError(
            f"external answerer failed after {self.max_retries} attempts"
        ) from last_exc


# ---------------------------------------------------------- prompt rendering


# Try these in order when turning a mem0 ``created_at`` string into a datetime.
# Mirrors reference_packages/memory-benchmarks/benchmarks/locomo/prompts.py
# (``_to_human_date``) — strip the trailing 'Z' / fractional seconds before
# matching against any of these.
_ISO_FORMATS = (
    "%Y-%m-%dT%H:%M:%S%z",
    "%Y-%m-%dT%H:%M:%S.%f%z",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d",
)


def _human_date_from_iso(iso_str: str) -> str:
    """Convert a mem0 ``created_at`` ISO string to e.g. ``"Monday, May 08, 2023"``.

    Mirrors reference ``_to_human_date``: try the canonical ISO variants,
    fall back to the ``YYYY-MM-DD`` prefix when nothing matches.
    """
    # Reference strips trailing 'Z' and any fractional/tz tail past char 26
    # before parsing — replicate so behavior is bit-for-bit comparable.
    cleaned = iso_str[:26].rstrip("Z")
    for fmt in _ISO_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt.replace("%z", "")).strftime("%A, %B %d, %Y")
        except ValueError:
            continue
    return iso_str[:10]


def _strip_to_answer(text: str) -> str:
    """Reduce a raw answerer completion to the final answer.

    Two stages, in this order:

    1. Drop reasoning blocks via :func:`strip_thinking` — ``<think>`` and the
       ``<mem_thinking>`` family the ``longmemeval`` prompt asks for, including
       the unclosed form a truncated completion leaves behind. Without this the
       chain-of-thought would reach the LLM judge verbatim (the judge reads
       ``pred_raw``) and would fill the 200-char ``extract_answer`` window that
       feeds F1/EM.
    2. If the model emitted the ``ANSWER:`` sentinel, keep only what follows it.

    Stripping first matters: the reasoning body itself may quote the string
    "ANSWER:" while walking through the rules, and ``rsplit`` on the raw text
    would then cut at the wrong place.

    Text with neither a reasoning block nor a sentinel is returned cleaned but
    otherwise intact — defensive for models that skip both.
    """
    from .metrics import strip_thinking  # local: keep module import graph flat

    text = strip_thinking(text).strip()
    if "ANSWER:" in text:
        return text.rsplit("ANSWER:", 1)[-1].strip().strip('"').strip("'").strip()
    return text


def _memory_timestamp(m: dict, time_field: str) -> str:
    if time_field == "updated_at":
        return m.get("updated_at", "") or m.get("created_at", "") or ""
    return m.get("created_at", "") or ""


def _format_user_prompt(
    question: str,
    memories: Sequence[dict],
    *,
    time_field: Literal["created_at", "updated_at"] = "created_at",
) -> str:
    """Render question + memories in the mem0-aligned chronological format.

    Mirrors ``get_answer_generation_prompt`` in
    ``reference_packages/memory-benchmarks/benchmarks/locomo/prompts.py``:
    first slice to ``MEM0_MEMORY_LIMIT`` (preserving the retriever's score
    order), then sort by raw ``created_at`` string (empty string sorts
    smallest → undated items go first, same as reference).
    """
    if not memories:
        memory_block = "(No relevant memories found)"
    else:
        top_results = list(memories)[:MEM0_MEMORY_LIMIT]
        sorted_results = sorted(
            top_results,
            key=lambda m: _memory_timestamp(m, time_field),
        )
        lines = [
            "The following memories are presented in chronological order (oldest to newest).",
            "",
        ]
        for m in sorted_results:
            text = m.get("memory") or m.get("content") or ""
            if not text:
                continue
            timestamp = _memory_timestamp(m, time_field)
            if timestamp:
                lines.append(f"({_human_date_from_iso(timestamp)}) {text}")
            else:
                lines.append(f"(unknown date) {text}")
        memory_block = "\n".join(lines)

    return f"""Question:
{question}

Retrieved memories:
{memory_block}

ANSWER:"""
