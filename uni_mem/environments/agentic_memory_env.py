"""AgenticMemoryEnv - event-driven memory-management environment.

Unlike MemoryEnv, this environment does not expose extraction/retrieval phases
or env-side auto-search. The agent sees only external events:

- ingest: a conversation chunk arrived
- query: a question arrived

The policy decides when to search, write, update, delete, answer, and finish.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import time
import uuid
from types import SimpleNamespace
from typing import Any

_UNSET_GATE_A = object()

from ..data.conversation_utils import (
    build_dia_to_chunk_index,
    evidence_owning_chunks,
    format_conversation,
    format_recent_dialogue,
    truncate_conversation,
)
from ..prompts.agentic_memory_agent import (
    AGENTIC_INGEST_EVENT_PROMPT,
    AGENTIC_INGEST_EVENT_PROMPT_WITH_RECENT,
    AGENTIC_INGEST_EVENT_PROMPT_WITH_TOOL,
    AGENTIC_QUERY_EVENT_PROMPT,
)
from ..tools.mem0_factory import Mem0Factory
from ..tools.mem0_instrument import pop as _mem0_subtimings_pop
from ..tools.memory_tools import (
    DEFAULT_MEMORY_SEARCH_LIMIT,
    TOOL_MAP,
    FinishEventTool,
    ReadRecentDialogueTool,
    get_search_renderer,
    parse_tool_arguments,
)
from ..utils import progress
from .memory_env import (
    _DEFAULT_MAX_STEPS,
    _DEFAULT_QA_SAMPLE,
    _DEFAULT_QA_SAMPLE_SEED,
    _DEFAULT_TRUNCATE_TOKENS,
    _RAW_TEXT_TOOL,
    MemoryEnv,
    _stringify_tool_output,
)

# Default event-prompt bundle: the four module-level templates, exposed as one
# duck-typed object so _event_obs can read them uniformly from either the
# injected bundle or this fallback. Built locally (NOT imported from
# ..harness.spec) to keep the env engine — mechanism — free of any dependency on
# the versioned harness package; harness/__init__ -> builder -> this module, so a
# top-level harness import here would cycle. An injected EventPromptBundle
# duck-types against the same four attribute names.
_DEFAULT_EVENT_PROMPTS = SimpleNamespace(
    ingest_off=AGENTIC_INGEST_EVENT_PROMPT,
    ingest_window=AGENTIC_INGEST_EVENT_PROMPT_WITH_RECENT,
    ingest_tool=AGENTIC_INGEST_EVENT_PROMPT_WITH_TOOL,
    query=AGENTIC_QUERY_EVENT_PROMPT,
)

_AGENTIC_EXECUTABLE_TOOLS = frozenset({
    "memory_search",
    "create_memory",
    "update_memory",
    "delete_memory",
    "answer_query",
})
_AGENTIC_ALLOWED_TOOLS_BY_EVENT: dict[str, frozenset[str]] = {
    "ingest": frozenset({
        "memory_search",
        "create_memory",
        "update_memory",
        "delete_memory",
    }),
    "query": frozenset({
        "memory_search",
        "answer_query",
    }),
}
_AGENTIC_RETRIEVAL_TOOLS = frozenset({"memory_search"})
_AGENTIC_WRITE_TOOLS = frozenset({"create_memory", "update_memory", "delete_memory"})
_DEFAULT_MAX_EVENT_STEPS = 12
_DEFAULT_AGENTIC_SEARCH_LIMIT = 10
_DEFAULT_AGENTIC_QUERY_SEARCH_LIMIT = 20
_DEFAULT_AGENTIC_SEARCH_MAX_LIMIT = 200

# Episode-local memory-id alias. mem0 stores full UUIDs (and qdrant point IDs
# must be int / valid UUID — see plan), but a 36-char UUID tokenizes to ~18
# tokens. When enabled, search/get results are shown to the model with a short
# alias (``m1``, ``m2``, ...) instead, and update/delete/get arguments carrying
# an alias are translated back to the real UUID before the tool runs. The cache
# fed to the external answerer keeps full UUIDs, so this is model-facing only.
_DEFAULT_MEMORY_ID_ALIAS = True
_ALIAS_RE = re.compile(r"^m\d+$")
# Tools whose ``memory_id`` argument may arrive as an alias and must be
# translated back to a real UUID before forward().
_ALIAS_ARG_TOOLS = frozenset({"update_memory", "delete_memory", "memory_get"})

# Stall guard for parse-failure loops. A weak/base policy at temperature=0 can
# emit the SAME malformed tool call every step (e.g. ``{"finish_event",
# "arguments": {}}`` missing the ``"name"`` key). rllm's parser swallows it and
# ToolAgent falls back to a ``name="finish"`` action (tool_agent.py:132-144),
# which this env has no legal tool for; the resulting error never advances the
# event, so the loop runs until max_event_steps, bloating the prompt and step
# budget. After this many CONSECUTIVE invalid actions we force the event to
# advance. <=0 disables the guard.
_DEFAULT_MAX_CONSECUTIVE_INVALID = 3

# Stall guard for repeated-search loops. A weak/base policy at temperature=0 can
# emit the SAME memory_search (same normalized query + same effective limit)
# every step: a LEGAL tool call, so the invalid-action guard above never counts
# it, yet each call returns a verbose result that inflates the prompt until the
# engine hard-breaks the trajectory on PROMPT_TRUNCATION. A repeat is short-
# circuited (no mem0 hit, no token growth); after this many CONSECUTIVE repeats
# we force the event to advance. <=0 disables the guard.
_DEFAULT_MAX_CONSECUTIVE_DUPLICATE_SEARCH = 3

# Per-event output-token soft budget. The env cannot see the agent's full
# message list (system prompt + trimmed rounds live in MemoryAgent), so it
# bounds the one thing it DOES produce: the cumulative tool-output text within
# the current event (the dominant growth term — verbose search results). When
# the running estimate crosses the budget we force the event to finish BEFORE
# the engine's max_prompt_length check would hard-break the trajectory. <=0
# disables the gate. The env default is 0 (off); run_eval derives a concrete
# positive value from --max-prompt-length and passes it in.
_DEFAULT_MAX_EVENT_OUTPUT_TOKENS = 0
# Rough chars-per-token divisor for the env-side estimate (no tokenizer here).
_EVENT_OUTPUT_CHARS_PER_TOKEN = 4

# Shared feedback for a step that produced no executable tool call (empty,
# raw text, or the ToolAgent ``finish`` fallback). States the real cause and
# the exact wire format. This is a runtime tool_output string only — it does
# NOT touch the system/event prompts or any tool schema, so it cannot drift SFT.
_INVALID_ACTION_HINT = (
    'error: no valid tool call was parsed (invalid JSON or missing "name" field). '
    'Emit exactly one tool call as '
    '<tool_call>{"name": "<tool>", "arguments": {<json>}}</tool_call>. '
    'To do nothing this event, call <tool_call>{"name": "finish_event", "arguments": {}}</tool_call>.'
)

# Short-circuit feedback for a memory_search that repeats one already issued in
# THIS event (same normalized query + same effective limit). Returned instead of
# re-hitting mem0 so the prompt stops growing, while telling the policy to use
# the results it already has. Runtime tool_output only — does not touch any
# prompt/schema, so it cannot drift SFT.
_DUPLICATE_SEARCH_HINT = (
    "error: duplicate search — you already searched this in this event; use the "
    "results already shown above, then write or call finish_event."
)

# Per-event search budget (v2_2+). An iterative-search policy (one focused query
# per topic / hop) needs a bound on how many EXECUTED memory_search calls one
# event may issue: the step budget alone is too coarse — 15 searches × 10
# results fill the context with memory summaries before the write phase starts.
# When exhausted, further searches return the hint below and NOTHING else
# changes — no forced advance: the agent keeps its remaining steps to write /
# answer from the evidence already retrieved. Duplicate searches are short-
# circuited by the guard above and never consume budget. <=0 disables (legacy
# behavior, and the default).
_DEFAULT_MAX_SEARCHES_PER_EVENT = 0

_SEARCH_BUDGET_EXHAUSTED_HINT = (
    "error: search budget exhausted for this event — use the results already "
    "retrieved above to decide writes or answer, then call finish_event."
)

# Bundled-finish absorption (replaces the pre-2026-07-28 all-or-nothing
# rejection). When finish_event arrives bundled with other tool calls, the
# non-finish calls DO run through the normal dispatcher and only the finish is
# swallowed — telling the model "nothing was executed" would be a lie it then
# acts on (re-issuing writes it already made → duplicate memories), and the
# old rejection cost a full wasted turn per occurrence (1578/episode-batch in
# the 2026-07-28 v2_3 evals), pushing the policy toward one-search-then-quit
# query events. The event deliberately does NOT advance on an absorbed finish.
# Deliberately NOT prefixed "error:": the only rejected part is the finish.
# Runtime tool_output only — does not touch any prompt/schema, cannot drift SFT.
_FINISH_ABSORBED_HINT = (
    "note: finish_event was not executed because it was bundled with other tool "
    "calls; those calls DID run and their results are shown above. Review them, "
    "then call finish_event alone to end this event."
)

# Discriminates a tool ToolOutput.error produced by a backend except-block
# (every forward formats those as f"{type(e).__name__}: {e}" — CamelCase class
# name, colon, space) from argument-validation messages ("content is required",
# "missing _run_id ..."). Heuristic, feeds the monitoring-only
# agentic_tool_backend_errors counter — never model-facing, never spec_hash.
_BACKEND_ERROR_SHAPE = re.compile(r"^[A-Z][A-Za-z0-9_]*: ")
# Agent-caused write-target misses: a hallucinated/stale memory_id on
# update/delete passes _required_str and reaches mem0, which raises ValueError
# ("Memory with id ... not found" / "Please provide a valid 'memory_id'") —
# exception-shaped, but a policy mistake, not an infra failure. Excluded from
# agentic_tool_backend_errors so that curve stays a clean infra alarm; still
# counted in agentic_tool_error_calls. (MockMemory returns the miss as output
# without raising, so this path only fires against the real mem0 backend.)
_ID_MISS_ERROR_SHAPE = re.compile(r"^ValueError\b.*(not found|memory_id)", re.IGNORECASE | re.DOTALL)

# How the event-level search limit interacts with an agent-passed ``limit``:
#   "floor"    — legacy: raise any smaller agent limit up to the event value
#                (protects recall for weak zero-shot policies).
#   "cap_only" — respect the agent's explicit limit verbatim (min 1); the event
#                value fills in only when the agent omits limit; only the hard
#                ceiling (agentic_search_max_limit) still applies. Makes the
#                limit argument a real action so RL can learn search depth.
_SEARCH_LIMIT_MODES = frozenset({"floor", "cap_only"})
_DEFAULT_SEARCH_LIMIT_MODE = "floor"

# Recent-dialogue feature: give a chunked ingest event read-only access to the
# turns it already processed earlier in the SAME session, so it can resolve
# pronouns / back-references the current chunk cannot explain on its own.
#   "off"    - no preceding-turn context (default; current baseline behavior)
#   "window" - pre-inject the last k same-session turns into the ingest prompt
#   "tool"   - expose a read_recent_dialogue tool the agent pulls on demand
_RECENT_DIALOGUE_MODES = frozenset({"off", "window", "tool"})
_DEFAULT_RECENT_DIALOGUE_MODE = "off"
_DEFAULT_RECENT_DIALOGUE_K = 8
_RECENT_DIALOGUE_TOOL_MAX_TURNS = 50
_DEFAULT_SEARCH_RENDER = "compact"

# Fields kept when stashing per-QA retrieval evidence. Mirrors the mem0
# baseline's _MEMORY_RECORD_FIELDS so EvalRecord.retrieved_memories has the same
# shape across the agent and baseline paths.
_EVIDENCE_MEMORY_FIELDS = ("id", "memory", "score", "metadata")


def _compact_memory_for_evidence(m: Any) -> dict:
    """Keep only the fields useful for offline retrieval debugging."""
    if not isinstance(m, dict):
        return {}
    return {k: m[k] for k in _EVIDENCE_MEMORY_FIELDS if k in m}


# Superseded-version recall. Key names duplicated from patched_mem0_memory /
# mock_mem0 (importing either would drag mem0ai or invert the layering); the
# three MUST stay in sync.
_SUPERSEDED_FLAG_KEY = "_keep_superseded"
_SUPERSEDED_KEY = "superseded"
_DEFAULT_SUPERSEDED_KEEP_N = 2


def _superseded_entries(memories: list[dict]) -> list[dict]:
    """Synthesize answerer-ready rows for the versions these memories overwrote.

    Each memory's payload may carry ``metadata.superseded`` — the texts an
    ``update_memory`` replaced (written by ``_merge_superseded``, oldest-first).
    This turns them into rows the frozen answerer renders like any other memory:
    ``_format_user_prompt`` only reads ``memory`` / ``created_at`` /
    ``updated_at``, so nothing else is needed.

    Dedup is against the CURRENT texts in ``memories`` and against rows already
    emitted, so an overwrite that only reworded (or a text re-created elsewhere)
    doesn't hand the answerer the same fact twice.

    Ids are suffixed (``<uuid>#sup0``) purely so the rows stay distinguishable in
    a credit dump; nothing joins on them. Returns [] when no memory carries the
    field — the common case, including every run with the switch off.
    """
    seen = {
        str(m.get("memory")) for m in memories
        if isinstance(m, dict) and m.get("memory")
    }
    out: list[dict] = []
    for m in memories:
        if not isinstance(m, dict):
            continue
        meta = m.get("metadata")
        entries = meta.get(_SUPERSEDED_KEY) if isinstance(meta, dict) else None
        if not isinstance(entries, list):
            continue
        for k, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            text = entry.get("memory")
            if not isinstance(text, str) or not text or text in seen:
                continue
            seen.add(text)
            out.append({
                "id": f"{m.get('id')}#sup{k}",
                "memory": text,
                "created_at": entry.get("created_at"),
                "updated_at": entry.get("updated_at"),
            })
    return out


class AgenticMemoryEnv(MemoryEnv):
    """A thinner agent loop over memory tools.

    It intentionally reuses MemoryEnv's task parsing, chunking, reward, and
    cleanup helpers while replacing the phase-driven step machine.
    """

    def __init__(
        self,
        task: dict[str, Any] | None = None,
        max_steps: int = _DEFAULT_MAX_STEPS,
        reward_fn=None,
        tool_map: dict[str, type] | None = None,
        qa_sample_size: int = _DEFAULT_QA_SAMPLE,
        qa_sample_seed: int = _DEFAULT_QA_SAMPLE_SEED,
        val_qa_sample_size: int = 0,
        mem0_config: dict | None = None,
        mem0_service: dict | None = None,
        conv_truncate_tokens: int | None = _DEFAULT_TRUNCATE_TOKENS,
        seed: int | None = None,
        external_answerer: Any | None = None,
        reward_judge: Any | None = None,
        w_probe: Any | None = None,
        ingestion_chunk_size: int | None = None,
        exclude_categories: list[int] | tuple[int, ...] | set[int] | None = None,
        max_event_steps: int = _DEFAULT_MAX_EVENT_STEPS,
        max_consecutive_invalid_actions: int = _DEFAULT_MAX_CONSECUTIVE_INVALID,
        max_consecutive_duplicate_search: int = _DEFAULT_MAX_CONSECUTIVE_DUPLICATE_SEARCH,
        max_event_output_tokens: int = _DEFAULT_MAX_EVENT_OUTPUT_TOKENS,
        agentic_search_limit: int = _DEFAULT_AGENTIC_SEARCH_LIMIT,
        agentic_query_search_limit: int = _DEFAULT_AGENTIC_QUERY_SEARCH_LIMIT,
        agentic_search_max_limit: int = _DEFAULT_AGENTIC_SEARCH_MAX_LIMIT,
        search_limit_mode: str = _DEFAULT_SEARCH_LIMIT_MODE,
        max_searches_per_event: int = _DEFAULT_MAX_SEARCHES_PER_EVENT,
        strict_agentic_protocol: bool = True,
        recent_dialogue_mode: str = _DEFAULT_RECENT_DIALOGUE_MODE,
        recent_dialogue_k: int = _DEFAULT_RECENT_DIALOGUE_K,
        memory_id_alias: bool = _DEFAULT_MEMORY_ID_ALIAS,
        event_prompts=None,
        search_render: str = _DEFAULT_SEARCH_RENDER,
        stash_raw_retrieval: bool = False,
        reanswer_localize: bool = False,
        query_reanswer_gate: bool = False,
        reanswer_include_superseded: bool = False,
        superseded_keep_n: int = _DEFAULT_SUPERSEDED_KEEP_N,
        **_kwargs,
    ):
        super().__init__(
            task=task,
            max_steps=max_steps,
            reward_fn=reward_fn,
            tool_map=tool_map or TOOL_MAP,
            qa_sample_size=qa_sample_size,
            qa_sample_seed=qa_sample_seed,
            val_qa_sample_size=val_qa_sample_size,
            mem0_config=mem0_config,
            mem0_service=mem0_service,
            conv_truncate_tokens=conv_truncate_tokens,
            seed=seed,
            external_answerer=external_answerer,
            ingestion_chunk_size=ingestion_chunk_size,
            exclude_categories=exclude_categories,
        )
        # Reward-side graded judge (B1 / Phase A). When set, the query event scores
        # the synthesized answer A(q) right after synthesis (live-store window) and
        # ships it down the per_qa_* channel. None on the self-answer / SFT / eval
        # paths → A(q) is simply absent (per_qa_A stays None-filled). Agentic-only,
        # so it is stored here, not on the base MemoryEnv.
        self.reward_judge = reward_judge
        # Strict-W write-fidelity probe (Phase D / B3 load-bearing wall). When set,
        # the query event probes the LIVE store at finish for W(q) — "does the
        # store hold a memory that faithfully preserves q's gold answer" — and
        # ships it down the per_qa_* channel. None on every default path → W is
        # simply absent (per_qa_W stays None-filled). The probe is an injectable
        # WProbe (scheme A high-k search / B full get_all); stored here, not on the
        # base MemoryEnv, because it is agentic-only and diagnostic (never in
        # spec_hash). Default OFF: the whole W probe never runs without it.
        self.w_probe = w_probe
        # Answer-wrong localization (OFF by default). When ON and a judge is wired,
        # for every QA the judge marked WRONG (A=0) AND whose evidence resolves to
        # ingest chunks, the env re-answers over the evidence-indexed memory set
        # (memories whose chunk_lineage overlaps the QA's gold evidence chunks) and
        # ships the verdict down the per_qa_* channel as ``qa_reanswer``. Used by
        # the training side to split an A=0 into "retrieval fault" (re-answer got it
        # right → the write side was fine) vs "write fault" (re-answer still failed).
        # Default OFF → the whole re-answer path never runs; reward unaffected.
        self.reanswer_localize = bool(reanswer_localize)
        # Query-side re-answer gating (OFF by default). When ON, a wrong-answer QA
        # is re-answered over the evidence-indexed memory set and the verdict gates
        # the QUERY event's reward in the workflow (_judge_event_rewards query
        # branch): re-answer 1 → query reward 0 (memory exists, retrieval missed);
        # re-answer 0 / None → query event masked (memory absent / unmeasured, the
        # query policy cannot learn it). This shares the SAME re-answer computation
        # as ``reanswer_localize`` but consumes it on the query side instead of the
        # ingest side. Either flag ON computes the re-answer signal; both OFF → None.
        self.query_reanswer_gate = bool(query_reanswer_gate)
        # Superseded-version recall (OFF by default). An update_memory OVERWRITES
        # the payload text, and every evidence-indexed recall (the re-answer path
        # and PhasedEvIndexEnv's ingest scoring) only ever sees the CURRENT text —
        # so a memory written correctly from a gold chunk and later overwritten
        # with something worse reads as a write-side miss. When ON, update_memory
        # is asked to keep the version it overwrites on the memory's own payload
        # (``_merge_superseded``), and the evidence-indexed memory set is
        # AUGMENTED with those versions before the answerer sees it. OFF → no flag
        # is ever armed, no payload grows, and both recalls stay byte-identical.
        self.reanswer_include_superseded = bool(reanswer_include_superseded)
        try:
            self.superseded_keep_n = max(0, int(superseded_keep_n))
        except (TypeError, ValueError):
            self.superseded_keep_n = _DEFAULT_SUPERSEDED_KEEP_N
        self.event_type: str = "ingest"
        # Per-step event tag, snapshotted at the top of step() before any event
        # advance. Stamped onto every step's info by _tag_step_info; consumed by
        # the credit-assignment seam (event_type/event_index → event key).
        self._cur_event_type: str = "ingest"
        self._cur_event_index: int = 0
        # Per-step tool-call format signal, snapshotted at step() entry from
        # _is_invalid_action. +1 = a legal executable tool call, -1 = malformed
        # (parse failure / empty / no executable name). Set on EVERY step() entry
        # before any return path, so a real step row is always ±1; the 0 default
        # only survives on paths that never call step() (structured/baseline).
        # Stamped onto info by _tag_step_info; consumed by the event-credit seam as
        # a per-row advantage increment (rllm.credit.format_step_coeff, default OFF).
        self._cur_step_format: int = 0
        self._pending_answer: str | None = None
        self.max_event_steps = int(max_event_steps)
        self.max_consecutive_invalid_actions = int(max_consecutive_invalid_actions)
        self.max_consecutive_duplicate_search = int(max_consecutive_duplicate_search)
        self.max_event_output_tokens = int(max_event_output_tokens)
        self.agentic_search_limit = max(1, int(agentic_search_limit))
        self.agentic_query_search_limit = max(1, int(agentic_query_search_limit))
        self.agentic_search_max_limit = max(
            self.agentic_search_limit,
            self.agentic_query_search_limit,
            int(agentic_search_max_limit),
        )
        mode_sl = str(search_limit_mode or _DEFAULT_SEARCH_LIMIT_MODE).lower()
        if mode_sl not in _SEARCH_LIMIT_MODES:
            raise ValueError(
                f"search_limit_mode must be one of {sorted(_SEARCH_LIMIT_MODES)}, "
                f"got {search_limit_mode!r}"
            )
        self.search_limit_mode = mode_sl
        self.max_searches_per_event = int(max_searches_per_event)
        self.strict_agentic_protocol = bool(strict_agentic_protocol)
        mode = str(recent_dialogue_mode or "off").lower()
        if mode not in _RECENT_DIALOGUE_MODES:
            raise ValueError(
                f"recent_dialogue_mode must be one of {sorted(_RECENT_DIALOGUE_MODES)}, "
                f"got {recent_dialogue_mode!r}"
            )
        self.recent_dialogue_mode = mode
        self.recent_dialogue_k = max(1, int(recent_dialogue_k))
        self.memory_id_alias = bool(memory_id_alias)
        # Versioned search-result renderer (build_harness injects a spec's
        # ``search_render`` name; the name goes into spec_hash). Resolve to the
        # shared registry impl here; default "compact" keeps output byte-identical.
        self.search_render = str(search_render or _DEFAULT_SEARCH_RENDER)
        self._search_renderer = get_search_renderer(self.search_render)
        # Versioned event-prompt templates (build_harness injects a spec's
        # EventPromptBundle); None falls back to the current module constants so
        # the default path stays byte-identical.
        self.event_prompts = event_prompts or _DEFAULT_EVENT_PROMPTS
        # Diagnostic-only (default OFF): retain the exact, uncompacted retrieval
        # payload given to the answerer so post-hoc overlays compare like-for-like.
        self.stash_raw_retrieval = bool(stash_raw_retrieval)
        self.event_step_count = 0
        self._consecutive_invalid_actions = 0
        self._event_observed_retrieval = False
        # Per-event guards (reset together via _reset_event_state).
        self._event_search_signatures: set[tuple[str, int]] = set()
        self._consecutive_duplicate_search = 0
        self._event_output_tokens_est = 0
        self._event_search_count = 0
        self._agentic_stats: dict[str, int | float] = {}
        # Pending latency budget, flushed by step(). Values accumulate across
        # same-kind calls between two flushes (a step can run several searches;
        # _finish can pay several answerer/judge calls) — overwrite would
        # undercount everything except policy_gen. _n carries the call counts.
        self._pending_latency: dict[str, float] = {}
        self._pending_latency_n: dict[str, int] = {}
        self._episode_wall_start = time.monotonic()
        # Episode-local memory-id alias tables (populated in reset()).
        self._alias_to_uuid: dict[str, str] = {}
        self._uuid_to_alias: dict[str, str] = {}
        self._alias_seq = 0

    def _reset_event_state(self) -> None:
        """Zero every per-event guard counter in one place.

        Called at episode reset and at each event-advance boundary
        (_finish_ingest_event / _finish_query_event / _timeout_query_event) so a
        new field can never be added to one path and forgotten in another. Does
        NOT touch episode-level state (alias tables, agentic stats, run_id).
        """
        self.event_step_count = 0
        self._consecutive_invalid_actions = 0
        self._event_observed_retrieval = False
        self._event_search_signatures = set()
        self._consecutive_duplicate_search = 0
        self._event_output_tokens_est = 0
        self._event_search_count = 0

    @staticmethod
    def from_dict(info: dict) -> "AgenticMemoryEnv":
        info = dict(info)
        cfg = {
            "tool_map": info.pop("tool_map", None),
            "reward_fn": info.pop("reward_fn", None),
            "max_steps": info.pop("max_steps", _DEFAULT_MAX_STEPS),
            "qa_sample_size": info.pop("qa_sample_size", _DEFAULT_QA_SAMPLE),
            "qa_sample_seed": info.pop("qa_sample_seed", _DEFAULT_QA_SAMPLE_SEED),
            "val_qa_sample_size": info.pop("val_qa_sample_size", 0),
            "mem0_config": info.pop("mem0_config", None),
            "mem0_service": info.pop("mem0_service", None),
            "conv_truncate_tokens": info.pop("conv_truncate_tokens", _DEFAULT_TRUNCATE_TOKENS),
            "seed": info.pop("seed", None),
            "external_answerer": info.pop("external_answerer", None),
            "reward_judge": info.pop("reward_judge", None),
            "w_probe": info.pop("w_probe", None),
            "ingestion_chunk_size": info.pop("ingestion_chunk_size", None),
            "exclude_categories": info.pop("exclude_categories", None),
            "max_event_steps": info.pop("max_event_steps", _DEFAULT_MAX_EVENT_STEPS),
            "max_consecutive_invalid_actions": info.pop(
                "max_consecutive_invalid_actions", _DEFAULT_MAX_CONSECUTIVE_INVALID
            ),
            "max_consecutive_duplicate_search": info.pop(
                "max_consecutive_duplicate_search", _DEFAULT_MAX_CONSECUTIVE_DUPLICATE_SEARCH
            ),
            "max_event_output_tokens": info.pop(
                "max_event_output_tokens", _DEFAULT_MAX_EVENT_OUTPUT_TOKENS
            ),
            "agentic_search_limit": info.pop("agentic_search_limit", _DEFAULT_AGENTIC_SEARCH_LIMIT),
            "agentic_query_search_limit": info.pop(
                "agentic_query_search_limit",
                _DEFAULT_AGENTIC_QUERY_SEARCH_LIMIT,
            ),
            "agentic_search_max_limit": info.pop(
                "agentic_search_max_limit",
                _DEFAULT_AGENTIC_SEARCH_MAX_LIMIT,
            ),
            "strict_agentic_protocol": info.pop("strict_agentic_protocol", True),
            "search_limit_mode": info.pop("search_limit_mode", _DEFAULT_SEARCH_LIMIT_MODE),
            "max_searches_per_event": info.pop(
                "max_searches_per_event", _DEFAULT_MAX_SEARCHES_PER_EVENT
            ),
            "recent_dialogue_mode": info.pop("recent_dialogue_mode", _DEFAULT_RECENT_DIALOGUE_MODE),
            "recent_dialogue_k": info.pop("recent_dialogue_k", _DEFAULT_RECENT_DIALOGUE_K),
            "memory_id_alias": info.pop("memory_id_alias", _DEFAULT_MEMORY_ID_ALIAS),
            "event_prompts": info.pop("event_prompts", None),
            "search_render": info.pop("search_render", _DEFAULT_SEARCH_RENDER),
            "stash_raw_retrieval": info.pop("stash_raw_retrieval", False),
            "reanswer_localize": info.pop("reanswer_localize", False),
            "query_reanswer_gate": info.pop("query_reanswer_gate", False),
            "reanswer_include_superseded": info.pop("reanswer_include_superseded", False),
            "superseded_keep_n": info.pop("superseded_keep_n", _DEFAULT_SUPERSEDED_KEEP_N),
        }
        for k in ("prompt", "reward_model", "extra_info", "ingestion_harness"):
            info.pop(k, None)
        return AgenticMemoryEnv(task=info, **cfg)

    def reset(self, task: dict | None = None, **_kwargs) -> tuple[dict, dict]:
        if self.mem0_service is not None:
            # Safe in a Ray rollout actor: this only attaches named handles
            # created by the training driver; it never starts subprocesses.
            Mem0Factory.attach_ray_service(self.mem0_service)
        if not Mem0Factory.is_configured():
            mc = self.mem0_config or {}
            yaml_path = self.task.get("mem0_yaml_path") or mc.get("yaml_path") or mc.get("config_path")
            use_mock = bool(mc.get("use_mock", False))
            if use_mock or yaml_path:
                from ..utils.mem0_config import configure_mem0

                # overrides: dotted-key patches (e.g. vector_store.config.host)
                # threaded from the driver so this in-worker reconfigure hits the
                # SAME backend the driver configured, not the un-patched yaml.
                configure_mem0(
                    use_mock=use_mock,
                    config_yaml_path=yaml_path,
                    overrides=mc.get("overrides") or None,
                )
        if task is not None:
            self.task = dict(task)
        # Leak probe (opt-in via RL4MEM_MEM_PROBE): if run_id is still set here, the
        # PREVIOUS episode on this env object never ran _on_episode_end → its mem0
        # instance is still in Mem0Factory._instances (a per-episode host-RAM leak).
        # Prints live instance count + host RSS so a monotonic climb is visible in
        # the actor stdout. Diagnostic only — does NOT change behavior.
        if os.environ.get("RL4MEM_MEM_PROBE", "").lower() in ("1", "true", "yes"):
            import resource

            stale = self.run_id
            rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
            print(
                f"[mem-probe] reset pid={os.getpid()} "
                f"live_mem0={len(Mem0Factory.active_run_ids())} "
                f"host_rss_max={rss_mb}MB "
                f"stale_run_id={'YES(' + str(stale) + ')' if stale else 'no'}",
                flush=True,
            )
        self.run_id = (
            f"ep_{datetime.datetime.now().strftime('%y%m%d_%H%M%S')}_"
            f"{uuid.uuid4().hex[:12]}"
        )
        self.phase = "agentic"
        self.event_type = "ingest"
        self.step_count = 0
        self.qa_index = 0
        self.qa_answers = []
        self.sampled_qa = self._sample_qa(self._task_qa_pairs())
        self._retrieved_memories = []
        self._pending_facts = []
        self._chunk_retrieved = []
        self._pending_qa_queries = []
        # Per-QA retrieval evidence, stashed at each query-event finish BEFORE the
        # per-QA reset wipes _retrieved_memories. Parallel to qa_answers /
        # sampled_qa (one entry per query event, including excluded-category QAs
        # in eval where the env keeps all QAs). build_eval_records joins these by
        # index against per_qa_f1 — keep them full-length, never shorten.
        self._qa_evidence: list[list[dict]] = []
        # Opt-in uncompacted twin of _qa_evidence; kept positionally aligned.
        self._qa_evidence_raw: list[list[dict]] = []
        self._qa_search_queries: list[list[str]] = []
        self._qa_search_top_k: list[list[int]] = []
        # Reward-side graded-judge outcome A(q), one entry per query event,
        # positionally parallel to qa_answers / sampled_qa (like the evidence
        # lists above). 1.0 / 0.0 when the judge ran, None when no judge is wired
        # or the QA's category is excluded (unscorable). Never shortened.
        self._qa_A: list[float | None] = []
        # Answer-wrong localization (reanswer_localize). One entry per query event,
        # positionally parallel to _qa_A: for A=0-and-evidence-resolvable QAs, the
        # verdict from re-answering over the evidence-indexed memory set. 1.0 /
        # 0.0 = re-answer correct / still-wrong; None = not measured (switch OFF, no
        # judge, excluded category, no resolvable gold). Never shortened; mirror of
        # _qa_A's None discipline (unmeasured ≠ 0).
        self._qa_reanswer: list[float | None] = []
        self._store_memory_snapshot = None
        self._store_snapshot_failed = False
        # Retrieval-side credit provenance (B2 / Phase B R probe), one entry per
        # query event, positionally parallel to qa_answers / sampled_qa. Each
        # entry is the sorted set of ingest chunk_idx the QA's retrieval surfaced,
        # recovered by joining retrieved memory ids → write-time chunk_idx via a
        # live-store get_all snapshot. Never shortened. Carried but unused by the
        # shipped baseline strategies (Phase C consumes it for R recall).
        self._qa_retrieved_chunks: list[list[int]] = []
        # Strict-W write-fidelity outcome W(q) (Phase D / B3), one entry per query
        # event, positionally parallel to qa_answers / sampled_qa. 1.0 / 0.0 when
        # the W probe ran (store holds a faithful memory for q's gold answer / it
        # does not), None when no probe is wired, the category is excluded, there
        # is no gold answer, or the probe fail-softed on a backend hiccup. Never
        # shortened. Carried but unused by the shipped baseline strategies (Phase E
        # consumes it for write-loop attribution; None means "unmeasured" → EXCLUDE,
        # never fold in as 0 — see WProbe docstring).
        self._qa_W: list[float | None] = []
        # Lazily-built {memory_id: chunk_idx} map of the whole live store, used by
        # the R probe to join a retrieved id to its owning ingest chunk. The store
        # is frozen once ingest ends (query events are search-only), so this is
        # built once on the first query-event stash and reused. Reset per episode.
        self._store_chunk_index_map: dict[str, int] | None = None
        # Lazily-built {chunk: set(memory_id)} inverted lineage index (see
        # _live_store_lineage_index). Built once on the first re-answer query,
        # reused for every QA in the episode (the store is frozen after ingest).
        self._store_lineage_index: dict[int, set[str]] | None = None
        self._store_memory_snapshot: dict[str, Any] | None = None
        self._store_snapshot_failed = False
        # Search queries / effective top_k issued during the CURRENT query event.
        self._cur_qa_queries: list[str] = []
        self._cur_qa_top_k: list[int] = []
        self._pending_complete_ingestion = False
        self._pending_answer = None
        self._reset_event_state()
        self._agentic_stats = self._new_agentic_stats()
        self._episode_wall_start = time.monotonic()
        # Episode-local alias tables: cleared per episode so aliases never leak
        # across run_ids (each episode's store is its own).
        self._alias_to_uuid = {}
        self._uuid_to_alias = {}
        self._alias_seq = 0

        conv_in = self.task.get("conversation", [])
        if self.conv_truncate_tokens is not None and self.conv_truncate_tokens > 0:
            conv = truncate_conversation(conv_in, self.conv_truncate_tokens)
        else:
            conv = list(conv_in)
        self._chunks = self._build_chunks(conv)
        self._total_chunks = len(self._chunks)
        self._chunk_idx = 0

        # Write-side credit provenance: map each sampled QA's evidence turns back
        # to the ingest chunk that wrote them (ground-truth "which ingest event
        # owns this answer"). Index-aligned with sampled_qa / qa_answers, so it
        # rides the same per_qa_* channel to the reward fn. Built off the FINAL
        # chunk list (post-truncation) so it reflects what the agent actually saw.
        dia_to_chunk = build_dia_to_chunk_index(self._chunks)
        self._qa_evidence_chunks: list[list[int]] = [
            evidence_owning_chunks(qa.get("evidence"), dia_to_chunk)
            for qa in self.sampled_qa
        ]

        if self._total_chunks <= 0 and self.sampled_qa:
            self.event_type = "query"
            obs = self._event_obs()
        elif self._total_chunks <= 0:
            rid = self.run_id
            obs, _, _, info = self._finish(reason="no_qa")
            info.update({
                "run_id": rid,
                "conversation_id": str(self.task.get("conversation_id", "")),
                "num_qa": 0,
                "num_chunks": 0,
            })
            return obs, info
        else:
            self.event_type = "ingest"
            obs = self._event_obs()
        progress.task_started(
            self.run_id,
            self._total_chunks + len(self.sampled_qa),
            str(self.task.get("conversation_id", "")),
        )
        phase, global_step = self._phase_and_step()
        return obs, {
            "run_id": self.run_id,
            "conversation_id": str(self.task.get("conversation_id", "")),
            "num_qa": len(self.sampled_qa),
            "num_chunks": self._total_chunks,
            "phase": phase,
            "global_step": global_step,
            "event_step_count": int(self.event_step_count),
        }

    def step(self, action) -> tuple[dict, float, bool, dict]:
        if hasattr(action, "action"):
            action = action.action

        # Flush any latency accumulated since the previous step (the workflow
        # injects policy_gen timing just before this call) so even an
        # exception/aborted episode contributes its budget.
        self._accumulate_latency(self._pending_latency)
        self._pending_latency = {}
        self._pending_latency_n = {}

        self.step_count += 1
        self.event_step_count += 1
        # Snapshot which event THIS step acts in, BEFORE any tool execution can
        # advance the event (e.g. finish_event increments qa_index). Every return
        # path is tagged with this snapshot, so a step is credited to the event it
        # acted in, not the one it advanced into (fixes the finish_event off-by-one).
        self._cur_event_type = self.event_type
        self._cur_event_index = self.qa_index if self.event_type == "query" else self._chunk_idx
        tool_calls = self._normalize_action(action)

        # Track consecutive parse failures (empty / raw-text / the rllm `finish`
        # fallback). At temperature=0 the policy repeats the same malformed call,
        # so _finalize_step force-advances the event once the streak hits the cap
        # instead of spinning until max_event_steps. A legal tool name (even if
        # it later errors) resets the streak.
        if self._is_invalid_action(tool_calls):
            self._consecutive_invalid_actions += 1
            self._cur_step_format = -1
            self._agentic_stats["agentic_invalid_action_steps"] += 1
        else:
            self._consecutive_invalid_actions = 0
            self._cur_step_format = 1

        if not tool_calls:
            return self._finalize_step((
                {"tool_outputs": {"0:empty": _INVALID_ACTION_HINT}},
                0.0,
                False,
                {"event": "empty_action"},
            ))

        if self._first_tool(tool_calls, FinishEventTool.NAME) is not None:
            non_finish = [tc for tc in tool_calls if self._tc_name(tc) != FinishEventTool.NAME]
            if non_finish:
                # ABSORB, don't reject. The non-finish calls go through the
                # normal dispatcher (each still walks the write gate / search
                # budget / duplicate guard / event allowlist); the finish call
                # itself is swallowed by the FinishEventTool branch inside
                # _execute_agentic_tools with _FINISH_ABSORBED_HINT. Passing the
                # FULL tool_calls (not non_finish) keeps output keys aligned
                # with the model's actual call positions.
                #
                # The event deliberately does NOT advance:
                # _execute_agentic_tools snapshots observed_retrieval_at_start
                # BEFORE its loop, so in a [memory_search, create_memory,
                # finish_event] bundle the search runs but the write is still
                # rejected by the strict gate — honoring the finish here would
                # advance the event having written nothing. Silent data loss is
                # strictly worse than one extra step.
                self._agentic_stats["agentic_finish_bundled_turns"] += 1
                obs, reward, done, info = self._execute_agentic_tools(tool_calls)
                if isinstance(info, dict):
                    info = {**info, "event": "finish_event_bundled_absorbed"}
                return self._finalize_step((obs, reward, done, info))
            # A voluntary finish_event that the strict guard rejects (query
            # event, zero retrieval) returns done=False WITHOUT advancing, and
            # this branch returns before _finalize_step — so without the step
            # timeout below, a policy that only ever emits finish_event would
            # spin until the global max_steps / context limit. Route the result
            # through _maybe_timeout_event so repeated rejected finishes still
            # force-advance at max_event_steps. It no-ops on a successful finish
            # (that path reset event_step_count to 0 via _reset_event_state).
            return self._tag_step_info(
                self._maybe_truncate_after_action(
                    self._maybe_timeout_event(self._finish_current_event())
                )
            )

        result = self._execute_agentic_tools(tool_calls)
        return self._finalize_step(result)

    def _finalize_step(self, result: tuple[dict, float, bool, dict]) -> tuple[dict, float, bool, dict]:
        """Apply the stall guards, the event-step timeout, then truncation.

        Order: parse-failure stall → duplicate-search stall → output-token
        budget → step-count timeout → truncation. Each guard no-ops once the
        event has advanced (its counters are reset by _reset_event_state), so at
        most one force-advance fires per step.
        """
        result = self._maybe_stop_on_repeated_invalid(result)
        result = self._maybe_stop_on_repeated_duplicate_search(result)
        result = self._maybe_stop_on_event_output_budget(result)
        result = self._maybe_timeout_event(result)
        return self._tag_step_info(self._maybe_truncate_after_action(result))

    def _phase_and_step(self) -> tuple[str, int]:
        """(phase, global_step) for diagnostics (truncation dump bucketing).

        Reads the RL trainer seam fields the resample_patch stamps onto the task:
        a validation row carries ``_rl_validate`` (+ ``_rl_validate_step`` = the
        training step it ran at); a training row carries ``_rl_resample_key`` (=
        global_steps). Absent both (eval / non-RL / no seam) → ("train", -1),
        which is harmless: the dump just lands in an unkeyed bucket. Never affects
        the QA draw — this only reads what the seam already wrote.
        """
        if self.task.get("_rl_validate"):
            return "val", int(self.task.get("_rl_validate_step", -1))
        key = self.task.get("_rl_resample_key")
        return "train", (int(key) if key is not None else -1)

    def _tag_step_info(self, result: tuple[dict, float, bool, dict]) -> tuple[dict, float, bool, dict]:
        """Stamp the per-step event tag onto info, on EVERY step() return path.

        Uses the snapshot taken at step() entry (``_cur_event_type`` /
        ``_cur_event_index`` / ``_cur_step_format``), so it is correct even when the
        step advanced the event. Applied as the OUTERMOST op so it survives info
        replacement by ``_maybe_truncate_after_action`` / ``_finish``. Consumed by
        the credit-assignment seam to build each step's event key (q{idx}/i{idx})
        the per-step format signal (``step_format`` ±1 on every real step row).

        Also stamps diagnostic-only fields the truncation probe reads
        (``phase`` / ``global_step`` / ``event_step_count``); these never enter
        credit assignment or spec_hash.
        """
        obs, reward, done, info = result
        if isinstance(info, dict):
            phase, global_step = self._phase_and_step()
            tagged = {
                **info,
                "event_type": self._cur_event_type,
                "event_index": int(self._cur_event_index),
                "step_format": int(self._cur_step_format),
                "phase": phase,
                "global_step": global_step,
            }
            # Preserve an explicitly-set event_step_count: the timeout path
            # (_maybe_timeout_event) reports the PRE-advance count on purpose, and
            # by the time this outermost tag runs the event has advanced and
            # _reset_event_state zeroed the live counter. Only fill from the live
            # counter on the normal per-step paths (where it isn't set).
            tagged.setdefault("event_step_count", int(self.event_step_count))
            info = tagged
        return obs, reward, done, info

    def _is_invalid_action(self, tool_calls: list[dict]) -> bool:
        """True when this step produced no executable tool call.

        Covers the three parse-failure shapes the stall guard counts: an empty
        action, the rllm ToolAgent ``finish`` fallback (tool_agent.py:132-144 —
        agentic has no legal ``finish`` tool, so it only appears on a parse
        failure), and raw-text wraps. A legal tool name counts as valid even if
        its execution later errors: that is a real intent (handled by the write
        gate / max_event_steps), not a malformed-call loop.
        """
        if not tool_calls:
            return True
        legal = _AGENTIC_EXECUTABLE_TOOLS | {
            FinishEventTool.NAME,
            ReadRecentDialogueTool.NAME,
        }
        return all(self._tc_name(tc) not in legal for tc in tool_calls)

    def _maybe_stop_on_repeated_invalid(
        self, result: tuple[dict, float, bool, dict]
    ) -> tuple[dict, float, bool, dict]:
        """Force the current event to advance after too many invalid actions.

        Reuses the same event-finish path as the step timeout so a stalled
        ingest skips (no memory written) and a stalled query hands whatever was
        retrieved (often nothing) to the answerer. The event-advance helpers
        reset the counter, mirroring event_step_count.
        """
        obs, reward, done, info = result
        if (
            done
            or self.max_consecutive_invalid_actions <= 0
            or self._consecutive_invalid_actions < self.max_consecutive_invalid_actions
        ):
            return result
        stalled_event = self.event_type
        stalled_count = self._consecutive_invalid_actions
        if stalled_event == "ingest":
            advance = self._finish_ingest_event
        elif stalled_event == "query":
            advance = self._timeout_query_event
        else:
            return result
        # Count BEFORE advancing: a last-event advance reaches _finish, which
        # flattens _agentic_stats onto the terminal info immediately.
        self._agentic_stats["agentic_forced_advance_invalid"] += 1
        advanced = advance()
        next_obs, next_reward, next_done, next_info = advanced
        next_info = dict(next_info)
        next_info.update({
            "forced_advance_on_invalid": True,
            "stalled_event_type": stalled_event,
            "invalid_action_count": stalled_count,
        })
        return next_obs, next_reward, next_done, next_info

    def _force_advance_current_event(
        self,
        result: tuple[dict, float, bool, dict],
        info_updates: dict,
        counter_key: str | None = None,
    ) -> tuple[dict, float, bool, dict]:
        """Advance past the current event via the timeout path, tagging info.

        Shared by the duplicate-search and output-budget guards. Mirrors
        _maybe_stop_on_repeated_invalid: a stalled ingest skips (no write), a
        stalled query hands whatever was retrieved to the answerer. Returns the
        original result unchanged for an unknown event_type. ``counter_key``
        names the _agentic_stats guard counter to bump — incremented BEFORE the
        advance, because a last-event advance reaches _finish, which flattens
        the stats onto the terminal info immediately.
        """
        if self.event_type == "ingest":
            advance = self._finish_ingest_event
        elif self.event_type == "query":
            advance = self._timeout_query_event
        else:
            return result
        if counter_key:
            self._agentic_stats[counter_key] += 1
        advanced = advance()
        next_obs, next_reward, next_done, next_info = advanced
        next_info = dict(next_info)
        next_info.update(info_updates)
        return next_obs, next_reward, next_done, next_info

    def _maybe_stop_on_repeated_duplicate_search(
        self, result: tuple[dict, float, bool, dict]
    ) -> tuple[dict, float, bool, dict]:
        """Force the event to advance after too many CONSECUTIVE duplicate searches.

        A repeat is already short-circuited in _execute_agentic_tools (no mem0
        hit, no prompt growth), but at temperature=0 a base policy can keep
        emitting it forever; this ends the event instead of spinning all the way
        to max_event_steps.
        """
        _obs, _reward, done, _info = result
        if (
            done
            or self.max_consecutive_duplicate_search <= 0
            or self._consecutive_duplicate_search < self.max_consecutive_duplicate_search
        ):
            return result
        return self._force_advance_current_event(
            result,
            {
                "forced_advance_on_duplicate_search": True,
                "stalled_event_type": self.event_type,
                "duplicate_search_count": self._consecutive_duplicate_search,
            },
            counter_key="agentic_forced_advance_duplicate_search",
        )

    def _maybe_stop_on_event_output_budget(
        self, result: tuple[dict, float, bool, dict]
    ) -> tuple[dict, float, bool, dict]:
        """Force the event to finish before its cumulative tool output would
        blow the prompt budget and let the engine hard-break the trajectory.

        The env cannot measure the agent's full prompt, so it bounds the growth
        term it owns — the running estimate of tool-output tokens emitted within
        this event. A conservative budget (derived by run_eval from
        max_prompt_length) guarantees the event ends before PROMPT_TRUNCATION.
        """
        _obs, _reward, done, _info = result
        if (
            done
            or self.max_event_output_tokens <= 0
            or self._event_output_tokens_est < self.max_event_output_tokens
        ):
            return result
        return self._force_advance_current_event(
            result,
            {
                "event_output_budget_exceeded": True,
                "stalled_event_type": self.event_type,
                "event_output_tokens_est": self._event_output_tokens_est,
            },
            counter_key="agentic_event_output_budget_trips",
        )

    def _event_obs(self) -> dict:
        if self.event_type == "ingest":
            convo_txt = format_conversation(self._chunks[self._chunk_idx])
            if self.recent_dialogue_mode == "window":
                recent = self._recent_dialogue_turns(self.recent_dialogue_k)
                if recent:
                    return {"question": self.event_prompts.ingest_window.format(
                        convo=convo_txt,
                        recent=format_recent_dialogue(recent),
                        search_limit=self.agentic_search_limit,
                    )}
                # No preceding same-session turns (session start): fall through to
                # the plain template so we never emit an empty RECENT block.
            elif self.recent_dialogue_mode == "tool":
                return {"question": self.event_prompts.ingest_tool.format(
                    convo=convo_txt,
                    search_limit=self.agentic_search_limit,
                )}
            return {"question": self.event_prompts.ingest_off.format(
                convo=convo_txt,
                search_limit=self.agentic_search_limit,
            )}
        if self.event_type == "query":
            qa = self.sampled_qa[self.qa_index]
            reference_date = str(
                qa.get("reference_date")
                or self.task.get("reference_date")
                or ""
            )
            return {"question": self.event_prompts.query.format(
                question=qa["question"],
                reference_date=reference_date or "(none provided)",
                search_limit=self.agentic_query_search_limit,
            )}
        raise RuntimeError(f"unknown event_type {self.event_type!r}")

    @staticmethod
    def _chunk_session_key(chunk: list[dict]) -> Any:
        """Identify which session a chunk belongs to.

        Chunks never cross session boundaries (see MemoryEnv._build_chunks), so
        the first non-system turn's session_id (falling back to its date) is a
        stable key. Returns None when the chunk has no identifiable session, in
        which case it is treated as its own session (no window is shared).
        """
        for t in chunk:
            if not isinstance(t, dict) or t.get("role") == "system":
                continue
            sid = t.get("session_id")
            if sid is not None:
                return ("sid", sid)
            date = str(t.get("date", "")).strip()
            if date:
                return ("date", date)
            return None
        return None

    def _recent_dialogue_turns(self, k: int) -> list[dict]:
        """Return up to k preceding turns from the current chunk's session.

        Walks backward over earlier chunks while they share the current chunk's
        session key, flattens their non-system turns in original order, and
        returns the last k. Empty at a session's first chunk — there is nothing
        earlier in the same session to show.
        """
        if k <= 0 or not (0 <= self._chunk_idx < len(self._chunks)):
            return []
        cur_key = self._chunk_session_key(self._chunks[self._chunk_idx])
        if cur_key is None:
            return []
        preceding: list[dict] = []
        for idx in range(self._chunk_idx - 1, -1, -1):
            if self._chunk_session_key(self._chunks[idx]) != cur_key:
                break
            preceding.append(self._chunks[idx])
        preceding.reverse()
        turns: list[dict] = [
            t
            for chunk in preceding
            for t in chunk
            if isinstance(t, dict) and t.get("role") != "system"
        ]
        return turns[-k:]

    def _serve_read_recent_dialogue(self, args: dict, event_type: str) -> str:
        """Serve the read_recent_dialogue tool directly from env-held turns."""
        if self.recent_dialogue_mode != "tool":
            return "error: read_recent_dialogue is not enabled for this run"
        if event_type != "ingest":
            return "error: read_recent_dialogue is only available during ingest events"
        raw = args.get("num_turns")
        if raw is None:
            num_turns = self.recent_dialogue_k
        else:
            try:
                num_turns = int(raw)
            except (TypeError, ValueError):
                num_turns = self.recent_dialogue_k
        num_turns = max(1, min(num_turns, _RECENT_DIALOGUE_TOOL_MAX_TURNS))
        turns = self._recent_dialogue_turns(num_turns)
        self._agentic_stats["agentic_read_recent_dialogue_calls"] += 1
        if not turns:
            return "no earlier turns in this session; the current messages start the session"
        return format_recent_dialogue(turns)

    def _finish_current_event(self) -> tuple[dict, float, bool, dict]:
        if self.event_type == "ingest":
            return self._finish_ingest_event()
        if self.event_type == "query":
            return self._finish_query_event()
        return (
            {"tool_outputs": {"0:finish_event": f"error: unknown event_type {self.event_type!r}"}},
            0.0,
            False,
            {"event": "finish_event_error"},
        )

    def _finish_ingest_event(self) -> tuple[dict, float, bool, dict]:
        self._chunk_idx += 1
        progress.task_progress(self.run_id, self._chunk_idx + self.qa_index)
        self._retrieved_memories = []
        self._pending_answer = None
        self._reset_event_state()
        if self._chunk_idx < self._total_chunks:
            self.event_type = "ingest"
            return self._event_obs(), 0.0, False, {
                "event": "next_ingest_event",
                "chunk_idx": self._chunk_idx,
                "total_chunks": self._total_chunks,
            }
        if not self.sampled_qa:
            return self._finish(reason="no_qa")
        self.event_type = "query"
        return self._event_obs(), 0.0, False, {"event": "query_event_start"}

    def _maybe_dump_query_event(self) -> None:
        """Debug dump of one query event's trajectory, gated on RL4MEM_DUMP_QUERY.

        Default OFF (no-op). When the env var is truthy, prints — right at the
        moment a query event finishes, so it interleaves with the live training
        rollout log — everything needed to diagnose a low-reward query: the
        question, the agent's memory_search queries this event, the retrieved
        memories (id + text snippet + score) handed to the answerer, the
        synthesized answer, the gold answer(s), and a best-effort per-QA F1 (the
        same scorer the reward uses; computed here for immediate visibility even
        though the episode reward is only finalized at _finish). Print, not logger:
        ray forwards worker stdout to the driver log, where logger.info is swallowed.
        """
        if os.environ.get("RL4MEM_DUMP_QUERY", "").lower() not in ("1", "true", "yes"):
            return
        try:
            qa = self.sampled_qa[self.qa_index]
            question = str(qa.get("question", ""))
            gold = qa.get("answer", [])
            gold_list = gold if isinstance(gold, list) else [gold]
            answer = self.qa_answers[-1] if self.qa_answers else ""
            queries = list(self._cur_qa_queries)
            from ..utils.metrics import best_score, extract_answer, f1_score

            f1 = best_score(extract_answer(str(answer)), [str(g) for g in gold_list], scorer=f1_score)
            lines = [
                f"[query-dump] run={self.run_id} qa#{self.qa_index} f1={f1:.3f}",
                f"  Q: {question}",
                f"  search_queries ({len(queries)}): {queries}",
                f"  retrieved ({len(self._retrieved_memories)}):",
            ]
            for m in self._retrieved_memories:
                if isinstance(m, dict):
                    mid = str(m.get("id", ""))[:8]
                    txt = str(m.get("memory", m.get("text", "")))
                    score = m.get("score")
                    txt = (txt[:160] + "…") if len(txt) > 160 else txt
                    lines.append(f"    - [{mid}] (score={score}) {txt}")
                else:
                    lines.append(f"    - {str(m)[:160]}")
            lines.append(f"  ANSWER: {str(answer)[:400]}")
            lines.append(f"  GOLD:   {gold_list}")
            print("\n".join(lines), flush=True)
        except Exception as exc:  # noqa: BLE001 — a debug dump must never break rollout
            print(f"[query-dump] failed: {exc}", flush=True)

    def _finish_query_event(self, *, forced: bool = False) -> tuple[dict, float, bool, dict]:
        # `forced=True` is the stall/timeout path (_timeout_query_event): the
        # agent is being kicked off a stuck event, so the strict
        # "search-before-finish" guard below MUST be bypassed or the event can
        # never advance. A voluntary finish_event (forced=False) keeps the guard
        # so the policy is still coerced into retrieving first. When forced with
        # zero retrieval, _retrieved_memories is [] and the answerer synthesizes
        # from empty evidence (already a supported path, see
        # external_answerer.py "(No relevant memories found)").
        if self.external_answerer is not None:
            if not forced and self.strict_agentic_protocol and not self._event_observed_retrieval:
                return (
                    {"tool_outputs": {
                        "0:finish_event": (
                            "error: retrieve memory_search results before finish_event"
                        )
                    }},
                    0.0,
                    False,
                    {"event": "finish_event_requires_retrieval"},
                )
            qa = self.sampled_qa[self.qa_index]
            reference_date = str(
                qa.get("reference_date")
                or self.task.get("reference_date")
                or ""
            )
            _ans_start = time.monotonic()
            answer = self.external_answerer.synthesize(
                qa["question"],
                list(self._retrieved_memories),
                reference_date=reference_date,
            )
            self._note_latency("answerer", time.monotonic() - _ans_start)
            self.qa_answers.append(str(answer))
        else:
            if self._pending_answer is None:
                return (
                    {"tool_outputs": {
                        "0:finish_event": "error: answer_query must be called before finish_event in self-answer mode"
                    }},
                    0.0,
                    False,
                    {"event": "finish_event_requires_answer"},
                )
            self.qa_answers.append(self._pending_answer)

        self._stash_qa_evidence()
        self.qa_index += 1
        progress.task_progress(self.run_id, self._chunk_idx + self.qa_index)
        self._pending_answer = None
        self._retrieved_memories = []
        self._pending_qa_queries = []
        self._reset_event_state()
        if self.qa_index >= len(self.sampled_qa):
            return self._finish(reason="all_qa_answered")
        self.event_type = "query"
        return self._event_obs(), 0.0, False, {"event": "query_event_advance"}

    def _maybe_timeout_event(self, result: tuple[dict, float, bool, dict]) -> tuple[dict, float, bool, dict]:
        obs, reward, done, info = result
        if done or self.max_event_steps <= 0 or self.event_step_count < self.max_event_steps:
            return result
        timed_out_event = self.event_type
        timed_out_steps = self.event_step_count
        if timed_out_event == "ingest":
            advance = self._finish_ingest_event
        elif timed_out_event == "query":
            advance = self._timeout_query_event
        else:
            return result
        # Count BEFORE advancing — same terminal-flatten ordering constraint as
        # the stall guards above.
        self._agentic_stats["agentic_event_timeouts"] += 1
        next_obs, next_reward, next_done, next_info = advance()
        next_info = dict(next_info)
        next_info.update({
            "event_truncated": True,
            "truncated_event_type": timed_out_event,
            "event_step_count": timed_out_steps,
            "last_event": info.get("event") if isinstance(info, dict) else None,
        })
        return next_obs, next_reward, next_done, next_info

    def _timeout_query_event(self) -> tuple[dict, float, bool, dict]:
        if self.external_answerer is not None:
            # Forced advance: bypass the strict search-before-finish guard so a
            # query event that never produced a parseable memory_search (e.g. a
            # base policy whose tool-call format is broken) still advances
            # instead of spinning until the prompt blows the context window.
            return self._finish_query_event(forced=True)
        self.qa_answers.append(self._pending_answer or "")
        self._stash_qa_evidence()
        self.qa_index += 1
        progress.task_progress(self.run_id, self._chunk_idx + self.qa_index)
        self._pending_answer = None
        self._retrieved_memories = []
        self._pending_qa_queries = []
        self._reset_event_state()
        if self.qa_index >= len(self.sampled_qa):
            return self._finish(reason="all_qa_answered")
        self.event_type = "query"
        return self._event_obs(), 0.0, False, {"event": "query_event_timeout_advance"}

    def _execute_agentic_tools(self, tool_calls: list[dict]) -> tuple[dict, float, bool, dict]:
        outputs: dict[str, str] = {}
        saw_answer = False
        event_type_at_start = self.event_type
        observed_retrieval_at_start = self._event_observed_retrieval
        counted_direct_write = False
        counted_answer_without_retrieval = False
        saw_successful_retrieval = False
        dup_count = 0
        memory_metadata = self._current_chunk_metadata() if event_type_at_start == "ingest" else {}
        for i, tc in enumerate(tool_calls):
            name = self._tc_name(tc)
            args = parse_tool_arguments(self._tc_args(tc))
            if name == "memory_search":
                args = self._with_memory_search_limit(args, event_type_at_start)
                if (
                    self.max_searches_per_event > 0
                    and self._event_search_count >= self.max_searches_per_event
                ):
                    # Budget exhausted: short-circuit (no mem0 hit, no signature
                    # recorded, no qa-query diagnostic — mirrors the duplicate
                    # guard). NOT a forced advance: the agent keeps its steps to
                    # write / answer from what it already retrieved.
                    outputs[f"{i}:{name}"] = _SEARCH_BUDGET_EXHAUSTED_HINT
                    self._agentic_stats["agentic_search_budget_blocked_calls"] += 1
                    continue
                if self.max_consecutive_duplicate_search > 0:
                    sig = self._search_signature(args)
                    if sig in self._event_search_signatures:
                        # Identical (normalized query + effective limit) already
                        # issued this event: short-circuit so the prompt stops
                        # growing, and count toward the duplicate-stall guard.
                        outputs[f"{i}:{name}"] = _DUPLICATE_SEARCH_HINT
                        dup_count += 1
                        continue
                    self._event_search_signatures.add(sig)
                self._event_search_count += 1
                if event_type_at_start == "query":
                    # Record the query string + effective top_k for per-QA
                    # retrieval diagnostics (build_eval_records). Capture intent
                    # even if the search later errors — useful to see what the
                    # policy asked for. Only NON-duplicate searches are recorded
                    # so the per-QA retrieval picture isn't inflated by repeats.
                    self._cur_qa_queries.append(str(args.get("query", "")))
                    self._cur_qa_top_k.append(int(args.get("limit", 0) or 0))
            elif name in _ALIAS_ARG_TOOLS:
                # Model sees aliases (m1, m2, ...) in search/get results; map the
                # alias back to the real UUID before the tool touches mem0. No-op
                # when alias mode is off or the value isn't a known alias.
                args = self._resolve_memory_id_arg(args)
            if name == _RAW_TEXT_TOOL:
                outputs[f"{i}:{name}"] = _INVALID_ACTION_HINT
                continue
            if name == FinishEventTool.NAME:
                # Absorbed, not executed. Reached only from the bundled-finish
                # path in step() — a SOLO finish is routed to
                # _finish_current_event before this dispatcher runs.
                # FinishEventTool.forward is a pure status echo; every real
                # event-advance side effect lives in _finish_{ingest,query}_
                # event, so skipping it undoes nothing.
                outputs[f"{i}:{name}"] = _FINISH_ABSORBED_HINT
                continue
            if name == ReadRecentDialogueTool.NAME:
                # Env-served, read-only. Only meaningful during ingest, and
                # deliberately does NOT count as retrieval evidence for the write
                # gate (dialogue is not memory). Available only in "tool" mode.
                outputs[f"{i}:{name}"] = self._serve_read_recent_dialogue(
                    args, event_type_at_start
                )
                continue
            if name not in _AGENTIC_EXECUTABLE_TOOLS:
                # `finish` is rllm ToolAgent's parse-failure fallback name
                # (tool_agent.py:138); agentic has no such tool, so it only
                # appears on a malformed tool call. Surface the real cause and
                # wire format instead of a misleading "not available".
                if name == "finish":
                    outputs[f"{i}:{name}"] = _INVALID_ACTION_HINT
                else:
                    outputs[f"{i}:{name or 'unknown'}"] = f"error: tool '{name}' is not available in agentic mode"
                continue
            allowed = _AGENTIC_ALLOWED_TOOLS_BY_EVENT.get(event_type_at_start, frozenset())
            if allowed and name not in allowed:
                # The schema advertises write tools during query events, so make
                # rejected attempts visible instead of losing them before the
                # generic tool-error counters below.
                self._agentic_stats["agentic_event_disallowed_tool_calls"] += 1
                outputs[f"{i}:{name}"] = (
                    f"error: tool '{name}' is not available during {event_type_at_start} events"
                )
                continue
            if self.external_answerer is not None and name == "answer_query":
                outputs[f"{i}:{name}"] = "error: answer_query is unavailable in external-answerer mode"
                continue
            if (
                event_type_at_start == "ingest"
                and name in _AGENTIC_WRITE_TOOLS
                and not observed_retrieval_at_start
            ):
                if not counted_direct_write:
                    self._agentic_stats[
                        "agentic_ingest_write_without_observed_retrieval_turns"
                    ] += 1
                    counted_direct_write = True
                if self.strict_agentic_protocol:
                    outputs[f"{i}:{name}"] = (
                        "error: observe memory_search results before writing memory"
                    )
                    continue
            if (
                event_type_at_start == "query"
                and name == "answer_query"
                and not observed_retrieval_at_start
            ):
                if not counted_answer_without_retrieval:
                    self._agentic_stats[
                        "agentic_query_answer_without_observed_retrieval_turns"
                    ] += 1
                    counted_answer_without_retrieval = True
                if self.strict_agentic_protocol:
                    outputs[f"{i}:{name}"] = (
                        "error: observe memory_search results before answer_query"
                    )
                    continue
            tool_cls = self.tool_map.get(name)
            if tool_cls is None:
                outputs[f"{i}:{name or 'unknown'}"] = f"error: tool '{name}' not registered"
                continue
            try:
                tool = tool_cls(name=name)
                hidden_kwargs: dict[str, Any] = {"_run_id": self.run_id}
                if name in _AGENTIC_WRITE_TOOLS and memory_metadata:
                    hidden_kwargs["_memory_metadata"] = dict(memory_metadata)
                if (
                    name == "update_memory"
                    and self.reanswer_include_superseded
                    and self.superseded_keep_n > 0
                ):
                    # Arm the backend to keep the version this update overwrites.
                    # Set even when memory_metadata is empty (chunk index out of
                    # range) — the capture is provenance-independent. The backend
                    # POPS the flag, so it never reaches the stored payload.
                    md = hidden_kwargs.setdefault("_memory_metadata", {})
                    md[_SUPERSEDED_FLAG_KEY] = self.superseded_keep_n
                _tool_start = time.monotonic()
                res = tool.forward(**args, **hidden_kwargs)
                if name == "memory_search":
                    self._note_latency("search", time.monotonic() - _tool_start)
                    self._note_mem0_subtimings(name)
                elif name in _AGENTIC_WRITE_TOOLS:
                    self._note_latency("mem0_write", time.monotonic() - _tool_start)
                    self._note_mem0_subtimings(name)
                if res.error:
                    outputs[f"{i}:{name}"] = f"error: {res.error}"
                    self._agentic_stats["agentic_tool_error_calls"] += 1
                    if _BACKEND_ERROR_SHAPE.match(res.error) and not _ID_MISS_ERROR_SHAPE.match(res.error):
                        self._agentic_stats["agentic_tool_backend_errors"] += 1
                    continue
                if name == "memory_search":
                    # Cache the RAW result dict (full UUID + full timestamp) for
                    # the external answerer, then render a compact model-facing
                    # view that aliases ids and trims timestamps.
                    self._cache_retrieved(res.output)
                    n_hits = self._result_count(res.output)
                    self._agentic_stats["agentic_search_hits_total"] += n_hits
                    if n_hits == 0:
                        self._agentic_stats["agentic_empty_search_calls"] += 1
                    outputs[f"{i}:{name}"] = self._search_renderer(
                        res.output, alias_of=self._render_alias_of()
                    )
                    saw_successful_retrieval = True
                elif name == "memory_get":
                    # Single record: same compact line so the model sees the
                    # same id space (alias) as in search results.
                    outputs[f"{i}:{name}"] = self._search_renderer(
                        {"results": [res.output]} if isinstance(res.output, dict) else res.output,
                        alias_of=self._render_alias_of(),
                    )
                elif name == "answer_query":
                    outputs[f"{i}:{name}"] = _stringify_tool_output(res.output)
                    answer = str((res.output or {}).get("answer", ""))
                    self._pending_answer = answer
                    saw_answer = True
                else:
                    outputs[f"{i}:{name}"] = _stringify_tool_output(res.output)
                if name in _AGENTIC_RETRIEVAL_TOOLS:
                    self._agentic_stats[f"agentic_{event_type_at_start}_retrieval_tool_calls"] += 1
                if event_type_at_start == "ingest" and name in _AGENTIC_WRITE_TOOLS:
                    self._agentic_stats["agentic_ingest_write_tool_calls"] += 1
                    # name ∈ {create_memory, update_memory, delete_memory} — the
                    # per-op key was pre-seeded in _new_agentic_stats, so this is
                    # a plain-dict increment (no defaultdict needed).
                    self._agentic_stats[f"agentic_ingest_{name}_tool_calls"] += 1
                if event_type_at_start == "query" and name == "answer_query":
                    self._agentic_stats["agentic_query_answer_tool_calls"] += 1
            except Exception as e:  # noqa: BLE001
                outputs[f"{i}:{name}"] = f"error: {type(e).__name__}: {e}"
                self._agentic_stats["agentic_tool_error_calls"] += 1
                self._agentic_stats["agentic_tool_backend_errors"] += 1
        if saw_successful_retrieval:
            self._event_observed_retrieval = True
            if not observed_retrieval_at_start:
                self._agentic_stats[
                    f"agentic_{event_type_at_start}_events_with_observed_retrieval"
                ] += 1
        # Duplicate-search stall streak: this step counts only if EVERY
        # dispatchable tool call in it was a short-circuited duplicate; any
        # other content resets it. An absorbed bundled finish_event is excluded
        # from the denominator — otherwise a [dup_search, finish_event] bundle
        # could never satisfy the all-duplicates condition and a policy
        # alternating it would dodge the stall guard forever.
        n_dispatchable = sum(
            1 for tc in tool_calls if self._tc_name(tc) != FinishEventTool.NAME
        )
        if dup_count and dup_count == n_dispatchable:
            self._consecutive_duplicate_search += 1
        else:
            self._consecutive_duplicate_search = 0
        # Conservative env-side estimate of tokens this step appended to the
        # prompt (the growth term the env owns). Feeds the output-budget guard.
        self._event_output_tokens_est += (
            sum(len(v) for v in outputs.values()) // _EVENT_OUTPUT_CHARS_PER_TOKEN
        )
        event = "answer_submitted" if saw_answer else "memory_op"
        return {"tool_outputs": outputs}, 0.0, False, {"event": event, "event_type": self.event_type}

    def _render_alias_of(self):
        """Return the alias-minting callable for rendering, or None when off.

        Passing None to the search renderer makes it show full UUIDs.
        """
        return self._alias_for_uuid if self.memory_id_alias else None

    def _alias_for_uuid(self, mem_uuid: str) -> str:
        """Return the episode-local alias for ``mem_uuid``, minting one if new.

        Aliases are ``m1``, ``m2``, ... assigned in first-seen order and stable
        within an episode (the same memory shows the same alias across repeated
        searches). No-op identity when ``memory_id_alias`` is off.
        """
        if not self.memory_id_alias or not mem_uuid:
            return mem_uuid
        existing = self._uuid_to_alias.get(mem_uuid)
        if existing is not None:
            return existing
        self._alias_seq += 1
        alias = f"m{self._alias_seq}"
        self._uuid_to_alias[mem_uuid] = alias
        self._alias_to_uuid[alias] = mem_uuid
        return alias

    def _resolve_memory_id_arg(self, args: dict) -> dict:
        r"""Translate an alias ``memory_id`` back to its real UUID before forward.

        Only rewrites when alias mode is on and the value is a known ``m\d+``
        alias. An unknown alias or a raw UUID is passed through untouched (the
        backend then errors naturally — we never silently retarget a write).
        """
        if not self.memory_id_alias:
            return args
        raw = args.get("memory_id")
        if not isinstance(raw, str) or not _ALIAS_RE.match(raw):
            return args
        real = self._alias_to_uuid.get(raw)
        if real is None:
            return args
        out = dict(args)
        out["memory_id"] = real
        return out

    def _memory_search_limit_for_event(self, event_type: str) -> int:
        if event_type == "query":
            return self.agentic_query_search_limit
        if event_type == "ingest":
            return self.agentic_search_limit
        return DEFAULT_MEMORY_SEARCH_LIMIT

    def _with_memory_search_limit(self, args: dict, event_type: str) -> dict:
        """Apply the event-level memory_search limit policy and hard ceiling.

        ``search_limit_mode`` decides what the event-level setting means:

        - ``"floor"`` (legacy): treat it as the minimum useful recall depth —
          weak base policies often emit ``limit=5`` because old schemas used
          that default, so a smaller explicit limit is raised to the event
          value.
        - ``"cap_only"``: respect an explicit agent limit verbatim (min 1); the
          event value fills in only when the agent omits/garbles ``limit``.
          Makes the limit argument a real, learnable action.

        Both modes bound extreme outputs at ``agentic_search_max_limit``.
        """
        out = dict(args)
        default_limit = self._memory_search_limit_for_event(event_type)
        raw_limit = out.get("limit")
        if raw_limit is None:
            requested_limit = default_limit
        else:
            try:
                if self.search_limit_mode == "cap_only":
                    requested_limit = max(int(raw_limit), 1)
                else:
                    requested_limit = max(int(raw_limit), default_limit)
            except (TypeError, ValueError):
                requested_limit = default_limit
        out["limit"] = min(requested_limit, self.agentic_search_max_limit)
        return out

    @staticmethod
    def _search_signature(args: dict) -> tuple[str, int]:
        """Normalized (query, effective_limit) identity for duplicate detection.

        ``args`` must already have passed through _with_memory_search_limit, so
        ``limit`` is the clamped effective value: two requests that differ only
        in a limit the clamp collapses to the same number return identical
        results and are therefore the same search. The query is lowercased and
        whitespace-collapsed so trivial spacing/case differences still match.
        """
        norm_query = " ".join(str(args.get("query", "")).strip().lower().split())
        try:
            limit = int(args.get("limit", 0) or 0)
        except (TypeError, ValueError):
            limit = 0
        return (norm_query, limit)

    @staticmethod
    def _new_agentic_stats() -> dict[str, int | float]:
        return {
            "agentic_ingest_retrieval_tool_calls": 0,
            "agentic_query_retrieval_tool_calls": 0,
            "agentic_ingest_events_with_observed_retrieval": 0,
            "agentic_query_events_with_observed_retrieval": 0,
            "agentic_ingest_write_tool_calls": 0,
            # Per-op split of the write bucket above (sum == write_tool_calls).
            # Lets the create:update:delete mix ride the terminal info → SwanLab
            # (judge_metrics_patch harvests these), so "shorter responses" can be
            # read as "writing concisely" vs "not writing at all". Monitoring
            # only — NOT a spec_hash field.
            "agentic_ingest_create_memory_tool_calls": 0,
            "agentic_ingest_update_memory_tool_calls": 0,
            "agentic_ingest_delete_memory_tool_calls": 0,
            "agentic_query_answer_tool_calls": 0,
            "agentic_ingest_write_without_observed_retrieval_turns": 0,
            "agentic_query_answer_without_observed_retrieval_turns": 0,
            "agentic_search_budget_blocked_calls": 0,
            "agentic_event_disallowed_tool_calls": 0,
            "agentic_finish_bundled_turns": 0,
            "agentic_read_recent_dialogue_calls": 0,
            # SwanLab gap-audit (2026-07-19) stability counters. Monitoring only
            # — NOT spec_hash fields (same status as the per-op split above).
            # Steps whose action parsed to no executable tool call (the
            # format-collapse early-warning for base-model GRPO).
            "agentic_invalid_action_steps": 0,
            # Stall-guard firings: events ended by force vs voluntary
            # finish_event ("is the agent driving the loop or being dragged").
            "agentic_forced_advance_invalid": 0,
            "agentic_forced_advance_duplicate_search": 0,
            "agentic_event_output_budget_trips": 0,
            "agentic_event_timeouts": 0,
            # Tool-LAYER errors returned to the model: ToolOutput.error or an
            # escaped forward exception. Env dispatch-gate rejections (event
            # scope / strict protocol / unknown tool) are NOT counted here —
            # they have their own counters or are protocol signals.
            # backend_errors ⊆ error_calls is the infra-alarm subset:
            # exception-shaped errors minus known agent-caused id misses
            # (hallucinated/stale memory_id → mem0 not-found ValueError, see
            # _ID_MISS_ERROR_SHAPE).
            "agentic_tool_error_calls": 0,
            "agentic_tool_backend_errors": 0,
            # Retrieval yield: searches that returned nothing, and total items
            # returned across all searches ("writing memories nobody can
            # retrieve" shows up here before it shows up in reward).
            "agentic_empty_search_calls": 0,
            "agentic_search_hits_total": 0,
            # Per-episode latency budget (diagnostic only — NOT spec_hash, never
            # read by reward; always on, cost is one time.monotonic() pair per
            # timed call). env.step()/_finish() flush the pending per-call dict
            # into these accumulators. Units: wall-clock milliseconds. _sum = Σ
            # latency, _n = call count. Summed in the env so the _finish info
            # channel carries them to SwanLab without any cross-process queue.
            "rl4mem_latency_policy_gen_sum_ms": 0,
            "rl4mem_latency_policy_gen_n": 0,
            "rl4mem_latency_answerer_sum_ms": 0,
            "rl4mem_latency_answerer_n": 0,
            "rl4mem_latency_judge_sum_ms": 0,
            "rl4mem_latency_judge_n": 0,
            "rl4mem_latency_search_sum_ms": 0,
            "rl4mem_latency_search_n": 0,
            # mem0 write chain (create/update/delete tool.forward — each write
            # embeds the memory text through the same embedder search uses, so
            # embedder queueing shows up here too, not only under `search`).
            "rl4mem_latency_mem0_write_sum_ms": 0,
            "rl4mem_latency_mem0_write_n": 0,
            # Sub-segments (mem0_instrument thread-local channel). *_embed is
            # embedder HTTP wall (n = round-trips); mem0w_store = qdrant
            # insert + history SQLite + lemmatize; mem0w_entity = spaCy NER +
            # per-entity embed+search+upsert (its embeds ALSO count into
            # mem0w_embed — entity minus its embed share = spaCy + qdrant
            # entity ops).
            "rl4mem_latency_search_embed_sum_ms": 0,
            "rl4mem_latency_search_embed_n": 0,
            "rl4mem_latency_mem0w_embed_sum_ms": 0,
            "rl4mem_latency_mem0w_embed_n": 0,
            "rl4mem_latency_mem0w_store_sum_ms": 0,
            "rl4mem_latency_mem0w_store_n": 0,
            "rl4mem_latency_mem0w_entity_sum_ms": 0,
            "rl4mem_latency_mem0w_entity_n": 0,
            # reset→finish wall-clock of the episode. mean(episode_wall) minus
            # the sum of the timed segments = the untimed remainder (env
            # bookkeeping, mem0 reset/teardown, engine-side queueing outside
            # get_model_response); _n is 1 per episode.
            "rl4mem_latency_episode_wall_sum_ms": 0,
            "rl4mem_latency_episode_wall_n": 0,
        }

    def _note_latency(self, key: str, secs: float, n: int = 1) -> None:
        """Record timed call(s) into the pending budget (accumulating, so
        several same-kind calls between two flushes all count)."""
        self._pending_latency[key] = self._pending_latency.get(key, 0.0) + secs
        self._pending_latency_n[key] = self._pending_latency_n.get(key, 0) + n

    def _note_mem0_subtimings(self, tool_name: str) -> None:
        """Fold the thread-local mem0 sub-segments (mem0_instrument.pop) from
        the tool.forward that just ran into per-tool-type latency keys. The
        embed wrapper reports embedder HTTP wall under 'embed';
        _raw_insert brackets 'mem0_store'/'mem0_entity'."""
        sub = _mem0_subtimings_pop()
        if not sub:
            return
        prefix = "search" if tool_name == "memory_search" else "mem0w"
        for raw_key, (secs, n) in sub.items():
            key = {
                "embed": f"{prefix}_embed",
                "mem0_store": "mem0w_store",
                "mem0_entity": "mem0w_entity",
            }.get(raw_key)
            if key is not None:
                self._note_latency(key, secs, n)

    def _accumulate_latency(self, buckets: dict[str, float]) -> None:
        """Fold the pending latency dict into the episode latency budget.

        Diagnostic side-channel (always on): ``buckets`` maps keys like
        ``policy_gen`` / ``answerer`` / ``judge`` / ``search`` → wall-clock
        seconds accrued since the last flush; ``self._pending_latency_n``
        carries the matching call counts. Totals ride ``_agentic_stats`` →
        terminal info → SwanLab. Never raises on caller data, never affects
        reward or spec_hash.
        """
        if not buckets:
            return
        for key, secs in buckets.items():
            if not isinstance(secs, (int, float)) or secs < 0:
                continue
            ms = secs * 1000.0
            sum_key = f"rl4mem_latency_{key}_sum_ms"
            n_key = f"rl4mem_latency_{key}_n"
            self._agentic_stats[sum_key] = self._agentic_stats.get(sum_key, 0) + ms
            self._agentic_stats[n_key] = (
                self._agentic_stats.get(n_key, 0) + self._pending_latency_n.get(key, 1)
            )

    def _finish(self, reason: str, truncated: bool = False) -> tuple[dict, float, bool, dict]:
        # Flush any latency that landed since the last step (the final
        # query event's answerer/judge costs accrue after the last step()).
        self._note_latency("episode_wall", time.monotonic() - self._episode_wall_start)
        self._accumulate_latency(self._pending_latency)
        self._pending_latency = {}
        self._pending_latency_n = {}
        # Snapshot store size BEFORE super()._finish, which tears down the mem0
        # instance and clears run_id (memory_env._finish cleanup chokepoint).
        count = self._final_memory_count()
        obs, reward, done, info = super()._finish(reason=reason, truncated=truncated)
        stats = dict(self._agentic_stats)
        # In external-answerer mode answer_query is rejected at dispatch
        # (see the dispatch gate above), so both answer counters are
        # structurally zero — omit them so they drop out of the SwanLab mean
        # instead of flatlining (same undefined-key discipline as
        # agentic_final_memory_count below); self-answer runs still emit them.
        if self.external_answerer is not None:
            stats.pop("agentic_query_answer_tool_calls", None)
            stats.pop("agentic_query_answer_without_observed_retrieval_turns", None)
        info.update(stats)
        # Per-step credit attribution counters.  Keep the arrays in reward
        # metadata for downstream routing, but flatten compact counts onto the
        # terminal info so the rollout logger can surface them to SwanLab.  The
        # counters are intentionally absent when both switches are OFF to keep
        # baseline metric shape unchanged.
        if self.reanswer_localize or self.query_reanswer_gate:
            meta = info.get("metadata")
            if isinstance(meta, dict):
                a_values = meta.get("per_qa_A")
                r_values = meta.get("per_qa_reanswer")
                if not isinstance(a_values, (list, tuple)) or not a_values:
                    a_values = meta.get("per_qa_A_fixed")
                if not isinstance(r_values, (list, tuple)):
                    r_values = meta.get("per_qa_reanswer_fixed")
                if isinstance(a_values, (list, tuple)):
                    if not isinstance(r_values, (list, tuple)):
                        r_values = []
                    credit_metrics = {
                        "credit_step_n_questions": float(len(a_values)),
                        "credit_step_n_answer_correct": float(
                            sum(1 for a in a_values if a is not None and float(a) == 1.0)
                        ),
                        "credit_step_n_answer_wrong": float(
                            sum(1 for a in a_values if a is not None and float(a) == 0.0)
                        ),
                        "credit_step_n_reanswer_correct": float(
                            sum(
                                1
                                for i, a in enumerate(a_values)
                                if a is not None
                                and float(a) == 0.0
                                and i < len(r_values)
                                and r_values[i] is not None
                                and float(r_values[i]) == 1.0
                            )
                        ),
                        "credit_step_n_answer_unmeasured": float(
                            sum(1 for a in a_values if a is None)
                        ),
                    }
                    # Keep a copy in reward metadata for post-rollout consumers
                    # that inspect the nested channel directly.
                    meta.update(credit_metrics)
                    info.update(credit_metrics)
                    if self.query_reanswer_gate:
                        masked_r0 = 0
                        masked_none = 0
                        for i, a in enumerate(a_values):
                            if a is None or float(a) != 0.0:
                                continue
                            r = r_values[i] if i < len(r_values) else None
                            if r is None:
                                masked_none += 1
                            elif float(r) == 0.0:
                                masked_r0 += 1
                        info["credit_step_n_query_masked_r0"] = float(masked_r0)
                        info["credit_step_n_query_masked_none"] = float(masked_none)
        # Only surface a real count; a failed get_all omits the key so it drops
        # out of the SwanLab mean rather than logging a misleading 0. An empty
        # store legitimately returns 0 (episode wrote nothing) and IS recorded.
        if count is not None:
            info["agentic_final_memory_count"] = count
        return obs, reward, done, info

    @staticmethod
    def _result_count(raw: Any) -> int:
        """Number of memory dicts in a mem0 search/get_all payload (mem0 2.x
        wraps the list in ``{"results": [...]}``). Monitoring only."""
        results = raw.get("results", raw) if isinstance(raw, dict) else raw
        if not isinstance(results, list):
            return 0
        return sum(1 for item in results if isinstance(item, dict))

    def _final_memory_count(self) -> int | None:
        """Live-store size snapshot at episode end (get_all, same window as WProbe).

        Ground-truth store size — preferred over a create−delete running counter,
        which over-counts (mem0 create can dedup/merge, update leaves count
        unchanged, delete can no-op). Returns None on any failure so the metric
        drops from the mean instead of logging a spurious 0; a genuinely empty
        store returns 0. Monitoring only — never fatal, NOT a spec_hash field.
        """
        rid = self.run_id
        if rid is None:
            return None
        try:
            mem = Mem0Factory.get_or_create(rid)
            raw = mem.get_all(filters={"run_id": rid}, top_k=10_000)
            return self._result_count(raw)
        except Exception:  # noqa: BLE001 — diagnostic side-channel, never fatal
            return None

    def _extra_reward_info(self) -> dict:
        """Surface the write-count scalar the reward fn's heuristic shaping reads.

        Only the single signal it needs, not the whole _agentic_stats dict, so
        the reward fn can't accidentally couple to other agentic counters. The
        full stats still ride the terminal info via _finish above (for wandb).
        """
        out = {
            "agentic_ingest_write_tool_calls": self._agentic_stats.get(
                "agentic_ingest_write_tool_calls", 0
            ),
        }
        if self.stash_raw_retrieval:
            out["qa_retrieved_memories_raw"] = list(
                getattr(self, "_qa_evidence_raw", []) or []
            )
        return out

    def _compute_qa_A(self) -> float | None:
        """Graded-judge outcome A(q) for the QA the current query event answered.

        Called from _stash_qa_evidence (the single per-QA chokepoint, reached by
        both the voluntary and timeout finish paths) AFTER qa_answers has been
        appended and BEFORE qa_index advances — so self.sampled_qa[self.qa_index]
        is the QA just answered and self.qa_answers[-1] is its synthesized answer,
        while the mem0 store is still live (judge needs no store access today, but
        this keeps A on the same live-window discipline as the future W/R probe).

        Returns None (no score) when no judge is wired or the QA's category is in
        exclude_categories (unscorable, e.g. cat=5 adversarial) — mirrors the
        0.0/"" placeholder discipline of the sibling per-QA lists, but None marks
        "not judged" distinctly from a judged-WRONG 0.0. Judge failure raises
        (RewardJudgeError bubbles out of step() and halts the trainer) — we never
        swallow to a silent verdict that would poison advantage.
        """
        if self.reward_judge is None:
            return None
        if self.qa_index >= len(self.sampled_qa):
            return None
        qa = self.sampled_qa[self.qa_index]
        cat = qa.get("category")
        try:
            cat_int = int(cat) if cat is not None else 0
        except (TypeError, ValueError):
            cat_int = 0
        if cat_int in self.exclude_categories:
            return None
        gt = qa.get("answer", [])
        gt_list = gt if isinstance(gt, list) else [gt]
        pred = self.qa_answers[-1] if self.qa_answers else ""
        _judge_start = time.monotonic()
        verdict = self.reward_judge.judge(
            question=qa.get("question", ""),
            reference=gt_list,
            pred=str(pred),
            evidence=str(qa.get("evidence_text", "") or ""),
            category=cat_int,
        )
        self._note_latency("judge", time.monotonic() - _judge_start)
        return 1.0 if verdict else 0.0

    def _live_store_chunk_index_map(self) -> dict[str, int]:
        """Return a ``{memory_id: chunk_idx}`` map of the whole live store.

        This is the resolution for the metadata-strip pitfall (analysis §3.3):
        ``self._retrieved_memories`` are model-facing-compacted by
        ``_compact_memory_item`` (id/memory/score/updated_at only — ``chunk_idx``
        is gone), so the retrieval set alone can't say which ingest chunk owns a
        hit. We instead read the full mem0 payload (which keeps ``chunk_idx`` in
        write metadata) via ``get_all(run_id)`` — same live-store window as the
        Phase A judge / future W probe, joined back by memory id.

        Built once and cached: query events are search-only, so the store is
        frozen after ingest. ``top_k`` is set well above any realistic store size
        so the snapshot is complete. Fail-soft to ``{}`` (the R probe then yields
        empty retrieved-chunk sets) because Phase B only *carries* this signal —
        the baseline strategies don't consume it, so a backend hiccup must not
        crash an otherwise-fine rollout. Memories whose write carried no
        ``chunk_idx`` (no unique session date, ``_current_chunk_metadata`` → {})
        are simply absent from the map — the documented provenance hole.
        """
        if self._store_chunk_index_map is not None:
            return self._store_chunk_index_map
        out: dict[str, int] = {}
        rid = self.run_id
        if rid is not None:
            try:
                mem = Mem0Factory.get_or_create(rid)
                raw = mem.get_all(filters={"run_id": rid}, top_k=10_000)
                results = raw.get("results", raw) if isinstance(raw, dict) else raw
                for item in results or []:
                    if not isinstance(item, dict):
                        continue
                    mid = item.get("id")
                    md = item.get("metadata") or {}
                    ci = md.get("chunk_idx") if isinstance(md, dict) else None
                    if mid is not None and ci is not None:
                        try:
                            out[str(mid)] = int(ci)
                        except (TypeError, ValueError):
                            continue
            except Exception:  # noqa: BLE001 — diagnostic side-channel, never fatal in Phase B
                out = {}
        self._store_chunk_index_map = out
        return out

    def _compute_qa_retrieved_chunks(self) -> list[int]:
        """Sorted unique ingest chunk_idx the current QA's retrieval surfaced.

        Joins the retrieved memory ids (``self._retrieved_memories``, captured for
        this query event before the per-QA reset) against the live-store
        ``{memory_id: chunk_idx}`` map. This is the R-probe set-membership half:
        paired with ``_qa_evidence_chunks[qa_index]`` (the evidence's owning
        chunks), a downstream strategy computes recall R = |retrieved ∩ evidence|
        / |evidence|. No LLM — pure id→chunk_idx set join.

        Empty when nothing was retrieved, or when no retrieved id carried a
        chunk_idx (provenance hole). Returns sorted ints for determinism, matching
        ``evidence_owning_chunks``' shape so the two sets compare directly.
        """
        id_to_chunk = self._live_store_chunk_index_map()
        if not id_to_chunk:
            return []
        hit: set[int] = set()
        for m in self._retrieved_memories:
            if not isinstance(m, dict):
                continue
            mid = m.get("id")
            if mid is None:
                continue
            ci = id_to_chunk.get(str(mid))
            if ci is not None:
                hit.add(ci)
        return sorted(hit)

    def _compute_qa_W(self) -> float | None:
        """Strict-W write-fidelity outcome W(q) for the QA just answered.

        Called from _stash_qa_evidence (the single per-QA chokepoint, reached by
        both the voluntary and timeout finish paths) — same live-store window as
        the A(q) judge / R probe, while mem0 is still alive (run_id not yet
        nulled; this MUST run before _on_episode_end cleanup, see analysis 3.2).
        Delegates "how to find the candidate memory + judge fidelity" to the
        injected WProbe (scheme A high-k search / B full get_all -> WChecker).

        Returns None (unmeasured) when no probe is wired, the QA's category is
        excluded (unscorable, e.g. cat=5), or there is no gold answer — mirroring
        the None placeholder discipline of per_qa_A. fail-SOFT to None on any
        probe/backend error: Phase D only CARRIES this signal (no strategy reads
        it), so a backend hiccup must not crash an otherwise-fine rollout. This is
        the deliberate exception to the checker's own fail-LOUD policy — loudness
        belongs to Phase E once W actually drives advantage. None never means
        "store lacks the answer" (that is 0.0); Phase E excludes None-W QAs.
        """
        if self.w_probe is None:
            return None
        if self.qa_index >= len(self.sampled_qa):
            return None
        rid = self.run_id
        if rid is None:
            return None
        qa = self.sampled_qa[self.qa_index]
        cat = qa.get("category")
        try:
            cat_int = int(cat) if cat is not None else 0
        except (TypeError, ValueError):
            cat_int = 0
        if cat_int in self.exclude_categories:
            return None
        gt = qa.get("answer", [])
        gt_list = gt if isinstance(gt, list) else [gt]
        if not gt_list:
            return None
        try:
            mem = Mem0Factory.get_or_create(rid)
            verdict = self.w_probe.probe(
                mem=mem,
                run_id=rid,
                question=qa.get("question", ""),
                reference=gt_list,
                evidence=str(qa.get("evidence_text", "") or ""),
                category=cat_int,
            )
        except Exception:  # noqa: BLE001 — diagnostic side-channel (Phase D carries, never consumes)
            return None
        return float(verdict)

    def _live_store_snapshot(self) -> dict[str, Any] | None:
        """Build one episode-local chunk-lineage index and payload snapshot."""
        if self._store_memory_snapshot is not None:
            return self._store_memory_snapshot
        if self._store_snapshot_failed or self.run_id is None:
            self._store_snapshot_failed = True
            return None
        try:
            mem = Mem0Factory.get_or_create(self.run_id)
            raw = mem.get_all(filters={"run_id": self.run_id}, top_k=10_000)
            results = raw.get("results", raw) if isinstance(raw, dict) else raw
            chunk_to_ids: dict[int, set[str]] = {}
            id_to_memory: dict[str, dict] = {}
            for item in results or []:
                if not isinstance(item, dict) or item.get("id") is None:
                    continue
                mid = str(item["id"])
                id_to_memory[mid] = item
                metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
                chunks = metadata.get("chunk_lineage")
                if chunks is None:
                    ci = metadata.get("chunk_idx")
                    chunks = [ci] if ci is not None else []
                if isinstance(chunks, int):
                    chunks = [chunks]
                for c in chunks or []:
                    try:
                        chunk_to_ids.setdefault(int(c), set()).add(mid)
                    except (TypeError, ValueError):
                        continue
            self._store_lineage_index = chunk_to_ids
            self._store_memory_snapshot = {"chunk_to_ids": chunk_to_ids, "id_to_memory": id_to_memory}
            return self._store_memory_snapshot
        except Exception:  # noqa: BLE001 - backend read remains fail-soft
            self._store_snapshot_failed = True
            return None

    def _live_store_lineage_index(self) -> dict[int, set[str]]:
        """Inverted index ``chunk -> {memory_id}`` over the live store's lineage.

        One pass over the store (same snapshot as ``_live_store_chunk_index_map``),
        keyed on the accumulated ``chunk_lineage`` rather than the single
        ``chunk_idx``, so a QA's evidence chunks resolve to EVERY memory that was
        ever created from or edited by those chunks — not just the ones whose final
        ``chunk_idx`` happens to match. A memory with no provenance (empty lineage,
        e.g. the date-parse hole) is simply absent. Cached per episode like the
        single-value map.

        This is the high-efficiency structure behind ``reanswer_localize``: O(1)
        lookup per evidence chunk instead of looping each memory's lineage field for
        every chunk. Not model-visible, not spec_hash.
        """
        snapshot = self._live_store_snapshot()
        if snapshot is not None:
            return snapshot["chunk_to_ids"]
        return {}

    def _compute_qa_reanswer(self, *, gate_A: Any = _UNSET_GATE_A) -> float | None:
        """Answer-wrong localization verdict R(q) for the QA just answered.

        Only measured when EITHER ``reanswer_localize`` OR ``query_reanswer_gate`` is
        ON (the re-answer signal is shared between the ingest-side and query-side
        consumers), a judge is wired, the QA
        is judged WRONG (A=0), and its evidence resolves to ingest chunks. It
        re-answers over the evidence-indexed memory set — the memories whose
        ``chunk_lineage`` intersects the QA's gold evidence chunks — and runs the
        same judge on that re-answer:

        * 1.0 → the memory was written well enough that a re-answer over the
          gold-evidence memories got it right. The fault is on the RETRIEVAL side
          (the memory existed but the query loop didn't surface it).
        * 0.0 → re-answering over the evidence memories still failed. The fault is
          on the WRITE side (the memory content is insufficient whether or not it
          was retrieved).

        None when not measured (switch OFF, no judge, A≠0, excluded category, no
        resolvable gold, or a fail-soft) — mirroring the per_qa_A / per_qa_W None
        discipline (unmeasured is never folded in as 0).

        ``gate_A`` picks WHICH verdict the QA must be wrong under: the agentic one
        (``_qa_A[-1]``, the base default — used by the agentic query phase) or the
        fixed-query one (``_qa_A_fixed[-1]`` — used by the phased ingest-only path,
        where the write-side signal is the deterministic fixed verdict). The re-answer
        itself is otherwise identical: it is evidence-indexed and does not depend on
        the query loop.

        Uses the inverted lineage index (ONE get_all snapshot, O(1) per chunk), so
        it is cheap and does NOT depend on what the agent's query loop retrieved —
        which is exactly why it can localize a retrieval miss.
        """
        # Only measure when the re-answer signal is wanted: either the ingest-side
        # localization (reanswer_localize) or the query-side gate (query_reanswer_gate)
        # consumes it. Both OFF → no re-answer ever runs → per_qa_reanswer all-None.
        if not (self.reanswer_localize or self.query_reanswer_gate):
            return None
        if self.reward_judge is None:
            return None
        if self.qa_index >= len(self.sampled_qa):
            return None
        qa = self.sampled_qa[self.qa_index]
        cat = qa.get("category")
        try:
            cat_int = int(cat) if cat is not None else 0
        except (TypeError, ValueError):
            cat_int = 0
        if cat_int in self.exclude_categories:
            return None
        # Only localize WRONG answers: a correct answer has nothing to localize.
        if gate_A is _UNSET_GATE_A:
            gate_A = self._qa_A[-1] if self._qa_A else None
        elif gate_A is None:
            return None
        if gate_A != 0.0:
            return None
        # Walk the gold evidence chunks for this QA against the inverted index.
        gold_chunks = self._qa_evidence_chunks
        if not (0 <= self.qa_index < len(gold_chunks)):
            return None
        gold = gold_chunks[self.qa_index] or []
        snapshot = self._live_store_snapshot()
        if snapshot is None:
            return None
        index = snapshot["chunk_to_ids"]
        if not gold:
            return None
        wanted: set[str] = set()
        for c in gold:
            wanted |= index.get(int(c), set())
        if not wanted:
            return None
        try:
            by_id = snapshot["id_to_memory"]
            memories = [by_id[w] for w in sorted(wanted) if w in by_id]
            if self.reanswer_include_superseded:
                # Augment (never replace): the answerer sees the current text AND
                # the versions an update overwrote, so a correct write that was
                # later clobbered can still carry the re-answer.
                memories = memories + _superseded_entries(memories)
            question = str(qa.get("question", ""))
            reference_date = str(qa.get("reference_date") or self.task.get("reference_date") or "")
            if self.external_answerer is None:
                return None
            answer = str(self.external_answerer.synthesize(question, memories, reference_date=reference_date))
            verdict = self.reward_judge.judge(
                question=question,
                reference=qa.get("answer", []) if isinstance(qa.get("answer", []), list) else [qa.get("answer", "")],
                pred=answer,
                evidence=str(qa.get("evidence_text", "") or ""),
                category=cat_int,
            )
        except Exception:  # noqa: BLE001 — diagnostic side-channel, never fatal
            return None
        return 1.0 if verdict else 0.0

    def _stash_qa_evidence(self) -> None:
        """Snapshot the current QA's retrieval evidence before the per-QA reset.

        Appends exactly one entry per query event so the lists stay positionally
        parallel to ``qa_answers`` / ``sampled_qa`` (and therefore to the
        ``per_qa_f1`` the reward fn emits — see report.build_eval_records, which
        joins by index). Never shorten these lists; an empty-search QA still gets
        an empty entry. Memories are compacted to the same fields the mem0
        baseline stores so EvalRecord.retrieved_memories is uniform across paths.
        """
        # Debug dump (default off) at the single chokepoint both the voluntary and
        # the timeout finish paths pass through — before the per-QA reset wipes the
        # state it reads. Covers external-answerer AND self-answer, every finish kind.
        self._maybe_dump_query_event()
        self._qa_evidence.append(
            [_compact_memory_for_evidence(m) for m in self._retrieved_memories]
        )
        if self.stash_raw_retrieval:
            self._qa_evidence_raw.append(
                [dict(m) for m in self._retrieved_memories if isinstance(m, dict)]
            )
        self._qa_search_queries.append(list(self._cur_qa_queries))
        self._qa_search_top_k.append(list(self._cur_qa_top_k))
        # A(q) for this query event — exactly one entry per stash so _qa_A stays
        # positionally parallel to _qa_evidence / qa_answers / sampled_qa. None
        # when no judge is wired or the category is excluded (see _compute_qa_A).
        self._qa_A.append(self._compute_qa_A())
        # Answer-wrong localization R(q) — same chokepoint, same live-store window,
        # one entry per stash so it stays positionally parallel. None when not
        # measured (switch OFF / no judge / A≠0 / no gold), mirroring _qa_A.
        self._qa_reanswer.append(self._compute_qa_reanswer())
        # R probe (B2 / Phase B): the owning ingest chunk(s) this QA's retrieval
        # surfaced. Computed here, in the live-store window, BEFORE the per-QA
        # reset wipes _retrieved_memories — one entry per stash so it stays
        # positionally parallel to _qa_evidence / qa_answers / sampled_qa.
        self._qa_retrieved_chunks.append(self._compute_qa_retrieved_chunks())
        # W probe (Phase D / B3): strict write-fidelity W(q) against the live store
        # — one entry per stash so _qa_W stays positionally parallel to the lists
        # above. None when no probe is wired / excluded category / no gold / a
        # fail-soft (see _compute_qa_W). Runs in the SAME live-store window, before
        # the per-QA reset and mem0 cleanup.
        self._qa_W.append(self._compute_qa_W())
        self._cur_qa_queries = []
        self._cur_qa_top_k = []

    def _normalize_action(self, action) -> list[dict]:
        if action is None:
            return []
        if isinstance(action, list):
            return [tc for tc in action if isinstance(tc, dict)]
        if isinstance(action, dict):
            return [action]
        if isinstance(action, str):
            try:
                parsed = json.loads(action)
            except json.JSONDecodeError:
                return [{"function": {"name": _RAW_TEXT_TOOL, "arguments": {"text": action}}}]
            return [parsed] if isinstance(parsed, dict) else []
        return []

    @staticmethod
    def is_multithread_safe() -> bool:
        return True
