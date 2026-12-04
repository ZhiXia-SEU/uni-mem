"""Tools used by the memory-management policy and environment.

The agentic manager uses raw memory tools plus ``finish_event``
(``AgenticMemoryEnv``). ``AGENTIC_POLICY_TOOL_MAP`` is the model-facing policy
tool set; ``TOOL_MAP`` is the env-side executable registry (policy tools +
read-only diagnostics ``memory_get`` / ``memory_get_all`` /
``read_recent_dialogue``).
"""
from __future__ import annotations

import functools
import json as _json
from typing import Any, Callable

from .._rllm_shim import Tool, ToolOutput
from .mem0_factory import Mem0Factory


def _normalize_search_results(raw) -> list[dict]:
    """Real Mem0 returns {"results": [...]}; older versions return a bare list."""
    if isinstance(raw, dict) and "results" in raw:
        return raw["results"] or []
    if isinstance(raw, list):
        return raw
    return []


def _compact_memory_item(item: dict) -> dict:
    """Whitelist the model-facing fields of one mem0 memory record.

    Real mem0 search/get payloads carry backend bookkeeping (hash, run_id,
    user_id, actor_id, role, metadata, ...) that only wastes prompt tokens.
    Keep id/memory, expose only updated_at as the model-facing time field,
    and round score to 3 decimals. For older rows that only have created_at,
    surface that value as updated_at so policies still see a usable timestamp
    without seeing both storage timestamps.
    """
    out: dict[str, Any] = {}
    for key in ("id", "memory"):
        if key in item:
            out[key] = item[key]
    score = item.get("score")
    if score is not None:
        try:
            out["score"] = round(float(score), 3)
        except (TypeError, ValueError):
            out["score"] = score
    timestamp = item.get("updated_at") or item.get("created_at")
    if timestamp:
        out["updated_at"] = timestamp
    return out


def _format_memory_line(item: dict, *, alias_of: Any = None) -> str:
    """Render ONE memory record as a compact single line for the model.

    Shape: ``<alias-or-id> | updated=<YYYY-MM-DD> | score=<0.xx> |
    memory=<memory text>`` — keeps explicit field labels while dropping JSON
    scaffolding, the sub-day timestamp tail, and (when ``alias_of`` is given)
    the 36-char UUID in favour of a short alias.
    Missing fields are simply omitted; this never raises on a malformed item.
    ``alias_of`` is an optional ``Callable[[str], str]`` mapping a real memory
    UUID to its episode-local alias (e.g. ``"m17"``). When None, the full id is
    shown verbatim (alias OFF / fallback).
    """
    if not isinstance(item, dict):
        return str(item)
    # An error payload (e.g. memory_get "not found") has no `memory`; surface it.
    if item.get("error") and not item.get("memory"):
        mid = item.get("id")
        return f"{mid}: error: {item['error']}" if mid else f"error: {item['error']}"
    fields: list[str] = []
    mid = item.get("id")
    if mid:
        display_id = alias_of(str(mid)) if alias_of is not None else str(mid)
        fields.append(str(display_id))
    timestamp = item.get("updated_at") or item.get("created_at")
    if timestamp:
        fields.append(f"updated={str(timestamp)[:10]}")
    score = item.get("score")
    if score is not None:
        try:
            fields.append(f"score={float(score):.2f}")
        except (TypeError, ValueError):
            pass
    text = item.get("memory") or item.get("content") or ""
    if text:
        fields.append(f"memory={text}")
    return " | ".join(fields) if fields else str(item)


def render_search_results_compact(payload: Any, *, alias_of: Any = None) -> str:
    """Render a ``memory_search`` output as compact lines for the model prompt.

    ``payload`` is the tool's ``{"query": str, "results": [ {id, memory, score,
    updated_at}, ... ]}`` dict. Returns a newline-joined block with a ``results:``
    header for non-empty results, then one explicit field-labelled memory line
    via :func:`_format_memory_line`. This is the MODEL-FACING rendering only —
    the env still caches the raw result dicts (full UUID + full timestamp) for
    the external answerer, so J-score is unaffected.

    Pure (no rllm / tokenizer deps) so it is unit-testable locally. Falls back
    to ``str(payload)`` for shapes it doesn't recognise.
    """
    if not isinstance(payload, dict):
        return str(payload)
    results = payload.get("results")
    if not isinstance(results, list):
        return str(payload)
    lines: list[str] = []
    query = payload.get("query")
    if query:
        lines.append(f"query: {query}")
    if not results:
        lines.append("(no results)")
    else:
        lines.append("results:")
        for item in results:
            lines.append(_format_memory_line(item, alias_of=alias_of))
    return "\n".join(lines)


def render_search_results_full(payload: Any, *, alias_of: Any = None) -> str:
    """Uncompressed ``memory_search`` renderer: the raw payload as canonical JSON.

    The model sees full UUIDs, full timestamps, and every field — no alias
    trimming, no sub-day timestamp drop. ``alias_of`` is accepted (so the
    signature matches :func:`render_search_results_compact` and the env can
    dispatch either by name) but intentionally IGNORED — "full" means real ids.

    Pure (no rllm / tokenizer deps); deterministic via ``sort_keys``. Falls back
    to ``str(payload)`` for shapes it doesn't recognise.
    """
    if not isinstance(payload, dict):
        return str(payload)
    return _json.dumps(payload, ensure_ascii=False, sort_keys=True)


# Versioned search-result renderers. A HarnessSpec selects ONE by name via the
# ``search_render`` env knob (which goes into spec_hash); the implementations
# live here, single-source, shared across all versions. Add a renderer = add a
# pure function here + register a name, then a version's params.py selects it.
SEARCH_RENDERERS: dict[str, Any] = {
    "compact": render_search_results_compact,
    "full": render_search_results_full,
}


def get_search_renderer(name: str):
    """Resolve a registered search renderer by name; raise on unknown name."""
    try:
        return SEARCH_RENDERERS[name]
    except KeyError:
        raise ValueError(
            f"unknown search_render {name!r}; known: {sorted(SEARCH_RENDERERS)}"
        ) from None


# Frozen probe inputs for the spec_hash byte-anchor (see search_render_probe).
# Cover the branches a renderer's output depends on: multi-result with score +
# timestamp, and the empty-result case. RED LINE — changing these shifts EVERY
# version's spec_hash (forces a global re-bake), so treat them as immutable.
_SEARCH_RENDER_PROBE_PAYLOADS = (
    {
        "query": "probe",
        "results": [
            {
                "id": "11111111-1111-1111-1111-111111111111",
                "memory": "Alice runs marathons on weekends",
                "score": 0.91,
                "updated_at": "2024-01-02T03:04:05",
            },
            {
                "id": "22222222-2222-2222-2222-222222222222",
                "memory": "Bob prefers green tea",
                "score": 0.42,
                "updated_at": "2023-12-31T23:59:59",
            },
        ],
    },
    {"query": "probe-empty", "results": []},
)


def _probe_alias_of(uuid: str) -> str:
    """Deterministic alias mapping used only by the probe (exercises the alias
    branch of a renderer)."""
    return "m" + str(uuid)[:2]


def search_render_probe(name: str) -> str:
    """Byte-anchor a renderer's actual OUTPUT into spec_hash.

    ``search_render`` hashes the NAME, which can't catch someone editing a
    renderer's body without renaming it. This runs the selected renderer over
    frozen sample payloads (both alias-off and alias-on) and returns the
    concatenated output, which the builder feeds into hash_fields. So a behavior
    change to ``compact`` (e.g. dropping the score field) moves spec_hash even
    though the name stayed "compact" — closing the silent-mismatch gap. A pure
    refactor that preserves output leaves the hash unchanged (correct).

    Renderers MUST be pure, side-effect-free, and build-time callable for this.
    """
    fn = get_search_renderer(name)
    parts: list[str] = []
    for payload in _SEARCH_RENDER_PROBE_PAYLOADS:
        parts.append(fn(payload, alias_of=None))
        parts.append(fn(payload, alias_of=_probe_alias_of))
    return "\n---\n".join(parts)


def _required_str(value: Any, field: str) -> tuple[str | None, str | None]:
    if value is None:
        return None, f"{field} is required"
    text = str(value).strip()
    if not text:
        return None, f"{field} must be a non-empty string"
    return text, None


class CreateMemoryTool(Tool):
    NAME = "create_memory"
    DESCRIPTION = (
        "Create one focused, self-contained memory in long-term memory: a "
        "single event/preference/detail with its own connected details kept "
        "together, preserving proper nouns, dates, and quantities verbatim. "
        "During agentic ingest, use this only after you have already observed "
        "memory_search or memory_get results for the related entity/topic and "
        "confirmed the memory is not already covered. If a near-duplicate or "
        "stale version exists, use update_memory."
    )

    def __init__(self, name: str = NAME, description: str = DESCRIPTION):
        super().__init__(name=name, description=description)

    @property
    def json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": (
                                "A focused, self-contained memory. Start with "
                                "the speaker's actual name, avoid pronouns, use "
                                "absolute dates anchored to the Observation "
                                "Date, and keep proper nouns/quantities/"
                                "qualifiers verbatim. One coherent event or "
                                "preference with its connected details — not a "
                                "bare single clause, not multiple unrelated "
                                "facts."
                            ),
                        },
                    },
                    "required": ["content"],
                },
            },
        }

    def forward(self, content: str = "", **kwargs) -> ToolOutput:
        run_id = kwargs.pop("_run_id", None)
        metadata = kwargs.pop("_memory_metadata", None)
        if not run_id:
            return ToolOutput(name=self.name, error="missing _run_id (env injection failed)")
        content_text, err = _required_str(content, "content")
        if err:
            return ToolOutput(name=self.name, error=err)
        try:
            mem = Mem0Factory.get_or_create(run_id)
            res = mem.add_raw(content=content_text, run_id=run_id, metadata=metadata)
            return ToolOutput(name=self.name, output=res)
        except Exception as e:  # noqa: BLE001
            return ToolOutput(name=self.name, error=f"{type(e).__name__}: {e}")


DEFAULT_MEMORY_SEARCH_LIMIT = 5


class MemorySearchTool(Tool):
    NAME = "memory_search"
    DESCRIPTION = (
        "Search long-term memory with a short semantic query. During ingest, "
        "call this before create/update/delete so you can compare candidate "
        "facts with existing memories. During query events, call this before "
        "answering or handing off evidence."
    )
    DEFAULT_LIMIT = DEFAULT_MEMORY_SEARCH_LIMIT

    def __init__(
        self,
        name: str = NAME,
        description: str = DESCRIPTION,
        default_limit: int | None = None,
    ):
        self.default_limit = max(1, int(self.DEFAULT_LIMIT if default_limit is None else default_limit))
        super().__init__(name=name, description=description)

    @property
    def json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Short semantic search query.",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Max number of results to return.",
                            "default": self.default_limit,
                        },
                    },
                    "required": ["query"],
                },
            },
        }

    def forward(self, query: str = "", limit: int | None = None, **kwargs) -> ToolOutput:
        run_id = kwargs.pop("_run_id", None)
        if not run_id:
            return ToolOutput(name=self.name, error="missing _run_id")
        query_text, err = _required_str(query, "query")
        if err:
            return ToolOutput(name=self.name, error=err)
        try:
            mem = Mem0Factory.get_or_create(run_id)
            top_k = self.default_limit if limit is None else int(limit)
            raw = mem.search(query=query_text, filters={"run_id": run_id}, top_k=top_k)
            results = [_compact_memory_item(r) for r in _normalize_search_results(raw) if isinstance(r, dict)]
            return ToolOutput(name=self.name, output={"query": query_text, "results": results})
        except Exception as e:  # noqa: BLE001
            import sys
            import traceback

            source = getattr(e, "source", None)
            print(
                f"[memory_search failure] run_id={run_id} "
                f"error={e!r} "
                f"source_type={type(source).__name__} source={source!r}",
                file=sys.stderr,
                flush=True,
            )
            traceback.print_exc()
            return ToolOutput(name=self.name, error=f"{type(e).__name__}: {e}")


_CONFIGURED_MEMORY_SEARCH_TOOL_CACHE: dict[int, "functools.partial[MemorySearchTool]"] = {}


def make_memory_search_tool(default_limit: int) -> Callable[..., MemorySearchTool]:
    """Return a memory_search tool factory with a model-facing default limit.

    rllm's ``MultiTool.__init__`` builds each tool via ``value(name=name)``, so
    the tool_map value only needs to be a callable that takes ``name=`` and
    returns a configured tool. We return ``functools.partial(MemorySearchTool,
    default_limit=limit)``: calling it with ``name=...`` yields a base
    ``MemorySearchTool`` carrying the tuned ``default_limit`` (identical schema /
    forward behaviour to passing the limit explicitly).

    Why NOT a dynamically-created subclass (the previous approach): that class
    was pickled by qualname, and ``agent_args["tool_map"]`` (which holds this
    value) is shipped to Ray rollout workers as a remote-call argument
    (``agent_trainer.py`` → ``runner.run.remote(agent_args=...)``). A worker that
    never called this factory has no ``MemorySearchToolLimit{N}`` attribute on
    the module, so unpickling the *class* raised AttributeError. (An instance
    ``__reduce__`` can't help — pickling a class object never consults it.) A
    ``partial`` pickles by reference to the module-level ``MemorySearchTool`` +
    an int, so it always resolves on any worker.
    """
    limit = max(1, int(default_limit))
    cached = _CONFIGURED_MEMORY_SEARCH_TOOL_CACHE.get(limit)
    if cached is not None:
        return cached

    # kwarg MUST be ``default_limit`` (matches MemorySearchTool.__init__); a typo
    # would make ``value(name=...)`` raise TypeError, which get_tools_schema's
    # broad ``except`` silently swallows — memory_search would vanish from the
    # schema with no error.
    tool_factory = functools.partial(MemorySearchTool, default_limit=limit)
    _CONFIGURED_MEMORY_SEARCH_TOOL_CACHE[limit] = tool_factory
    return tool_factory


class UpdateMemoryTool(Tool):
    NAME = "update_memory"
    DESCRIPTION = (
        "Overwrite an existing memory by id while preserving that id. Use this "
        "after observing search/get results to revise the SAME event/topic that "
        "memory already describes when it is stale or contradicted. Do not fold "
        "a different event, a different date, or an unrelated topic into it — "
        "create a separate memory with create_memory for those."
    )

    def __init__(self, name: str = NAME, description: str = DESCRIPTION):
        super().__init__(name=name, description=description)

    @property
    def json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "memory_id": {
                            "type": "string",
                            "description": "Id of the memory to overwrite.",
                        },
                        "content": {
                            "type": "string",
                            "description": (
                                "Replacement focused, self-contained memory about "
                                "the SAME single event/topic as the memory being "
                                "overwritten (do not fold in other events): "
                                "start with the speaker's actual name, absolute "
                                "dates, proper nouns/quantities kept verbatim."
                            ),
                        },
                    },
                    "required": ["memory_id", "content"],
                },
            },
        }

    def forward(self, memory_id: str = "", content: str = "", **kwargs) -> ToolOutput:
        run_id = kwargs.pop("_run_id", None)
        metadata = kwargs.pop("_memory_metadata", None)
        if not run_id:
            return ToolOutput(name=self.name, error="missing _run_id")
        memory_id_text, err = _required_str(memory_id, "memory_id")
        if err:
            return ToolOutput(name=self.name, error=err)
        content_text, err = _required_str(content, "content")
        if err:
            return ToolOutput(name=self.name, error=err)
        try:
            mem = Mem0Factory.get_or_create(run_id)
            return ToolOutput(
                name=self.name,
                output=mem.update(memory_id=memory_id_text, data=content_text, metadata=metadata),
            )
        except Exception as e:  # noqa: BLE001
            return ToolOutput(name=self.name, error=f"{type(e).__name__}: {e}")


class DeleteMemoryTool(Tool):
    NAME = "delete_memory"
    DESCRIPTION = (
        "Delete an existing memory by id. Use this after observing search/get "
        "results when a memory is wrong and no replacement is needed."
    )

    def __init__(self, name: str = NAME, description: str = DESCRIPTION):
        super().__init__(name=name, description=description)

    @property
    def json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "memory_id": {"type": "string", "description": "Id of the memory to delete."},
                    },
                    "required": ["memory_id"],
                },
            },
        }

    def forward(self, memory_id: str = "", **kwargs) -> ToolOutput:
        run_id = kwargs.pop("_run_id", None)
        metadata = kwargs.pop("_memory_metadata", None)
        if not run_id:
            return ToolOutput(name=self.name, error="missing _run_id")
        memory_id_text, err = _required_str(memory_id, "memory_id")
        if err:
            return ToolOutput(name=self.name, error=err)
        try:
            mem = Mem0Factory.get_or_create(run_id)
            try:
                output = mem.delete(memory_id=memory_id_text, metadata=metadata)
            except TypeError:
                output = mem.delete(memory_id=memory_id_text)
            return ToolOutput(name=self.name, output=output)
        except Exception as e:  # noqa: BLE001
            return ToolOutput(name=self.name, error=f"{type(e).__name__}: {e}")


class MemoryGetTool(Tool):
    NAME = "memory_get"
    DESCRIPTION = "Read one memory by id when a search result needs inspection."

    def __init__(self, name: str = NAME, description: str = DESCRIPTION):
        super().__init__(name=name, description=description)

    @property
    def json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "memory_id": {
                            "type": "string",
                            "description": "Id of the memory to read.",
                        },
                    },
                    "required": ["memory_id"],
                },
            },
        }

    def forward(self, memory_id: str = "", **kwargs) -> ToolOutput:
        run_id = kwargs.pop("_run_id", None)
        if not run_id:
            return ToolOutput(name=self.name, error="missing _run_id")
        memory_id_text, err = _required_str(memory_id, "memory_id")
        if err:
            return ToolOutput(name=self.name, error=err)
        try:
            mem = Mem0Factory.get_or_create(run_id)
            res = mem.get(memory_id=memory_id_text)
            if isinstance(res, dict) and res:
                res = _compact_memory_item(res)
            return ToolOutput(name=self.name, output=res or {"id": memory_id_text, "error": "not found"})
        except Exception as e:  # noqa: BLE001
            return ToolOutput(name=self.name, error=f"{type(e).__name__}: {e}")


class ReadRecentDialogueTool(Tool):
    NAME = "read_recent_dialogue"
    DESCRIPTION = (
        "Read the most recent already-processed turns from the current session "
        "as read-only context. Use during ingest when the new messages contain "
        "a pronoun or reference that cannot be understood on their own. The "
        "returned turns were already ingested earlier in this episode — do not "
        "store them again; they are only for resolving references. Available "
        "only during ingest events; the environment serves the turns directly "
        "(no memory backend call)."
    )

    def __init__(self, name: str = NAME, description: str = DESCRIPTION):
        super().__init__(name=name, description=description)

    @property
    def json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "num_turns": {
                            "type": "integer",
                            "description": (
                                "How many preceding turns from the current "
                                "session to return (most recent first window)."
                            ),
                        },
                    },
                    "required": [],
                },
            },
        }

    def forward(self, num_turns: int | None = None, **kwargs) -> ToolOutput:
        # The environment intercepts this tool before forward() is reached
        # (only the env holds the conversation). Reaching here means it was
        # called outside an ingest event / outside the agentic env.
        return ToolOutput(
            name=self.name,
            error="read_recent_dialogue is only available during ingest events",
        )


class MemoryGetAllTool(Tool):
    NAME = "memory_get_all"
    DESCRIPTION = (
        "List memories for broad audits or when targeted search is insufficient. "
        "Prefer memory_search for normal lookup."
    )

    def __init__(self, name: str = NAME, description: str = DESCRIPTION):
        super().__init__(name=name, description=description)

    @property
    def json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "limit": {
                            "type": "integer",
                            "description": "Max number of memories to return.",
                            "default": 50,
                        },
                    },
                    "required": [],
                },
            },
        }

    def forward(self, limit: int = 50, **kwargs) -> ToolOutput:
        run_id = kwargs.pop("_run_id", None)
        if not run_id:
            return ToolOutput(name=self.name, error="missing _run_id")
        try:
            mem = Mem0Factory.get_or_create(run_id)
            raw = mem.get_all(filters={"run_id": run_id}, top_k=int(limit))
            results = _normalize_search_results(raw)
            return ToolOutput(
                name=self.name,
                output=[_compact_memory_item(r) for r in results if isinstance(r, dict)],
            )
        except Exception as e:  # noqa: BLE001
            return ToolOutput(name=self.name, error=f"{type(e).__name__}: {e}")


class AnswerQueryTool(Tool):
    NAME = "answer_query"
    DESCRIPTION = (
        "Submit the final answer for the current query after observing relevant "
        "memory_search or memory_get results."
    )

    def __init__(self, name: str = NAME, description: str = DESCRIPTION):
        super().__init__(name=name, description=description)

    @property
    def json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {"answer": {"type": "string", "description": "Final answer text."}},
                    "required": ["answer"],
                },
            },
        }

    def forward(self, answer: str = "", **kwargs) -> ToolOutput:
        return ToolOutput(name=self.name, output={"answer": str(answer)})


class FinishEventTool(Tool):
    NAME = "finish_event"
    DESCRIPTION = (
        "Finish the current external event after all useful memory work is done. "
        "For ingest events this may mean no durable memory was needed. For query "
        "events, use this only after enough evidence has been retrieved and the "
        "answer has been submitted or handed off. In agentic mode, call this as "
        "the only tool call in the assistant response; do not bundle it with "
        "search, write, get, or answer tools."
    )

    def __init__(self, name: str = NAME, description: str = DESCRIPTION):
        super().__init__(name=name, description=description)

    @property
    def json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "summary": {
                            "type": "string",
                            "description": "Optional short note about what was handled.",
                        },
                    },
                    "required": [],
                },
            },
        }

    def forward(self, summary: str | None = None, **kwargs) -> ToolOutput:
        output: dict[str, Any] = {"status": "event_finished"}
        if summary:
            output["summary"] = str(summary)
        return ToolOutput(name=self.name, output=output)


AGENTIC_POLICY_TOOL_MAP: dict[str, type[Tool]] = {
    MemorySearchTool.NAME: MemorySearchTool,
    CreateMemoryTool.NAME: CreateMemoryTool,
    UpdateMemoryTool.NAME: UpdateMemoryTool,
    DeleteMemoryTool.NAME: DeleteMemoryTool,
    AnswerQueryTool.NAME: AnswerQueryTool,
    FinishEventTool.NAME: FinishEventTool,
}


def make_agentic_policy_tool_map(
    *,
    memory_search_default_limit: int = DEFAULT_MEMORY_SEARCH_LIMIT,
    include_answer_query: bool = True,
    include_read_recent_dialogue: bool = False,
) -> dict[str, type[Tool]]:
    """Return agentic policy tools with a tuned memory_search schema default."""
    search_cls = make_memory_search_tool(memory_search_default_limit)
    tool_map = dict(AGENTIC_POLICY_TOOL_MAP)
    tool_map[MemorySearchTool.NAME] = search_cls
    if not include_answer_query:
        tool_map.pop(AnswerQueryTool.NAME, None)
    if include_read_recent_dialogue:
        tool_map[ReadRecentDialogueTool.NAME] = ReadRecentDialogueTool
    return tool_map


TOOL_MAP: dict[str, type[Tool]] = {
    **AGENTIC_POLICY_TOOL_MAP,
    MemoryGetTool.NAME: MemoryGetTool,
    MemoryGetAllTool.NAME: MemoryGetAllTool,
    ReadRecentDialogueTool.NAME: ReadRecentDialogueTool,
}


def get_tools_schema(tool_map: dict | None = None) -> list[dict]:
    """Return model-facing OpenAI-shape function-tool schemas."""
    tm = tool_map or AGENTIC_POLICY_TOOL_MAP
    out: list[dict] = []
    for name, cls in tm.items():
        try:
            out.append(cls(name=name).json)
        except Exception:  # noqa: BLE001
            continue
    return out


def parse_tool_arguments(args) -> dict:
    """Tool-call arguments may arrive as already-parsed dict or as a JSON string."""
    if args is None:
        return {}
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = _json.loads(args)
            return parsed if isinstance(parsed, dict) else {"_raw": args}
        except _json.JSONDecodeError:
            return {"_raw": args}
    return {}
