"""Subclasses of mem0.Memory / AsyncMemory that fix the fact-extractor
observation_date bug, parallel-safe via contextvars.

UPSTREAM BUG (mem0ai 2.0.6):
  Both Memory._add_to_vector_store (mem0/memory/main.py:731-736) and
  AsyncMemory._add_to_vector_store (line 2147) invoke
  generate_additive_extraction_prompt without forwarding `timestamp=`.
  The builder's _resolve_dates (configs/prompts.py:1007-1013) then
  defaults "Observation Date" to datetime.now(). The extractor system
  prompt (configs/prompts.py:533) anchors relative time words
  ("today", "this Saturday") to Observation Date, so historical sessions
  get hallucinated forward to the current year. Symptom on LoCoMo:
  2023 sessions yielding "May 27, 2026"-style memories.

PATCH STRATEGY (parallel-safe):
  At import time, replace mem0.memory.main.generate_additive_extraction_prompt
  ONCE with a wrapper that reads a contextvars.ContextVar (per-task /
  per-thread isolated). The subclasses (PatchedMem0Memory,
  PatchedAsyncMem0Memory) override _add_to_vector_store to:
    - bypass when infer=False (upstream never calls the prompt builder)
    - bypass when no metadata.created_at present
    - otherwise: contextvar.set(date_str) -> super() -> contextvar.reset()

  contextvars provide PEP 567 isolation: each asyncio task and each thread
  sees its own value, so N concurrent infer=True calls don't race.

WHY contextvars OVER MODULE-LEVEL PATCH-PER-CALL:
  An earlier draft swapped the module attribute around each super() call.
  That works single-threaded but races under asyncio.gather / threading.
  contextvar isolation is the right primitive here.

THREAD SAFETY:
  - wrapper install: one-time at module import, idempotent
  - per-call: only contextvar set/reset, which is per-execution-context
  - net: safe for asyncio.gather, ThreadPoolExecutor, multiprocessing.Pool

MEM0 UPGRADE CHECKLIST:
  Tested against mem0ai 2.0.6. On bump verify:
    - Memory / AsyncMemory still import generate_additive_extraction_prompt
      at module scope of mem0.memory.main (so the swap reaches the bound
      call sites on lines 731 and 2147).
    - _add_to_vector_store signatures unchanged
      (messages, metadata, filters, infer, prompt=None).
    - add_raw() depends on three private mem0 APIs (asserted at import):
        * _build_filters_and_metadata (module-level fn)
        * Memory._create_memory
        * Memory._link_entities_for_memory
      Signature drift on these will surface at import; tests/test_mem0_private_api_signatures.py
      pins expected param names so a silent breakage on bump is caught in CI.
  _check_version() at import warns on version mismatch.

WHY add_raw EXISTS:
  Mem0's public add(infer=True) forces the ADDITIVE_EXTRACTION_PROMPT LLM
  call (mem0/memory/main.py:739). Our agent does its own fact extraction
  and reconcile upstream, so we want a "raw insert" that:
    - skips mem0's fact-extraction LLM entirely
    - still writes vector_store (+ text_lemmatized for BM25) AND history(ADD)
      AND entity_store (so search-time entity boost stays functional)
  add(infer=False) does the first two but skips entity_store, which silently
  degrades entity-aware recall. add_raw composes _create_memory and
  _link_entities_for_memory to cover all three storage backends.
"""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import logging
import time as _time
from copy import deepcopy
from typing import Any

from mem0 import AsyncMemory, Memory  # type: ignore
import mem0.memory.main as _mem0_main  # type: ignore
from mem0.memory.main import _build_filters_and_metadata  # type: ignore
from mem0.utils.lemmatization import lemmatize_for_bm25  # type: ignore

from . import mem0_instrument as _instrument

logger = logging.getLogger(__name__)
_TESTED_MEM0_VERSION = "2.0.6"

_OBS_DATE_CTX: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "mem0_observation_date", default=None,
)
_UPDATED_AT_CTX: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "mem0_updated_at", default=None,
)

_INSTALLED = False


def _check_version() -> None:
    try:
        import mem0
        v = getattr(mem0, "__version__", None)
        if v and v != _TESTED_MEM0_VERSION:
            logger.warning(
                "patched_mem0_memory tested against mem0ai %s; installed %s -- "
                "verify Memory/AsyncMemory._add_to_vector_store signatures.",
                _TESTED_MEM0_VERSION, v,
            )
    except Exception:
        pass


def _assert_private_api_present() -> None:
    """Fail loudly at import time if mem0 dropped/renamed the private APIs add_raw depends on."""
    missing = [name for name in ("_create_memory", "_link_entities_for_memory")
               if not hasattr(Memory, name)]
    if missing:
        raise ImportError(
            f"mem0ai {_TESTED_MEM0_VERSION}+ expected to expose Memory.{missing}; "
            f"installed mem0 is missing these. add_raw() cannot be built. "
            f"Either pin mem0ai==2.0.2 or update patched_mem0_memory.add_raw "
            f"to match the new upstream API."
        )


def _make_wrapper(original):
    """Build the contextvar-reading wrapper around the prompt-builder.
    Factored out of _install_wrapper_once so tests can exercise it directly
    with a fake `original`.
    """
    def _wrapped(**kw: Any):
        # Respect explicit caller arg (future mem0 versions may start passing
        # timestamp=); only fill in from contextvar when caller didn't.
        if kw.get("timestamp") is None:
            ts = _OBS_DATE_CTX.get()
            if ts is not None:
                kw["timestamp"] = ts
        return original(**kw)

    _wrapped.__wrapped__ = original  # introspection / unwinding in tests
    return _wrapped


def _install_wrapper_once() -> None:
    """Install the contextvar-reading wrapper on the prompt-builder symbol.
    Idempotent -- safe to call multiple times (test imports, reloads).
    """
    global _INSTALLED
    if _INSTALLED:
        return
    original = _mem0_main.generate_additive_extraction_prompt
    _mem0_main.generate_additive_extraction_prompt = _make_wrapper(original)
    _INSTALLED = True


_check_version()
_assert_private_api_present()
_install_wrapper_once()


def _extract_date_prefix(metadata: dict | None) -> str:
    """YYYY-MM-DD prefix of metadata['created_at'] if it looks ISO, else ""."""
    if not metadata:
        return ""
    created_at = metadata.get("created_at", "")
    if not isinstance(created_at, str) or len(created_at) < 10:
        return ""
    return created_at[:10]


def _event_updated_at(metadata: dict | None) -> str:
    if not metadata:
        return ""
    updated_at = metadata.get("updated_at") or metadata.get("created_at")
    return updated_at if isinstance(updated_at, str) and updated_at else ""


def _raw_insert(memory_obj: Memory, content: str, run_id: str | None,
                user_id: str | None, agent_id: str | None,
                metadata: dict | None) -> dict[str, Any]:
    """Shared sync implementation for PatchedMem0Memory.add_raw.

    Writes to ALL THREE storage backends without any mem0-internal LLM call:
      1. vector_store.insert (via _create_memory; also writes text_lemmatized)
      2. db.add_history(event="ADD") (via _create_memory)
      3. entity_store.upsert via _link_entities_for_memory (uses entity_extractor;
         that may or may not invoke an LLM depending on mem0's entity extractor
         backend — spaCy by default, no LLM cost on the hot path)

    Caller passes `content` (already-decided fact) plus session ids. We do
    NOT accept `messages` (the multi-role list form) because the bypass-LLM
    contract assumes a single already-decided memory string per call.
    """
    processed_metadata, effective_filters = _build_filters_and_metadata(
        user_id=user_id,
        agent_id=agent_id,
        run_id=run_id,
        input_metadata=metadata or {},
    )
    embeddings = memory_obj.embedding_model.embed(content, "add")
    _t_store = _time.monotonic()
    memory_id = memory_obj._create_memory(
        content,
        {content: embeddings},
        processed_metadata,
    )
    _instrument.note("mem0_store", _time.monotonic() - _t_store)
    session_filters = {k: effective_filters[k]
                       for k in ("user_id", "agent_id", "run_id")
                       if effective_filters.get(k)}
    _t_entity = _time.monotonic()
    try:
        memory_obj._link_entities_for_memory(memory_id, content, session_filters)
    except Exception as e:  # noqa: BLE001
        # entity_store is a soft-fail dependency: search still works without
        # entity-boost. Log and continue rather than nuke the add.
        logger.warning("add_raw: entity linking failed for %s: %s", memory_id, e)
    finally:
        _instrument.note("mem0_entity", _time.monotonic() - _t_entity)
    return {"id": memory_id, "memory": content, "event": "ADD"}


async def _raw_insert_async(memory_obj: AsyncMemory, content: str, run_id: str | None,
                            user_id: str | None, agent_id: str | None,
                            metadata: dict | None) -> dict[str, Any]:
    """Async counterpart of _raw_insert. AsyncMemory's _create_memory and
    _link_entities_for_memory are coroutines in mem0 2.0.x."""
    processed_metadata, effective_filters = _build_filters_and_metadata(
        user_id=user_id,
        agent_id=agent_id,
        run_id=run_id,
        input_metadata=metadata or {},
    )
    embeddings = await memory_obj.embedding_model.aembed(content, "add") \
        if hasattr(memory_obj.embedding_model, "aembed") \
        else memory_obj.embedding_model.embed(content, "add")
    memory_id = await memory_obj._create_memory(
        content,
        {content: embeddings},
        processed_metadata,
    )
    session_filters = {k: effective_filters[k]
                       for k in ("user_id", "agent_id", "run_id")
                       if effective_filters.get(k)}
    try:
        await memory_obj._link_entities_for_memory(memory_id, content, session_filters)
    except Exception as e:  # noqa: BLE001
        logger.warning("add_raw (async): entity linking failed for %s: %s", memory_id, e)
    return {"id": memory_id, "memory": content, "event": "ADD"}


def _merge_chunk_lineage(existing_payload, incoming_metadata):
    """Union the memory's accumulated ``chunk_lineage`` with the current chunk.

    Called BEFORE the ``updated_at`` early-return so BOTH update branches (the
    contextvar-armed patch path AND the ``super().update()`` fallback) preserve
    lineage. Without this, an update from a later ingest chunk overwrites
    ``chunk_lineage`` with just that chunk (like the known ``chunk_idx``
    overwrite bug), so a memory first written from a gold chunk and later edited
    from another reads as belonging only to the later chunk.

    ``incoming_metadata`` is the metadata the env injected (may be None). The
    union is anchored on the EXISTING payload: the new chunk is added to the old
    lineage so it is monotone-growing and never loses history. ``created_at`` is
    untouched (the caller restores it from the existing payload).

    Module-level so both PatchedMem0Memory (sync) and PatchedAsyncMem0Memory
    (async, a separate base) share the identical merge semantics.
    """
    old_lineage = (existing_payload or {}).get("chunk_lineage") or \
        ([(existing_payload or {}).get("chunk_idx")] if (existing_payload or {}).get("chunk_idx") is not None else [])
    if isinstance(old_lineage, int):
        old_lineage = [old_lineage]
    new_lineage = (incoming_metadata or {}).get("chunk_lineage") or []
    if isinstance(new_lineage, int):
        new_lineage = [new_lineage]
    merged = sorted({int(c) for c in old_lineage if c is not None} |
                    {int(c) for c in new_lineage if c is not None})
    # Rebuild metadata so the merge survives even when incoming is None or
    # lacks the key (e.g. chunk with no unique session date -> env passed {}).
    out = dict(incoming_metadata or {})
    out["chunk_lineage"] = merged
    return out


# Env->tool->here one-shot signal asking this update to preserve the version it
# overwrites. Carries the keep-N budget as its value (int; <=0 / falsy = off).
# POPPED by _merge_superseded so it never reaches the vector-store payload.
SUPERSEDED_FLAG_KEY = "_keep_superseded"
# Payload field holding the overwritten versions, oldest-first.
SUPERSEDED_KEY = "superseded"


def _merge_superseded(existing_payload, incoming_metadata, new_data):
    """Fold the version this update is about to overwrite into ``superseded``.

    Sibling of :func:`_merge_chunk_lineage`, called from the same spot in BOTH
    ``_update_memory`` branches (contextvar-armed and ``super()`` fallback) so
    the record survives either path.

    An ``update_memory`` OVERWRITES the payload's ``data``, and the evidence-index
    recall (``chunk_lineage`` inverted index -> answerer) only ever sees the
    CURRENT text. So a memory written correctly from a gold chunk and later
    overwritten with something worse reads as a write-side miss, even though the
    write at that chunk was fine. Keeping the overwritten text on the memory
    itself lets the re-answer path hand both versions to the answerer.

    Why on the payload rather than an env-side table: the phased query stage
    attaches to a frozen pool built by a DIFFERENT process (phased_memory_env
    query branch), so an in-memory shadow table would be empty exactly where it
    is consumed. Riding the payload is the same channel ``chunk_lineage`` already
    uses, and costs no extra backend call — ``existing_payload`` is already read.

    OFF unless the caller passes ``SUPERSEDED_FLAG_KEY``: without it the metadata
    dict is returned with no ``superseded`` key touched, so the default path is
    byte-identical to before this existed.
    """
    out = dict(incoming_metadata or {})
    try:
        keep_n = int(out.pop(SUPERSEDED_FLAG_KEY, 0) or 0)
    except (TypeError, ValueError):
        keep_n = 0
    if keep_n <= 0:
        return out
    history = [
        dict(e) for e in ((existing_payload or {}).get(SUPERSEDED_KEY) or [])
        if isinstance(e, dict) and e.get("memory")
    ]
    prev_value = (existing_payload or {}).get("data")
    # Skip a no-op overwrite (same text) and any text already recorded: feeding
    # the answerer duplicates only burns context.
    seen = {str(e.get("memory")) for e in history}
    if isinstance(prev_value, str) and prev_value and prev_value != new_data and prev_value not in seen:
        history.append({
            "memory": prev_value,
            "created_at": (existing_payload or {}).get("created_at"),
            "updated_at": (existing_payload or {}).get("updated_at"),
        })
    if history:
        # Keep the most RECENT keep_n (tail): a version overwritten long ago is
        # the least likely to still be the one the gold evidence needed.
        out[SUPERSEDED_KEY] = history[-keep_n:]
    return out


class PatchedMem0Memory(Memory):
    """sync mem0.Memory with observation_date plumbed from metadata.created_at."""

    def _add_to_vector_store(self, messages, metadata, filters, infer, prompt=None):
        if not infer:
            return super()._add_to_vector_store(messages, metadata, filters, infer, prompt)
        date_str = _extract_date_prefix(metadata)
        if not date_str:
            return super()._add_to_vector_store(messages, metadata, filters, infer, prompt)
        token = _OBS_DATE_CTX.set(date_str)
        try:
            return super()._add_to_vector_store(messages, metadata, filters, infer, prompt)
        finally:
            _OBS_DATE_CTX.reset(token)

    def add_raw(self, content: str, *, run_id: str | None = None,
                user_id: str | None = None, agent_id: str | None = None,
                metadata: dict | None = None) -> dict[str, Any]:
        """Bypass mem0's fact-extraction LLM but still write to all three stores.

        Use when the caller has already done extraction + reconcile externally
        and just wants raw insert that keeps vector_store, history, and
        entity_store all in sync. Returns {"id", "memory", "event": "ADD"}.

        At least one of run_id / user_id / agent_id must be provided
        (enforced by mem0's _build_filters_and_metadata).
        """
        return _raw_insert(self, content, run_id, user_id, agent_id, metadata)

    def update(self, memory_id, data, metadata: dict[str, Any] | None = None):
        updated_at = _event_updated_at(metadata)
        if not updated_at:
            return super().update(memory_id, data, metadata=metadata)
        token = _UPDATED_AT_CTX.set(updated_at)
        try:
            return super().update(memory_id, data, metadata=metadata)
        finally:
            _UPDATED_AT_CTX.reset(token)

    def delete(self, memory_id, metadata: dict[str, Any] | None = None):
        updated_at = _event_updated_at(metadata)
        if not updated_at:
            return super().delete(memory_id)
        token = _UPDATED_AT_CTX.set(updated_at)
        try:
            return super().delete(memory_id)
        finally:
            _UPDATED_AT_CTX.reset(token)

    def _create_memory(self, data, existing_embeddings, metadata=None):
        if metadata and metadata.get("created_at") and not metadata.get("updated_at"):
            metadata = {**metadata, "updated_at": metadata["created_at"]}
        return super()._create_memory(data, existing_embeddings, metadata)

    def _update_memory(self, memory_id, data, existing_embeddings, metadata=None):
        updated_at = _UPDATED_AT_CTX.get() or _event_updated_at(metadata)
        # Read existing payload ONCE, before either branch, so the no-ctx path can
        # fold lineage into the metadata handed to super()._update_memory.
        try:
            existing_memory = self.vector_store.get(vector_id=memory_id)
        except Exception:
            logger.error(f"Error getting memory with ID {memory_id} during update.")
            raise ValueError(f"Error getting memory with ID {memory_id}. Please provide a valid 'memory_id'")
        if existing_memory is None:
            raise ValueError(f"Memory with id {memory_id} not found. Please provide a valid 'memory_id'")

        metadata = _merge_chunk_lineage(existing_memory.payload, metadata)
        metadata = _merge_superseded(existing_memory.payload, metadata, data)

        if not updated_at:
            return super()._update_memory(memory_id, data, existing_embeddings, metadata)

        logger.debug(f"Updating memory with {data=}")
        prev_value = existing_memory.payload.get("data")
        new_metadata = deepcopy(metadata) if metadata is not None else {}
        new_metadata = deepcopy(metadata) if metadata is not None else {}
        new_metadata["data"] = data
        new_metadata["hash"] = hashlib.md5(data.encode()).hexdigest()
        new_metadata["text_lemmatized"] = lemmatize_for_bm25(data)
        new_metadata["created_at"] = existing_memory.payload.get("created_at")
        new_metadata["updated_at"] = updated_at

        for key in ("user_id", "agent_id", "run_id"):
            if key not in new_metadata and key in existing_memory.payload:
                new_metadata[key] = existing_memory.payload[key]
        if "actor_id" in existing_memory.payload:
            new_metadata["actor_id"] = existing_memory.payload["actor_id"]
        if "role" not in new_metadata and "role" in existing_memory.payload:
            new_metadata["role"] = existing_memory.payload["role"]

        embeddings = (
            existing_embeddings[data]
            if data in existing_embeddings
            else self.embedding_model.embed(data, "update")
        )
        self.vector_store.update(vector_id=memory_id, vector=embeddings, payload=new_metadata)
        self.db.add_history(
            memory_id,
            prev_value,
            data,
            "UPDATE",
            created_at=new_metadata["created_at"],
            updated_at=new_metadata["updated_at"],
            actor_id=new_metadata.get("actor_id"),
            role=new_metadata.get("role"),
        )
        session_filters = {k: new_metadata[k] for k in ("user_id", "agent_id", "run_id") if new_metadata.get(k)}
        self._remove_memory_from_entity_store(memory_id, session_filters)
        self._link_entities_for_memory(memory_id, data, session_filters)
        return memory_id

    def _delete_memory(self, memory_id, existing_memory=None):
        updated_at = _UPDATED_AT_CTX.get()
        if not updated_at:
            return super()._delete_memory(memory_id, existing_memory)

        logger.debug(f"Deleting memory with {memory_id=}")
        if existing_memory is None:
            existing_memory = self.vector_store.get(vector_id=memory_id)
            if existing_memory is None:
                raise ValueError(f"Memory with id {memory_id} not found. Please provide a valid 'memory_id'")
        prev_value = existing_memory.payload.get("data", "")
        created_at = _mem0_main._normalize_iso_timestamp_to_utc(  # type: ignore[attr-defined]
            existing_memory.payload.get("created_at")
        )
        payload = existing_memory.payload or {}
        session_filters = {k: payload[k] for k in ("user_id", "agent_id", "run_id") if payload.get(k)}
        self.vector_store.delete(vector_id=memory_id)
        self.db.add_history(
            memory_id,
            prev_value,
            None,
            "DELETE",
            created_at=created_at,
            updated_at=updated_at,
            actor_id=existing_memory.payload.get("actor_id"),
            role=existing_memory.payload.get("role"),
            is_deleted=1,
        )
        self._remove_memory_from_entity_store(memory_id, session_filters)
        return memory_id


class PatchedAsyncMem0Memory(AsyncMemory):
    """async mem0.AsyncMemory with observation_date plumbed from metadata.created_at."""

    async def _add_to_vector_store(self, messages, metadata, filters, infer, prompt=None):
        if not infer:
            return await super()._add_to_vector_store(messages, metadata, filters, infer, prompt)
        date_str = _extract_date_prefix(metadata)
        if not date_str:
            return await super()._add_to_vector_store(messages, metadata, filters, infer, prompt)
        token = _OBS_DATE_CTX.set(date_str)
        try:
            return await super()._add_to_vector_store(messages, metadata, filters, infer, prompt)
        finally:
            _OBS_DATE_CTX.reset(token)

    async def add_raw(self, content: str, *, run_id: str | None = None,
                      user_id: str | None = None, agent_id: str | None = None,
                      metadata: dict | None = None) -> dict[str, Any]:
        """Async counterpart of PatchedMem0Memory.add_raw."""
        return await _raw_insert_async(self, content, run_id, user_id, agent_id, metadata)

    async def update(self, memory_id, data, metadata: dict[str, Any] | None = None):
        updated_at = _event_updated_at(metadata)
        if not updated_at:
            return await super().update(memory_id, data, metadata=metadata)
        token = _UPDATED_AT_CTX.set(updated_at)
        try:
            return await super().update(memory_id, data, metadata=metadata)
        finally:
            _UPDATED_AT_CTX.reset(token)

    async def delete(self, memory_id, metadata: dict[str, Any] | None = None):
        updated_at = _event_updated_at(metadata)
        if not updated_at:
            return await super().delete(memory_id)
        token = _UPDATED_AT_CTX.set(updated_at)
        try:
            return await super().delete(memory_id)
        finally:
            _UPDATED_AT_CTX.reset(token)

    async def _create_memory(self, data, existing_embeddings, metadata=None):
        if metadata and metadata.get("created_at") and not metadata.get("updated_at"):
            metadata = {**metadata, "updated_at": metadata["created_at"]}
        return await super()._create_memory(data, existing_embeddings, metadata)

    async def _update_memory(self, memory_id, data, existing_embeddings, metadata=None):
        updated_at = _UPDATED_AT_CTX.get() or _event_updated_at(metadata)
        # Read existing payload ONCE, before either branch, so the no-ctx path can
        # fold lineage into the metadata handed to super()._update_memory.
        try:
            existing_memory = await asyncio.to_thread(self.vector_store.get, vector_id=memory_id)
        except Exception:
            logger.error(f"Error getting memory with ID {memory_id} during update.")
            raise ValueError(f"Error getting memory with ID {memory_id}. Please provide a valid 'memory_id'")
        if existing_memory is None:
            raise ValueError(f"Memory with id {memory_id} not found. Please provide a valid 'memory_id'")

        metadata = _merge_chunk_lineage(existing_memory.payload, metadata)
        metadata = _merge_superseded(existing_memory.payload, metadata, data)

        if not updated_at:
            return await super()._update_memory(memory_id, data, existing_embeddings, metadata)

        logger.debug(f"Updating memory with {data=}")
        prev_value = existing_memory.payload.get("data")
        new_metadata = deepcopy(metadata) if metadata is not None else {}
        new_metadata["data"] = data
        new_metadata["hash"] = hashlib.md5(data.encode()).hexdigest()
        new_metadata["text_lemmatized"] = lemmatize_for_bm25(data)
        new_metadata["created_at"] = existing_memory.payload.get("created_at")
        new_metadata["updated_at"] = updated_at

        for key in ("user_id", "agent_id", "run_id"):
            if key not in new_metadata and key in existing_memory.payload:
                new_metadata[key] = existing_memory.payload[key]
        if "actor_id" in existing_memory.payload:
            new_metadata["actor_id"] = existing_memory.payload["actor_id"]
        if "role" not in new_metadata and "role" in existing_memory.payload:
            new_metadata["role"] = existing_memory.payload["role"]

        embeddings = (
            existing_embeddings[data]
            if data in existing_embeddings
            else await asyncio.to_thread(self.embedding_model.embed, data, "update")
        )
        await asyncio.to_thread(
            self.vector_store.update,
            vector_id=memory_id,
            vector=embeddings,
            payload=new_metadata,
        )
        await asyncio.to_thread(
            self.db.add_history,
            memory_id,
            prev_value,
            data,
            "UPDATE",
            created_at=new_metadata["created_at"],
            updated_at=new_metadata["updated_at"],
            actor_id=new_metadata.get("actor_id"),
            role=new_metadata.get("role"),
        )
        session_filters = {k: new_metadata[k] for k in ("user_id", "agent_id", "run_id") if new_metadata.get(k)}
        await self._remove_memory_from_entity_store(memory_id, session_filters)
        await self._link_entities_for_memory(memory_id, data, session_filters)
        return memory_id

    async def _delete_memory(self, memory_id, existing_memory=None):
        updated_at = _UPDATED_AT_CTX.get()
        if not updated_at:
            return await super()._delete_memory(memory_id, existing_memory)

        logger.debug(f"Deleting memory with {memory_id=}")
        if existing_memory is None:
            existing_memory = await asyncio.to_thread(self.vector_store.get, vector_id=memory_id)
            if existing_memory is None:
                raise ValueError(f"Memory with id {memory_id} not found. Please provide a valid 'memory_id'")
        prev_value = existing_memory.payload.get("data", "")
        created_at = _mem0_main._normalize_iso_timestamp_to_utc(  # type: ignore[attr-defined]
            existing_memory.payload.get("created_at")
        )
        payload = existing_memory.payload or {}
        session_filters = {k: payload[k] for k in ("user_id", "agent_id", "run_id") if payload.get(k)}
        await asyncio.to_thread(self.vector_store.delete, vector_id=memory_id)
        await asyncio.to_thread(
            self.db.add_history,
            memory_id,
            prev_value,
            None,
            "DELETE",
            created_at=created_at,
            updated_at=updated_at,
            actor_id=existing_memory.payload.get("actor_id"),
            role=existing_memory.payload.get("role"),
            is_deleted=1,
        )
        await self._remove_memory_from_entity_store(memory_id, session_filters)
        return memory_id
