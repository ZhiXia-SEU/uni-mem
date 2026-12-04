"""In-memory dict-backed Mem0 fake.

Mirrors the subset of mem0.Memory API we use (add/search/get_all/update/delete/
delete_all). Substring match for search — good enough for unit tests and local
smoke; real semantic recall lives behind real Mem0 on the A800 box.

Returned schemas match real Mem0 conventions:
- add() → {"id": str, "memory": str, "event": "ADD"}
- search() → list[{"id": str, "memory": str, "score": float, "metadata": {...}}]
- get_all() → list[{"id": str, "memory": str, "metadata": {...}}]

The ``metadata`` sub-dict mirrors real mem0: a read payload surfaces the custom
write metadata (e.g. ``chunk_idx`` provenance) nested under ``metadata``, while
the storage timestamps stay at the top level. This is what the query-time R
probe joins against to recover a retrieved memory's owning ingest chunk — the
model-facing tool layer (``_compact_memory_item``) strips it back off, so it is
read-side-only and never reaches the prompt.
"""
from __future__ import annotations

import threading
import uuid
from typing import Any

# Record keys surfaced at the TOP level of a read payload (storage timestamps),
# so they are NOT folded into the nested ``metadata`` sub-dict. Everything else a
# write stamped (chunk_idx, session_date, session_id, ...) is custom metadata.
_TOP_LEVEL_RECORD_KEYS = frozenset({"memory", "created_at", "updated_at"})

# Superseded-version capture. Duplicated (not imported) from
# patched_mem0_memory: importing that module would pull in mem0ai, which this
# fake exists to avoid. The two MUST stay in sync — see
# ``_merge_superseded`` there for the semantics this mirrors.
_SUPERSEDED_FLAG_KEY = "_keep_superseded"
_SUPERSEDED_KEY = "superseded"


class MockMemory:
    """Per-instance memory; namespacing by run_id matches real Memory's filter behavior."""

    def __init__(self, **_kwargs):
        # store: run_id -> {memory_id -> {"memory": str, metadata...}}
        self._store: dict[str, dict[str, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _read_item(mid: str, record: dict[str, Any]) -> dict[str, Any]:
        """Build a read payload (get/get_all/search) from a stored record.

        Surfaces ``id`` + ``memory`` + any storage timestamps at the top level,
        and nests the remaining write metadata (chunk_idx, session_date, ...)
        under ``metadata`` — matching real mem0's read shape so the env's R probe
        can recover ``metadata.chunk_idx`` from a get_all join.
        """
        item: dict[str, Any] = {"id": mid, "memory": record.get("memory", "")}
        for key in ("created_at", "updated_at"):
            if record.get(key):
                item[key] = record[key]
        metadata = {
            k: v for k, v in record.items() if k not in _TOP_LEVEL_RECORD_KEYS
        }
        if metadata:
            item["metadata"] = metadata
        return item

    # ---- mutations ----

    def add(self, messages, run_id: str, infer: bool = False, **kwargs) -> dict[str, Any]:
        if isinstance(messages, list):
            content = "\n".join(m.get("content", str(m)) if isinstance(m, dict) else str(m) for m in messages)
        else:
            content = str(messages)
        mid = uuid.uuid4().hex[:12]
        record = {"memory": content, **dict(kwargs.get("metadata") or {})}
        with self._lock:
            self._store.setdefault(run_id, {})[mid] = record
        return {"id": mid, "memory": content, "event": "ADD"}

    def add_raw(self, content: str, run_id: str, **kwargs) -> dict[str, Any]:
        """Mock counterpart to PatchedMem0Memory.add_raw.

        Same semantics as add(infer=False) here — Mock has no LLM, no entity_store,
        no history db, so the bypass-LLM-and-also-link-entities distinction collapses.
        Kept so duck-typed callers can use add_raw uniformly across real/mock paths.
        """
        mid = uuid.uuid4().hex[:12]
        record = {"memory": str(content), **dict(kwargs.get("metadata") or {})}
        with self._lock:
            self._store.setdefault(run_id, {})[mid] = record
        return {"id": mid, "memory": str(content), "event": "ADD"}

    def update(self, memory_id: str, data: str, **kwargs) -> dict[str, Any]:
        with self._lock:
            for run_id, mems in self._store.items():
                if memory_id in mems:
                    record = dict(mems[memory_id])
                    metadata = dict(kwargs.get("metadata") or {})
                    # Lineage merge mirrors PatchedMem0Memory._merge_chunk_lineage:
                    # the accumulated chunk set is unioned with the incoming chunk,
                    # NEVER overwritten, so a memory re-edited from a later chunk
                    # still recalls the earlier chunks it was written from. Without
                    # this a gold-chunk memory updated from another chunk would read
                    # as belonging only to the later chunk.
                    old_lineage = record.get("chunk_lineage")
                    if old_lineage is None and record.get("chunk_idx") is not None:
                        old_lineage = [record["chunk_idx"]]
                    if isinstance(old_lineage, int):
                        old_lineage = [old_lineage]
                    new_lineage = metadata.get("chunk_lineage") or []
                    if isinstance(new_lineage, int):
                        new_lineage = [new_lineage]
                    merged = sorted(
                        {int(c) for c in (old_lineage or []) if c is not None}
                        | {int(c) for c in new_lineage if c is not None}
                    )
                    # Superseded-version capture mirrors
                    # PatchedMem0Memory._merge_superseded: when the caller arms
                    # the flag, the text this update overwrites is kept on the
                    # record so evidence-indexed re-answer can still see it.
                    # Popped before the metadata is folded in, so the flag never
                    # lands on the record.
                    try:
                        keep_n = int(metadata.pop(_SUPERSEDED_FLAG_KEY, 0) or 0)
                    except (TypeError, ValueError):
                        keep_n = 0
                    history = [
                        dict(e) for e in (record.get(_SUPERSEDED_KEY) or [])
                        if isinstance(e, dict) and e.get("memory")
                    ]
                    if keep_n > 0:
                        prev_value = record.get("memory")
                        seen = {str(e.get("memory")) for e in history}
                        if (
                            isinstance(prev_value, str)
                            and prev_value
                            and prev_value != str(data)
                            and prev_value not in seen
                        ):
                            history.append({
                                "memory": prev_value,
                                "created_at": record.get("created_at"),
                                "updated_at": record.get("updated_at"),
                            })
                    for key, value in metadata.items():
                        if key == "created_at":
                            continue
                        record[key] = value
                    record["chunk_lineage"] = merged
                    if keep_n > 0 and history:
                        record[_SUPERSEDED_KEY] = history[-keep_n:]
                    record["memory"] = str(data)
                    mems[memory_id] = record
                    return {"id": memory_id, "memory": data, "event": "UPDATE"}
        return {"id": memory_id, "error": "not found"}

    def delete(self, memory_id: str, **_kwargs) -> dict[str, Any]:
        with self._lock:
            for run_id, mems in self._store.items():
                if memory_id in mems:
                    mems.pop(memory_id)
                    return {"id": memory_id, "event": "DELETE"}
        return {"id": memory_id, "error": "not found"}

    def delete_all(self, run_id: str | None = None, **_kwargs) -> dict[str, Any]:
        with self._lock:
            if run_id is None:
                n = sum(len(m) for m in self._store.values())
                self._store.clear()
            else:
                n = len(self._store.pop(run_id, {}))
        return {"deleted": n}

    # ---- reads ----

    def search(
        self, query: str, run_id: str | None = None, top_k: int = 5,
        filters: dict | None = None, **_kwargs,
    ) -> dict[str, Any]:
        # mem0 >=0.1.x moved run_id into filters={"run_id": ...}; accept either shape.
        if run_id is None and filters is not None:
            run_id = filters.get("run_id") or filters.get("user_id")
        if run_id is None:
            raise ValueError("MockMemory.search requires run_id (directly or via filters={'run_id': ...})")
        q = (query or "").lower()
        with self._lock:
            mems = list(self._store.get(run_id, {}).items())
        scored = []
        for mid, record in mems:
            content = record["memory"]
            cl = content.lower()
            if not q:
                score = 0.0
            elif q in cl:
                score = 1.0
            else:
                tokens = [t for t in q.split() if t]
                hits = sum(1 for t in tokens if t in cl)
                score = hits / max(1, len(tokens))
            item = {"id": mid, "memory": content, "score": score}
            for key in ("created_at", "updated_at"):
                if record.get(key):
                    item[key] = record[key]
            metadata = {
                k: v for k, v in record.items() if k not in _TOP_LEVEL_RECORD_KEYS
            }
            if metadata:
                item["metadata"] = metadata
            scored.append(item)
        scored.sort(key=lambda r: r["score"], reverse=True)
        # Mem0 OSS .search() returns {"results": [...]} in newer versions; we expose both
        # shapes through tool-level normalization, so return the list directly here.
        return {"results": scored[:top_k]}

    def get_all(self, run_id: str | None = None, top_k: int = 50,
                filters: dict | None = None, **_kwargs) -> dict[str, Any]:
        if run_id is None and filters is not None:
            run_id = filters.get("run_id") or filters.get("user_id")
        if run_id is None:
            raise ValueError("MockMemory.get_all requires run_id (directly or via filters={'run_id': ...})")
        with self._lock:
            mems = list(self._store.get(run_id, {}).items())
        results = [self._read_item(mid, record) for mid, record in mems[:top_k]]
        return {"results": results}

    def get(self, memory_id: str, **_kwargs) -> dict[str, Any] | None:
        with self._lock:
            for mems in self._store.values():
                if memory_id in mems:
                    return self._read_item(memory_id, mems[memory_id])
        return None

    def reset(self):
        with self._lock:
            self._store.clear()
