"""Thread-local embed/write sub-timing channel for the real-mem0 path.

Mechanism-layer diagnostics (never spec_hash, never read by reward):
mem0's write path fans out into embed / vector+history store / entity
linking, and the env only sees the whole ``tool.forward`` wall.
``note()`` lets the patched internals record per-segment wall-clock; the
env ``pop()``s after each tool call and folds the segments into the
episode latency budget (rl4mem_latency_*). Thread-local because every
tool call runs on one ThreadPoolExecutor thread.

Call-graph context (mem0ai 2.0.6, why sub-segments matter):
- one add_raw   = 1 content embed + lemmatize(spaCy) + qdrant insert +
                  SQLite history + extract_entities(spaCy full parse) +
                  PER-ENTITY serial embed + entity_store search/upsert
                  (upstream main.py:502-541 `_upsert_entity`)
- one search    = lemmatize + extract_entities (both spaCy) + query embed
                  + entity embed_batch + semantic/keyword qdrant search +
                  per-entity entity_store search (main.py:1477-)
The wrapper times only actual embedder HTTP calls (key 'embed'); the
store/entity brackets live in patched_mem0_memory._raw_insert.

No mem0 imports here — safe to import from the env on mock-only machines.
"""
from __future__ import annotations

import threading
import time
from typing import Any

_TL = threading.local()


def note(key: str, secs: float, n: int = 1) -> None:
    """Accumulate `secs` under `key` for the current thread."""
    buckets = getattr(_TL, "buckets", None)
    if buckets is None:
        buckets = _TL.buckets = {}
    prev_s, prev_n = buckets.get(key, (0.0, 0))
    buckets[key] = (prev_s + secs, prev_n + n)


def pop() -> dict[str, tuple[float, int]]:
    """Return and clear the current thread's accumulated sub-timings."""
    buckets = getattr(_TL, "buckets", None)
    if not buckets:
        return {}
    _TL.buckets = {}
    return buckets


def wrap_embedding_model(memory_obj: Any) -> None:
    """Wrap ``memory_obj.embedding_model.embed`` with wall-clock timing.

    Idempotent; silently a no-op when the object has no embedding_model
    (MockMemory) or anything about the wrap fails — instrumentation must
    never break the episode.
    """
    try:
        model = getattr(memory_obj, "embedding_model", None)
        if model is None or getattr(model, "_rl4mem_wrapped", False):
            return
        original = model.embed

        def _timed_embed(text, memory_action=None, *args, **kwargs):
            start = time.monotonic()
            result = original(text, memory_action, *args, **kwargs)
            note("embed", time.monotonic() - start)
            return result

        _timed_embed._rl4mem_wrapped = True  # type: ignore[attr-defined]
        model.embed = _timed_embed
        original_batch = getattr(model, "embed_batch", None)
        if original_batch is not None:
            def _timed_embed_batch(texts, memory_action="add", *args, **kwargs):
                start = time.monotonic()
                result = original_batch(texts, memory_action, *args, **kwargs)
                # One HTTP round-trip regardless of batch width — n=1 keeps
                # the *_embed_n metric an honest round-trip counter.
                note("embed", time.monotonic() - start)
                return result

            model.embed_batch = _timed_embed_batch
        model._rl4mem_wrapped = True
    except Exception:
        pass
