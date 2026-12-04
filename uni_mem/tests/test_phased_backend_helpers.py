"""Unit tests for the phased backend's pure helpers (``phased_backend_ext``).

``index_batch_conversations`` (recover {conv_id: turns} from a DataProto-shaped
batch) and ``pool_build_tasks`` (deterministic phase-stamped pool-build task
dicts) are import-free of rllm — run locally. The two-phase generate_episodes /
engine drive is box-only and not exercised here.
"""
from __future__ import annotations

from types import SimpleNamespace

from uni_mem.environments.phased_memory_env import (
    PHASE_POOL_BUILD,
    PHASE_STAMP_FIELD,
    POOL_RUN_ID_STAMP_FIELD,
)
from uni_mem.trainer.phased_backend_ext import (
    STORE_ALT_INGEST_STEPS_KEY,
    STORE_ALT_QUERY_STEPS_KEY,
    STORE_POOL_PREFIX_KEY,
    _phased_store_cfg,
    index_batch_conversations,
    pool_build_tasks,
)


def _batch(tasks):
    """The REAL rllm 0.3.0-pre batch: a plain ``list[dict]`` of dataset rows with
    ``conversation_id`` / ``conversation`` at the TOP LEVEL (the same object the
    workflow reads via ``task.get("conversation_id")``). ``generate_episodes`` is
    handed this directly — NOT a verl DataProto."""
    return list(tasks)


def _dataproto_batch(**columns):
    """FALLBACK shape: a verl-native DataProto whose ``non_tensor_batch`` keeps each
    dataset column as its own parallel list. ``generate_episodes`` does not receive
    this in 0.3.0-pre, but the indexer keeps a column-zip fallback for other API
    surfaces — this fixture locks that path."""
    return SimpleNamespace(non_tensor_batch=dict(columns))


def test_index_dedups_by_conversation_id():
    conv_a = [{"role": "user", "content": "a"}]
    conv_b = [{"role": "user", "content": "b"}]
    batch = _batch([
        {"conversation_id": "c1", "conversation": conv_a},
        {"conversation_id": "c1", "conversation": conv_a},  # sibling → same conv
        {"conversation_id": "c2", "conversation": conv_b},
    ])
    idx = index_batch_conversations(batch)
    assert set(idx) == {"c1", "c2"}
    assert idx["c1"] == conv_a
    assert idx["c2"] == conv_b


def test_index_skips_rows_missing_conversation():
    batch = _batch([
        {"conversation_id": "c1"},                 # no conversation → skip
        {"conversation": [{"role": "user"}]},       # no id → skip
        {"conversation_id": "c3", "conversation": [{"role": "user", "content": "x"}]},
    ])
    idx = index_batch_conversations(batch)
    assert set(idx) == {"c3"}


def test_index_tolerates_json_string_rows():
    """A batch row can arrive JSON-serialised (parquet round-trip); the indexer must
    json.loads it, else every row is skipped → empty pools."""
    import json

    conv = [{"role": "user", "content": "x"}]
    batch = _batch([
        json.dumps({"conversation_id": "c1", "conversation": conv}),  # JSON string
        {"conversation_id": "c2", "conversation": conv},               # plain dict
        "not json at all",                                              # garbage → skip
    ])
    idx = index_batch_conversations(batch)
    assert set(idx) == {"c1", "c2"}
    assert idx["c1"] == conv


def test_index_reads_task_objects_via_metadata():
    """The ``as_tasks=True`` path wraps each row in a ``Task`` whose dict lives in
    ``.metadata`` — the indexer must unwrap it (rl4memory uses the dict path, but
    the guard keeps this shape working too)."""
    conv = [{"role": "user", "content": "x"}]
    task_obj = SimpleNamespace(metadata={"conversation_id": "c1", "conversation": conv})
    idx = index_batch_conversations(_batch([task_obj]))
    assert idx == {"c1": conv}


def test_index_reads_batch_with_data_attr():
    """A batch object exposing ``.data`` as the row list is iterated as rows."""
    conv = [{"role": "user", "content": "x"}]
    batch = SimpleNamespace(data=[{"conversation_id": "c1", "conversation": conv}])
    assert index_batch_conversations(batch) == {"c1": conv}


def test_index_empty_when_no_rows():
    assert index_batch_conversations(_batch([])) == {}
    assert index_batch_conversations(SimpleNamespace()) == {}
    assert index_batch_conversations(SimpleNamespace(non_tensor_batch=None)) == {}


def test_index_dataproto_fallback_parallel_columns():
    """FALLBACK: a verl DataProto exposes each dataset column as its own
    ``non_tensor_batch`` key (flat parallel lists). The indexer must zip the i-th
    cell of every column into a per-row task."""
    conv_a = [{"role": "user", "content": "a"}]
    conv_b = [{"role": "user", "content": "b"}]
    batch = _dataproto_batch(
        conversation_id=["c1", "c1", "c2"],  # 8-sibling dedup collapses c1
        conversation=[conv_a, conv_a, conv_b],
        data_source=["locomo", "locomo", "locomo"],
    )
    idx = index_batch_conversations(batch)
    assert set(idx) == {"c1", "c2"}
    assert idx["c1"] == conv_a
    assert idx["c2"] == conv_b


def test_index_dataproto_fallback_json_string_cells():
    """A DataProto ``conversation`` cell may arrive JSON-encoded (parquet
    round-trip); the per-cell coerce must json.loads it."""
    import json

    conv = [{"role": "user", "content": "x"}]
    batch = _dataproto_batch(
        conversation_id=["c1"],
        conversation=[json.dumps(conv)],  # JSON-string cell
    )
    idx = index_batch_conversations(batch)
    assert idx == {"c1": conv}


def test_index_empty_dict_non_tensor_batch():
    """An empty non_tensor_batch dict → 0 conversations, no crash (prints a diag)."""
    assert index_batch_conversations(SimpleNamespace(non_tensor_batch={})) == {}


def test_pool_build_tasks_deterministic_stamps():
    conv_index = {"c1": [{"role": "user", "content": "hi"}]}
    tasks = pool_build_tasks(conv_index, epoch=3, prefix="pool")
    assert len(tasks) == 1
    t = tasks[0]
    assert t["conversation_id"] == "c1"
    assert t["qa_pairs"] == []                          # no QA in a pool build
    assert t[PHASE_STAMP_FIELD] == PHASE_POOL_BUILD
    assert t[POOL_RUN_ID_STAMP_FIELD] == "pool_c1_3"    # deterministic run_id
    assert t["conversation"] == conv_index["c1"]


def test_phased_store_cfg_reads_store():
    """ni/nq/prefix come off the cross-episode Store (written by the entry), NOT
    env vars — the Store rides the same by-value Ray serialisation as workflow_args."""
    from uni_mem._shim import Store

    store = Store()
    store.set(STORE_ALT_INGEST_STEPS_KEY, 3)
    store.set(STORE_ALT_QUERY_STEPS_KEY, 2)
    store.set(STORE_POOL_PREFIX_KEY, "mypool")
    cfg = _phased_store_cfg(store)
    assert cfg["alt_ingest_steps"] == 3
    assert cfg["alt_query_steps"] == 2
    assert cfg["pool_run_id_prefix"] == "mypool"


def test_phased_store_cfg_defaults_without_store():
    # No store (local tests / pre-plumb) → safe alternating 1:1 defaults.
    cfg = _phased_store_cfg(None)
    assert cfg["alt_ingest_steps"] == 1
    assert cfg["alt_query_steps"] == 1
    assert cfg["pool_run_id_prefix"] == "pool"


def test_phased_store_cfg_floors_at_1():
    from uni_mem._shim import Store

    store = Store()
    store.set(STORE_ALT_INGEST_STEPS_KEY, 0)
    store.set(STORE_ALT_QUERY_STEPS_KEY, 0)
    cfg = _phased_store_cfg(store)
    assert cfg["alt_ingest_steps"] == 1
    assert cfg["alt_query_steps"] == 1
