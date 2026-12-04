"""Tests for the P0 mem0-aligned retrieval pass wiring in ``run_eval``.

Pure-python — no rllm / vLLM / openai / real mem0 needed. We use ``MockMemory``
via ``Mem0Factory.use_mock(True)``, a fake answerer, and SimpleNamespace
trajectories (mirroring tests/test_eval_report.py).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from uni_mem.eval.legacy_runner import (
    _mem0_aligned_records,
    _run_ids_from_trajectories,
    _write_run_manifest,
)
from uni_mem.tools.mem0_factory import Mem0Factory


@pytest.fixture(autouse=True)
def _clean_factory():
    Mem0Factory.reset_all()
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


class _FakeAnswerer:
    """Stand-in for ExternalAnswerer; echoes a fixed answer, records calls."""

    def __init__(self, answer: str = "jasmine tea"):
        self.answer = answer
        self.calls: list[tuple] = []

    def synthesize(self, question, memories, *, reference_date=""):
        self.calls.append((question, list(memories), reference_date))
        return self.answer


def _step(info: dict) -> SimpleNamespace:
    return SimpleNamespace(info=info, done=True)


def _traj(run_id, *, in_metadata=True, conversation_id="c", qa_pairs=None):
    if run_id is None:
        info = {"metadata": {}}
    elif in_metadata:
        info = {"metadata": {"run_id": run_id}}
    else:
        info = {"metadata": {}, "run_id": run_id}  # fallback channel
    return SimpleNamespace(
        steps=[_step(info)],
        task={"conversation_id": conversation_id, "qa_pairs": qa_pairs or []},
    )


# ---------------------------------------------------------- run_id recovery


def test_run_ids_from_trajectories_metadata_and_fallback():
    trajs = [
        _traj("r0"),                       # metadata channel
        _traj("r1", in_metadata=False),    # top-level info fallback
        _traj(None),                       # no run_id
        SimpleNamespace(steps=[], task={}),  # no steps
    ]
    assert _run_ids_from_trajectories(trajs) == ["r0", "r1", None, None]


# ---------------------------------------------------------- deferred cleanup


def test_defer_cleanup_keeps_store_until_cleanup_all():
    Mem0Factory.set_defer_cleanup(True)
    mem = Mem0Factory.get_or_create("r0")
    mem.add_raw("Caroline likes jasmine tea", run_id="r0",
                metadata={"created_at": "2023-05-01T00:00:00+00:00"})

    # cleanup() must be a no-op while deferring.
    Mem0Factory.cleanup("r0")
    assert "r0" in Mem0Factory.active_run_ids()
    assert Mem0Factory.get_or_create("r0").search(
        query="tea", filters={"run_id": "r0"}, top_k=10
    )["results"], "store should still be searchable after deferred cleanup"

    # cleanup_all() does the real teardown regardless of the flag.
    Mem0Factory.cleanup_all()
    assert Mem0Factory.active_run_ids() == []


def test_cleanup_not_deferred_by_default():
    mem = Mem0Factory.get_or_create("r0")
    mem.add_raw("x", run_id="r0")
    Mem0Factory.cleanup("r0")
    assert "r0" not in Mem0Factory.active_run_ids()


# ---------------------------------------------------------- mem0-aligned pass


def _qa(q, ans, cat):
    return {"question": q, "answer": ans, "category": cat}


def test_mem0_aligned_records_over_existing_store():
    Mem0Factory.set_defer_cleanup(True)
    mem = Mem0Factory.get_or_create("r0")
    mem.add_raw("Caroline likes jasmine tea", run_id="r0",
                metadata={"created_at": "2023-05-01T00:00:00+00:00"})

    tasks = [{
        "conversation_id": "c0",
        "reference_date": "2023-05-10",
        "qa_pairs": [
            _qa("What tea does Caroline like?", ["jasmine tea"], 1),
            _qa("adversarial", ["x"], 5),  # excluded
        ],
    }]
    answerer = _FakeAnswerer("jasmine tea")

    records, failures = _mem0_aligned_records(
        tasks, ["r0"],
        answerer=answerer, top_k=200, exclude_categories=[5], max_pred_len=200,
    )

    assert failures == 0
    assert len(records) == 1  # cat=5 skipped
    rec = records[0]
    assert rec.conversation_id == "c0"
    assert rec.qa_index == 0
    assert rec.f1 == pytest.approx(1.0)
    assert rec.retrieved_memories, "should carry the retrieved memory for debugging"
    # answerer saw the original question + retrieved memories.
    assert answerer.calls and answerer.calls[0][0] == "What tea does Caroline like?"


def test_mem0_aligned_records_skips_missing_run_id():
    tasks = [{"conversation_id": "c0", "qa_pairs": [_qa("q", ["a"], 1)]}]
    records, failures = _mem0_aligned_records(
        tasks, [None], answerer=_FakeAnswerer(), top_k=200,
        exclude_categories=[5], max_pred_len=200,
    )
    assert records == [] and failures == 0


def test_mem0_aligned_records_concurrency_preserves_order():
    """qa_concurrency>1 must yield byte-identical records (count, qa_index order,
    f1/conversation_id) to the serial path — the ThreadPool result is sorted by qi."""
    Mem0Factory.set_defer_cleanup(True)
    mem = Mem0Factory.get_or_create("r0")
    mem.add_raw("Caroline likes jasmine tea", run_id="r0",
                metadata={"created_at": "2023-05-01T00:00:00+00:00"})

    # 5 scorable QAs (+ one excluded cat=5 in the middle) so kept>1 forces the pool.
    tasks = [{
        "conversation_id": "c0",
        "reference_date": "2023-05-10",
        "qa_pairs": [
            _qa("q0", ["jasmine tea"], 1),
            _qa("q1", ["jasmine tea"], 2),
            _qa("adversarial", ["x"], 5),  # excluded → must not appear either way
            _qa("q3", ["jasmine tea"], 3),
            _qa("q4", ["jasmine tea"], 4),
            _qa("q5", ["jasmine tea"], 1),
        ],
    }]

    def _run(concurrency):
        return _mem0_aligned_records(
            tasks, ["r0"],
            answerer=_FakeAnswerer("jasmine tea"),
            top_k=200, exclude_categories=[5], max_pred_len=200,
            qa_concurrency=concurrency,
        )

    serial, serial_fail = _run(1)
    parallel, parallel_fail = _run(4)

    assert serial_fail == parallel_fail == 0
    # cat=5 dropped, the other 5 kept and in original qa_index order.
    assert [r.qa_index for r in serial] == [0, 1, 3, 4, 5]
    assert [r.qa_index for r in parallel] == [r.qa_index for r in serial]
    assert [r.conversation_id for r in parallel] == [r.conversation_id for r in serial]
    assert [r.f1 for r in parallel] == [r.f1 for r in serial]


# ---------------------------------------------------------- manifest


def test_write_run_manifest(tmp_path):
    tasks = [
        {"conversation_id": "c0", "qa_pairs": []},
        {"conversation_id": "c1", "qa_pairs": []},
    ]
    args = SimpleNamespace(
        dataset="locomo", split="test", mem0_config=None,
        collection_name=None, mem0_aligned_top_k=200,
    )
    path = _write_run_manifest(tmp_path, tasks, ["r0", None], args)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["dataset"] == "locomo"
    # None run_id is dropped from entries.
    assert data["entries"] == [{"conversation_id": "c0", "run_id": "r0"}]
