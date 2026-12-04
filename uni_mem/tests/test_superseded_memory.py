"""Tests for superseded-version recall (``reanswer_include_superseded``).

An ``update_memory`` OVERWRITES the memory text, and every evidence-indexed
recall (``_compute_qa_reanswer`` and ``PhasedEvIndexEnv._evidence_indexed_memories``)
only ever sees the CURRENT text. So a memory written correctly from a gold chunk
and later clobbered reads as a write-side miss. The switch keeps the overwritten
text on the memory's own payload metadata and augments both recalls with it.

Covered here:
- ``_merge_superseded`` (the patched-mem0 write half, skipped without mem0ai);
- ``MockMemory.update``'s mirror of the same semantics;
- ``_superseded_entries`` (the read half: payload -> answerer rows);
- both consumers end-to-end over MockMemory;
- the OFF default staying byte-identical, in the merge, in the env, and in the
  workflow-args projection.
"""
from __future__ import annotations

import functools

import pytest

from uni_mem.environments.agentic_memory_env import (
    AgenticMemoryEnv,
    _superseded_entries,
)
from uni_mem.environments.phased_evindex_env import PhasedEvIndexEnv
from uni_mem.rewards.memory_reward import memory_reward_fn
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.tools.memory_tools import TOOL_MAP
from uni_mem.tools.mock_mem0 import (
    MockMemory,
    _SUPERSEDED_FLAG_KEY as SUPERSEDED_FLAG_KEY,
    _SUPERSEDED_KEY as SUPERSEDED_KEY,
)


# --------------------------------------------------------------- fixtures


class ConcatAnswerer:
    """Join every memory's text, so a test can assert on set MEMBERSHIP.

    The evindex fixture's echo-first-memory answerer can't distinguish "the old
    version was added" from "the old version happened to sort first".
    """

    def synthesize(self, question, memories, reference_date=""):
        if not memories:
            return "(no memory)"
        return " | ".join(str(m.get("memory", "")) for m in memories)


class FakeJudge:
    """Verdict = does any gold answer appear in pred (case-insensitive)."""

    def judge(self, *, question, reference, pred, evidence, category):
        pl = str(pred).lower()
        return any(str(g).lower() in pl for g in reference)


def _tc(name, **args):
    return {"function": {"name": name, "arguments": args}}


# Two single-turn sessions => with ingestion_chunk_size=1, D1:1 is chunk 0 and
# D2:1 is chunk 1. The QA's evidence is D1:1, so chunk 0 is the gold chunk.
_QA = [{
    "question": "What tea does Alice like?",
    "answer": ["jasmine"],
    "category": "1",
    "evidence": ["D1:1"],
}]

_GOOD = "Alice prefers jasmine tea."
_CLOBBER = "Bob lives in Berlin."


def _task():
    return {
        "conversation_id": "superseded_test",
        "conversation": [
            {"role": "user", "content": _GOOD,
             "session_id": 1, "date": "2024-01-01", "dia_id": "D1:1"},
            {"role": "user", "content": _CLOBBER,
             "session_id": 2, "date": "2024-01-02", "dia_id": "D2:1"},
        ],
        "qa_pairs": _QA,
        "data_source": "locomo",
    }


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.set_defer_cleanup(False)
    Mem0Factory.reset_all()


def _new_env(env_cls=PhasedEvIndexEnv, **kwargs):
    reward_fn = functools.partial(memory_reward_fn, bonus_weight=0.0, exclude_categories=())
    cfg = {
        **_task(),
        "tool_map": TOOL_MAP,
        "reward_fn": reward_fn,
        "exclude_categories": [],
        "external_answerer": ConcatAnswerer(),
        "reward_judge": FakeJudge(),
        "strict_agentic_protocol": False,
        "ingestion_chunk_size": 1,
        **kwargs,
    }
    return env_cls.from_dict(cfg)


def _only_memory_id(env):
    """The single memory id in this episode's store."""
    mem = Mem0Factory.get_or_create(env.run_id)
    rows = mem.get_all(filters={"run_id": env.run_id}, top_k=100)["results"]
    assert len(rows) == 1, rows
    return rows[0]["id"]


def _write_then_clobber(env):
    """chunk 0: write the correct memory. chunk 1: overwrite it with junk."""
    env.reset()
    env.step([_tc("create_memory", content=_GOOD)])
    mid = _only_memory_id(env)
    env.step([_tc("finish_event")])           # -> chunk 1
    env.step([_tc("update_memory", memory_id=mid, content=_CLOBBER)])
    return mid


# ------------------------------------------------ write half: _merge_superseded

# ``_merge_superseded`` lives on the mem0 subclass, so these run on the A800 only
# (macOS/Windows dev boxes have no mem0ai). The MockMemory mirror below covers the
# same semantics locally; ``test_mock_and_patched_constants_agree`` pins the two
# key names together so the duplication can't drift silently.
try:  # noqa: SIM105
    import mem0  # noqa: F401
    _HAS_MEM0 = True
except ImportError:
    _HAS_MEM0 = False

requires_mem0 = pytest.mark.skipif(not _HAS_MEM0, reason="mem0ai not installed")


def _merge():
    from uni_mem.tools.patched_mem0_memory import _merge_superseded

    return _merge_superseded


@requires_mem0
def test_mock_and_patched_constants_agree():
    """The key names are duplicated across three modules (mock_mem0 can't import
    patched_mem0_memory without dragging in mem0ai). Pin them together."""
    from uni_mem.tools import patched_mem0_memory as pm
    from uni_mem.environments import agentic_memory_env as ame

    assert pm.SUPERSEDED_FLAG_KEY == SUPERSEDED_FLAG_KEY == ame._SUPERSEDED_FLAG_KEY
    assert pm.SUPERSEDED_KEY == SUPERSEDED_KEY == ame._SUPERSEDED_KEY


@requires_mem0
def test_merge_superseded_is_a_noop_without_the_flag():
    """THE REGRESSION RED LINE: no flag -> the metadata dict is untouched."""
    _merge_superseded = _merge()
    payload = {"data": "old text", "created_at": "2024-01-01T00:00:00"}
    incoming = {"chunk_idx": 3, "chunk_lineage": [1, 3]}
    assert _merge_superseded(payload, incoming, "new text") == incoming
    # ... including when the payload already carries history from an earlier run.
    payload[SUPERSEDED_KEY] = [{"memory": "older"}]
    assert _merge_superseded(payload, incoming, "new text") == incoming
    # An explicitly-off flag is popped, never stored.
    off = {**incoming, SUPERSEDED_FLAG_KEY: 0}
    assert _merge_superseded(payload, off, "new text") == incoming


@requires_mem0
def test_merge_superseded_records_the_overwritten_text():
    _merge_superseded = _merge()
    payload = {
        "data": _GOOD,
        "created_at": "2024-01-01T00:00:00",
        "updated_at": "2024-01-01T00:00:00",
    }
    out = _merge_superseded(payload, {SUPERSEDED_FLAG_KEY: 2}, _CLOBBER)
    assert out[SUPERSEDED_KEY] == [{
        "memory": _GOOD,
        "created_at": "2024-01-01T00:00:00",
        "updated_at": "2024-01-01T00:00:00",
    }]
    # The flag itself must never reach the stored payload.
    assert SUPERSEDED_FLAG_KEY not in out


@requires_mem0
def test_merge_superseded_inherits_and_truncates_to_keep_n():
    _merge_superseded = _merge()
    payload = {
        "data": "v3",
        SUPERSEDED_KEY: [{"memory": "v1"}, {"memory": "v2"}],
    }
    out = _merge_superseded(payload, {SUPERSEDED_FLAG_KEY: 2}, "v4")
    # Oldest dropped, most recent two kept, chronological order preserved.
    assert [e["memory"] for e in out[SUPERSEDED_KEY]] == ["v2", "v3"]


@requires_mem0
def test_merge_superseded_skips_noop_and_duplicate_overwrites():
    _merge_superseded = _merge()
    # Same text in and out -> nothing worth recording.
    same = _merge_superseded({"data": "v1"}, {SUPERSEDED_FLAG_KEY: 2}, "v1")
    assert SUPERSEDED_KEY not in same
    # Text already recorded -> not appended twice.
    payload = {"data": "v1", SUPERSEDED_KEY: [{"memory": "v1"}]}
    out = _merge_superseded(payload, {SUPERSEDED_FLAG_KEY: 2}, "v2")
    assert [e["memory"] for e in out[SUPERSEDED_KEY]] == ["v1"]


@requires_mem0
def test_merge_superseded_tolerates_a_missing_previous_text():
    """A payload with no ``data`` (shouldn't happen, but must not raise)."""
    _merge_superseded = _merge()
    out = _merge_superseded({}, {SUPERSEDED_FLAG_KEY: 2}, "v2")
    assert SUPERSEDED_KEY not in out


# ------------------------------------------------ write half: MockMemory mirror


def test_mock_memory_mirrors_the_merge_semantics():
    mem = MockMemory()
    mid = mem.add_raw("v1", run_id="r", metadata={"chunk_lineage": [0]})["id"]

    # No flag -> no history recorded (default path unchanged).
    mem.update(mid, "v2", metadata={"chunk_lineage": [1]})
    assert SUPERSEDED_KEY not in (mem.get(mid).get("metadata") or {})

    # Flag armed -> the overwritten text is kept, and the flag is not stored.
    mem.update(mid, "v3", metadata={"chunk_lineage": [2], SUPERSEDED_FLAG_KEY: 2})
    meta = mem.get(mid)["metadata"]
    assert [e["memory"] for e in meta[SUPERSEDED_KEY]] == ["v2"]
    assert SUPERSEDED_FLAG_KEY not in meta

    # Accumulates, then truncates to keep_n.
    mem.update(mid, "v4", metadata={SUPERSEDED_FLAG_KEY: 2})
    mem.update(mid, "v5", metadata={SUPERSEDED_FLAG_KEY: 2})
    meta = mem.get(mid)["metadata"]
    assert [e["memory"] for e in meta[SUPERSEDED_KEY]] == ["v3", "v4"]
    # Lineage merging is unaffected by the new branch.
    assert meta["chunk_lineage"] == [0, 1, 2]


# ------------------------------------------------- read half: _superseded_entries


def test_superseded_entries_builds_answerer_ready_rows():
    rows = _superseded_entries([{
        "id": "m1",
        "memory": _CLOBBER,
        "metadata": {SUPERSEDED_KEY: [
            {"memory": _GOOD, "created_at": "2024-01-01T00:00:00",
             "updated_at": "2024-01-01T00:00:00"},
        ]},
    }])
    assert rows == [{
        "id": "m1#sup0",
        "memory": _GOOD,
        "created_at": "2024-01-01T00:00:00",
        "updated_at": "2024-01-01T00:00:00",
    }]


def test_superseded_entries_dedups_against_current_and_itself():
    # A version whose text equals a CURRENT memory adds nothing.
    assert _superseded_entries([
        {"id": "m1", "memory": "x", "metadata": {SUPERSEDED_KEY: [{"memory": "x"}]}},
    ]) == []
    # The same old text on two memories is emitted once.
    rows = _superseded_entries([
        {"id": "m1", "memory": "a", "metadata": {SUPERSEDED_KEY: [{"memory": "old"}]}},
        {"id": "m2", "memory": "b", "metadata": {SUPERSEDED_KEY: [{"memory": "old"}]}},
    ])
    assert [r["memory"] for r in rows] == ["old"]


def test_superseded_entries_ignores_malformed_shapes():
    assert _superseded_entries([]) == []
    assert _superseded_entries(["not a dict"]) == []
    assert _superseded_entries([{"id": "m1", "memory": "a"}]) == []            # no metadata
    assert _superseded_entries([{"id": "m1", "metadata": {}}]) == []           # no field
    assert _superseded_entries([
        {"id": "m1", "memory": "a", "metadata": {SUPERSEDED_KEY: "nope"}},     # not a list
    ]) == []
    assert _superseded_entries([
        {"id": "m1", "memory": "a", "metadata": {SUPERSEDED_KEY: [None, {}, {"memory": ""}]}},
    ]) == []


# ------------------------------------------- consumer 1: stage A (PhasedEvIndexEnv)


def test_stage_a_scores_zero_when_a_good_write_is_clobbered():
    """Baseline (switch OFF): the evidence chunk indexes the memory, but the
    recall returns its CURRENT (clobbered) text, so the gold answer is gone."""
    env = _new_env()
    _write_then_clobber(env)
    _, _, done, info = env.step([_tc("finish_event")])
    assert done
    assert info["metadata"]["per_qa_A_fixed"] == [0.0]


def test_stage_a_recovers_the_clobbered_write_when_enabled():
    """Switch ON: the overwritten text rides along, so the answerer can answer."""
    env = _new_env(reanswer_include_superseded=True, superseded_keep_n=2)
    _write_then_clobber(env)
    _, _, done, info = env.step([_tc("finish_event")])
    assert done
    assert info["metadata"]["per_qa_A_fixed"] == [1.0]


def test_stage_a_still_scores_zero_when_nothing_was_written():
    """The switch AUGMENTS a non-empty recall; it can never make an empty
    evidence-chunk set non-empty (the P0 index-miss = write-miss decision)."""
    env = _new_env(reanswer_include_superseded=True)
    env.reset()
    env.step([_tc("finish_event")])
    _, _, done, info = env.step([_tc("finish_event")])
    assert done
    assert info["metadata"]["per_qa_A_fixed"] == [0.0]


def test_stage_a_keep_n_zero_behaves_like_off():
    env = _new_env(reanswer_include_superseded=True, superseded_keep_n=0)
    _write_then_clobber(env)
    _, _, done, info = env.step([_tc("finish_event")])
    assert done
    assert info["metadata"]["per_qa_A_fixed"] == [0.0]


# --------------------------------------- consumer 2: stage B (_compute_qa_reanswer)


def _reanswer_verdict(**kwargs):
    """Drive the base env through write→clobber, then ask for the re-answer.

    ``_compute_qa_reanswer`` is the query-side consumer; it is gated on a WRONG
    agentic verdict, which we pass explicitly rather than staging a query event.
    """
    env = _new_env(env_cls=AgenticMemoryEnv, query_reanswer_gate=True, **kwargs)
    _write_then_clobber(env)
    env.qa_index = 0
    return env._compute_qa_reanswer(gate_A=0.0)


def test_stage_b_reanswer_fails_on_a_clobbered_write_by_default():
    # 0.0 = "re-answering over the gold-evidence memories still failed" — which
    # the clobber makes true, even though the chunk-0 write was correct.
    assert _reanswer_verdict() == 0.0


def test_stage_b_reanswer_recovers_the_clobbered_write_when_enabled():
    assert _reanswer_verdict(reanswer_include_superseded=True) == 1.0


# -------------------------------------------------------------- OFF-path parity


def test_env_defaults_leave_the_switch_off():
    env = _new_env(env_cls=AgenticMemoryEnv)
    assert env.reanswer_include_superseded is False
    assert env.superseded_keep_n == 2   # budget default; inert while the switch is off


def test_update_metadata_carries_no_flag_when_off():
    """The armed flag must not appear on a stored memory under the OFF default."""
    env = _new_env(env_cls=AgenticMemoryEnv)
    _write_then_clobber(env)
    mem = Mem0Factory.get_or_create(env.run_id)
    row = mem.get_all(filters={"run_id": env.run_id}, top_k=10)["results"][0]
    meta = row.get("metadata") or {}
    assert SUPERSEDED_FLAG_KEY not in meta
    assert SUPERSEDED_KEY not in meta


def test_build_workflow_args_env_args_unchanged_when_off():
    """Projection parity: the OFF default must not add a single env_args key."""
    from uni_mem.harness.builder import build_harness
    from uni_mem.workflow.build_args import build_workflow_args

    built = build_harness("v4_3", mode="rl")
    base = build_workflow_args(built, mem0_config=None, max_steps=10)
    off = build_workflow_args(
        built, mem0_config=None, max_steps=10,
        reanswer_include_superseded=False, superseded_keep_n=2,
    )
    assert off["env_args"] == base["env_args"]

    on = build_workflow_args(
        built, mem0_config=None, max_steps=10,
        reanswer_include_superseded=True, superseded_keep_n=3,
    )
    assert on["env_args"]["reanswer_include_superseded"] is True
    assert on["env_args"]["superseded_keep_n"] == 3
    # Env-only knob: the workflow itself gets no new key.
    assert set(on) == set(base)


def test_full_renderer_guard_rejects_the_switch():
    """The versions ride payload metadata, which the 'full' renderer JSON-dumps
    into the model prompt — that pairing must fail loudly at startup."""
    from uni_mem.entry.train_memory_agent import _check_superseded_render

    class _Built:
        version = "vX"
        env_args = {"search_render": "full"}

    # OFF is always allowed, whatever the renderer.
    _check_superseded_render(_Built(), False)
    with pytest.raises(ValueError, match="search_render"):
        _check_superseded_render(_Built(), True)

    class _Compact(_Built):
        env_args = {"search_render": "compact"}

    _check_superseded_render(_Compact(), True)
