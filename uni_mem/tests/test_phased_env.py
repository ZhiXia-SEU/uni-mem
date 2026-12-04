"""Env-level tests for ``PhasedAgenticMemoryEnv`` (phased GRPO training).

Uses MockMemory (no real mem0/qdrant), a fake external answerer, and a fake
reward judge to exercise the phased seams locally:
- fixed-query recipe + A_fixed (index-parallel, excluded→None, top_k=query limit)
- ingest-only fixed-query-only finish (no model turns, agentic verdict None)
- query-only skip-ingestion reset onto a shared pool (no pool teardown)
- pool-build reset (sampled_qa==[] → clean no_qa finish)
- terminal metadata carries per_qa_A_fixed; avg_A_* scalars flattened / omitted
"""
from __future__ import annotations

import functools

import pytest

from uni_mem.environments.phased_memory_env import (
    PHASE_POOL_BUILD,
    PHASE_STAMP_FIELD,
    POOL_RUN_ID_STAMP_FIELD,
    PhasedAgenticMemoryEnv,
)
from uni_mem.rewards.memory_reward import memory_reward_fn
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.tools.memory_tools import TOOL_MAP
from uni_mem.workflow.keys import VALIDATE_FIELD


# --------------------------------------------------------------------- fakes

class FakeAnswerer:
    """Deterministic answerer: echoes the top retrieved memory text (or empty)."""

    def synthesize(self, question, memories, reference_date=""):
        if memories:
            return str(memories[0].get("memory", ""))
        return "(no memory)"


class FakeJudge:
    """Verdict = does the gold answer substring appear in pred (case-insensitive)."""

    def __init__(self):
        self.calls = 0

    def judge(self, *, question, reference, pred, evidence, category):
        self.calls += 1
        pl = str(pred).lower()
        return any(str(g).lower() in pl for g in reference)


def _tc(name, **args):
    return {"function": {"name": name, "arguments": args}}


def _task(qa_pairs):
    return {
        "conversation_id": "phased_test",
        "conversation": [
            {"role": "user", "content": "Alice prefers jasmine tea.",
             "session_id": 1, "date": "2024-01-01"},
            {"role": "assistant", "content": "Noted.",
             "session_id": 1, "date": "2024-01-01"},
        ],
        "qa_pairs": qa_pairs,
        "data_source": "locomo",
    }


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.set_defer_cleanup(False)
    Mem0Factory.reset_all()


def _new_env(qa_pairs, *, judge=None, answerer=None, **kwargs):
    reward_fn = functools.partial(memory_reward_fn, bonus_weight=0.0, exclude_categories=())
    cfg = {
        **_task(qa_pairs),
        "tool_map": TOOL_MAP,
        "reward_fn": reward_fn,
        "exclude_categories": [],
        "external_answerer": answerer if answerer is not None else FakeAnswerer(),
        "reward_judge": judge if judge is not None else FakeJudge(),
        "strict_agentic_protocol": False,
        **kwargs,
    }
    return PhasedAgenticMemoryEnv.from_dict(cfg)


# ------------------------------------------------------- ingest-only fixed query

def test_ingest_only_fixed_query_finish_no_model_turns():
    """After the last ingest chunk, ingest-only training answers every QA by the
    fixed recipe (no answer_query / memory_search turns) and finishes."""
    env = _new_env(
        [{"question": "What tea does Alice like?", "answer": ["jasmine"], "category": "1"}],
    )
    env.reset()  # no stamp → _current_phase falls back to INGEST
    # Write the memory, then finish the (single) ingest event → triggers the
    # fixed-query-only finish (report_agentic_query defaults False).
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    obs, reward, done, info = env.step([_tc("finish_event")])
    assert done, "ingest-only should finish after fixed-query answering all QAs"
    md = info["metadata"]
    # Fixed verdict computed (jasmine memory retrievable), agentic verdict absent.
    assert md["per_qa_A_fixed"] == [1.0]
    assert env._qa_A_agentic == [None]
    # avg_A_fixed flattened; avg_A_agentic omitted (no non-None samples).
    assert info.get("avg_A_fixed") == 1.0
    assert info.get("avg_A_fixed_strict") == 1.0
    assert "avg_A_agentic" not in info
    assert info.get("agentic_fixed_query_calls") == 1


def test_ingest_fixed_query_reward_no_crash_under_judge_outcome():
    """The REAL phased run bakes ``use_judge_outcome=True`` (USE_JUDGE_OUTCOME=1 →
    guard_phased_config). On the ingest-only fixed-query path the reward fn reads
    ``qa_A`` — which must NOT be all-None, or its fail-loud raises ValueError
    (n_scored>0, n_judged=0), gets swallowed by memory_env's reward-except
    (reward_error_flag=1.0), and starves ingest credit → no gradient. The fixed
    verdict IS the verdict of the submitted (fixed) answer, so it rides _qa_A."""
    reward_fn = functools.partial(
        memory_reward_fn, bonus_weight=0.0, exclude_categories=(), use_judge_outcome=True,
    )
    env = _new_env(
        [{"question": "What tea does Alice like?", "answer": ["jasmine"], "category": "1"}],
        reward_fn=reward_fn,
    )
    env.reset()
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    _, _, done, info = env.step([_tc("finish_event")])
    assert done
    md = info["metadata"]
    # No reward crash: the fail-loud did not fire because _qa_A carries the fixed
    # verdict (non-None on the scored QA).
    assert md.get("reward_error_flag") == 0.0, md.get("reward_error")
    assert "reward_error" not in md
    # _qa_A = fixed verdict (submitted answer's judge outcome); _qa_A_agentic None.
    assert env._qa_A == [1.0]
    assert env._qa_A_agentic == [None]
    # use_judge_outcome anchors the terminal reward on avg_A_strict = 1.0 here.
    assert md.get("avg_A_strict") == 1.0
    assert info.get("avg_A_fixed") == 1.0


def test_fixed_query_index_parallel_and_excluded_dropped():
    """In training mode the env drops excluded-category QAs at sampling, so
    A_fixed stays index-parallel to the (filtered) sampled_qa."""
    env = _new_env(
        [
            {"question": "What tea?", "answer": ["jasmine"], "category": "1"},
            {"question": "Adversarial?", "answer": ["n/a"], "category": "5"},
        ],
        exclude_categories=[5],
    )
    env.reset()
    # cat=5 dropped at sampling → only the scorable QA remains.
    assert len(env.sampled_qa) == 1
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    _, _, done, info = env.step([_tc("finish_event")])
    assert done
    assert env._qa_A_fixed == [1.0]
    assert len(env._qa_A_fixed) == len(env.sampled_qa)


def test_fixed_query_deterministic_across_instances():
    """Same pool + same QA → identical A_fixed regardless of instance. This is
    the fairness property the ingestion group-relative advantage depends on."""
    results = []
    for _ in range(2):
        env = _new_env(
            [{"question": "What tea?", "answer": ["jasmine"], "category": "1"}],
        )
        env.reset()
        env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
        env.step([_tc("finish_event")])
        results.append(tuple(env._qa_A_fixed))
    assert results[0] == results[1] == (1.0,)


# --------------------------------------------------------- query-only shared pool

def test_query_only_skip_ingestion_shared_pool():
    """A query-only episode attaches to an injected shared pool, skips ingestion,
    and does NOT tear the pool down at episode end."""
    # Pre-populate a shared pool run_id.
    pool_rid = "pool_phased_test_0"
    Mem0Factory.set_defer_cleanup(True)
    mem = Mem0Factory.get_or_create(pool_rid)
    mem.add_raw("Alice prefers jasmine tea.", run_id=pool_rid)

    env = _new_env(
        [{"question": "What tea?", "answer": ["jasmine"], "category": "1"}],
    )
    task = {
        **_task([{"question": "What tea?", "answer": ["jasmine"], "category": "1"}]),
        PHASE_STAMP_FIELD: "query",
        POOL_RUN_ID_STAMP_FIELD: pool_rid,
    }
    obs, info = env.reset(task=task)
    assert env.run_id == pool_rid
    assert env._total_chunks == 0
    assert env.event_type == "query"
    # Answer the QA via agentic search+answer_query is not needed; external
    # answerer path: search then finish.
    env.step([_tc("memory_search", query="tea")])
    _, _, done, _ = env.step([_tc("finish_event")])
    assert done
    # Pool survived (not cleaned up) and is still searchable.
    assert pool_rid in Mem0Factory.active_run_ids()


def test_query_event_rejects_write_tools_and_counts_it():
    """The shared pool is read-only during query events: the write tools are still
    in the schema the policy sees, so the env whitelist rejects them at dispatch —
    and the rejection is COUNTED (it burns a turn; without the counter "how often
    does the query policy try to write" is invisible)."""
    pool_rid = "pool_phased_test_ro"
    Mem0Factory.set_defer_cleanup(True)
    mem = Mem0Factory.get_or_create(pool_rid)
    mem.add_raw("Alice prefers jasmine tea.", run_id=pool_rid)
    before = len(mem.get_all(run_id=pool_rid)["results"])

    qa = [{"question": "What tea?", "answer": ["jasmine"], "category": "1"}]
    env = _new_env(qa)
    env.reset(task={**_task(qa), PHASE_STAMP_FIELD: "query",
                    POOL_RUN_ID_STAMP_FIELD: pool_rid})
    _, _, done, _ = env.step([_tc("create_memory", content="should never land")])
    assert not done
    assert env._agentic_stats["agentic_event_disallowed_tool_calls"] == 1
    assert len(mem.get_all(run_id=pool_rid)["results"]) == before, "pool must stay read-only"


def test_ingest_episode_store_torn_down_despite_defer_latch():
    """Phased arms defer_cleanup process-wide to freeze the pools; an ingest-phase
    episode's own run_id is NOT a pool and must still be cleaned at episode end,
    or every ingest episode's store survives until the next pool rebuild."""
    Mem0Factory.set_defer_cleanup(True)  # as the phased backend leaves it
    qa = [{"question": "What tea?", "answer": ["jasmine"], "category": "1"}]
    env = _new_env(qa)
    env.reset(task={**_task(qa), PHASE_STAMP_FIELD: "ingest"})
    rid = env.run_id
    assert rid is not None
    # The Memory instance is built lazily on first tool use, not at reset.
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    assert rid in Mem0Factory.active_run_ids()

    _, _, done, _ = env.step([_tc("finish_event")])
    assert done
    assert rid not in Mem0Factory.active_run_ids(), "non-pool store must not survive defer"


# ------------------------------------------------------------- pool-build reset

def test_pool_build_reset_no_qa_clean_finish():
    """A pool-build episode writes ingestion into a fixed run_id with sampled_qa
    empty, ending cleanly after the last chunk."""
    pool_rid = "pool_phased_test_build_0"
    Mem0Factory.set_defer_cleanup(True)
    env = _new_env(
        [{"question": "What tea?", "answer": ["jasmine"], "category": "1"}],
    )
    task = {
        **_task([{"question": "What tea?", "answer": ["jasmine"], "category": "1"}]),
        PHASE_STAMP_FIELD: PHASE_POOL_BUILD,
        POOL_RUN_ID_STAMP_FIELD: pool_rid,
    }
    obs, info = env.reset(task=task)
    assert env.run_id == pool_rid
    assert env.sampled_qa == []
    assert env.event_type == "ingest"
    # Write then finish the ingest event → no_qa clean finish.
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    _, _, done, _ = env.step([_tc("finish_event")])
    assert done
    # Pool populated and preserved.
    assert pool_rid in Mem0Factory.active_run_ids()


# ------------------------------------------------------------- validation path

def test_validation_runs_standard_agentic_query_not_fixed():
    """A validation episode (VALIDATE_FIELD stamped, NO phase stamp) must run the
    normal agentic ingest→query flow — not the ingest-phase fixed-query-only path.

    Otherwise val never exercises the agentic query and reports avg_A_fixed instead
    of the comparable J-score avg_A (this is the val≈0.199 collapse the fix guards).
    """
    env = _new_env(
        [{"question": "What tea?", "answer": ["jasmine"], "category": "1"}],
    )
    # Validation task: base-stamped VALIDATE_FIELD, no phase stamp.
    task = {**_task([{"question": "What tea?", "answer": ["jasmine"], "category": "1"}]),
            VALIDATE_FIELD: True}
    env.reset(task=task)
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    # Finishing the ingest event flips to the QUERY phase (agentic), NOT a
    # fixed-query finish — the episode is not done yet.
    _, _, done, _ = env.step([_tc("finish_event")])
    assert not done, "val must flip to the agentic query phase, not finish via fixed-query"
    assert env.event_type == "query"
    # Now answer agentically → this is the path val must take.
    env.step([_tc("memory_search", query="tea")])
    _, _, done, info = env.step([_tc("finish_event")])
    assert done
    # Agentic verdict recorded; NO fixed-query search fired.
    assert env._qa_A_agentic == [1.0]
    assert env._qa_A_fixed == [None]
    assert env._fixed_query_calls == 0
    assert "avg_A_fixed" not in info  # val reports the comparable avg_A, not fixed
