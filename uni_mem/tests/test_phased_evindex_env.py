"""Env-level tests for ``PhasedEvIndexEnv`` (evidence-index ingest scoring).

Same fixture style as ``test_phased_env.py`` (MockMemory / fake answerer / fake
judge). Pins the evindex variant of the ingest fixed-query recipe:
- the answerer is fed the memories indexed by the QA's EVIDENCE chunks (via the
  chunk_lineage inverted index), NOT a question-text semantic search;
- a QA whose evidence chunks map to no memory yields an empty set → A_fixed = 0
  (the P0 "index miss = write miss" decision);
- the base phased behavior (fixed-query-only finish, avg_A_fixed flattening) is
  inherited unchanged.
"""
from __future__ import annotations

import functools

import pytest

from uni_mem.environments.phased_evindex_env import PhasedEvIndexEnv
from uni_mem.rewards.memory_reward import memory_reward_fn
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.tools.memory_tools import TOOL_MAP


class FakeAnswerer:
    """Echo the top memory text; '(no memory)' when the set is empty."""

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
    # Two single-turn sessions => chunk 0 (D1:1) and chunk 1 (D2:1) with
    # ingestion_chunk_size=1. Both chunks must be finished before the ingest-only
    # fixed-query finish fires (after the last chunk).
    return {
        "conversation_id": "evindex_test",
        "conversation": [
            {"role": "user", "content": "Alice prefers jasmine tea.",
             "session_id": 1, "date": "2024-01-01", "dia_id": "D1:1"},
            {"role": "user", "content": "Bob lives in Berlin.",
             "session_id": 2, "date": "2024-01-02", "dia_id": "D2:1"},
        ],
        "qa_pairs": qa_pairs,
        "data_source": "locomo",
    }


def _finish_all_chunks(env):
    """Finish every ingest chunk so the ingest-only fixed-query finish fires."""
    for _ in range(2):
        obs, reward, done, info = env.step([_tc("finish_event")])
        if done:
            return obs, reward, done, info
    return obs, reward, done, info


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
        "ingestion_chunk_size": 1,   # one turn per chunk → dia_id maps to that chunk
        **kwargs,
    }
    return PhasedEvIndexEnv.from_dict(cfg)


def test_evindex_answers_from_evidence_indexed_memories():
    """The ingest fixed-query answer uses evidence-chunk memories, not a search.

    The QA's evidence is D1:1 (the turn in chunk 0). The agent writes the memory
    while reading chunk 0, so the chunk_lineage index maps chunk 0 -> that memory.
    The evindex recipe hands the ANSWERER that memory; the judge sees a correct
    answer → A_fixed = 1.0.
    """
    qa = [{"question": "What tea does Alice like?", "answer": ["jasmine"],
           "category": "1", "evidence": ["D1:1"]}]
    env = _new_env(qa)
    env.reset()
    obs, _, done, _ = env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    assert not done
    obs, reward, done, info = _finish_all_chunks(env)
    assert done
    # Evidence chunk 0 indexed the memory → A_fixed 1.0 (not a search miss).
    assert info["metadata"]["per_qa_A_fixed"] == [1.0]


def test_evindex_empty_evidence_chunk_scores_zero():
    """A QA whose evidence chunk maps to NO written memory → empty set → 0.

    The agent writes nothing in chunk 0, but the QA's evidence is D1:1 (chunk 0).
    The inverted lineage index has no entry for chunk 0 → answerer sees nothing →
    judge answers from '(no memory)' → A_fixed = 0.0 (P0 index-miss = write-miss).
    """
    qa = [{"question": "What tea does Alice like?", "answer": ["jasmine"],
           "category": "1", "evidence": ["D1:1"]}]
    env = _new_env(qa)
    env.reset()
    # finish ALL chunks WITHOUT writing any memory (a "skip" decision).
    obs, reward, done, info = _finish_all_chunks(env)
    assert done
    assert info["metadata"]["per_qa_A_fixed"] == [0.0]


def test_evindex_memory_written_in_non_evidence_chunk_is_not_recalled():
    """A memory written in a DIFFERENT chunk than the evidence is not indexed for
    this QA → empty set → 0 (the evidence-index view only recalls its own chunks)."""
    qa = [{"question": "What tea does Alice like?", "answer": ["jasmine"],
           "category": "1", "evidence": ["D1:1"]}]
    env = _new_env(qa)
    env.reset()
    # Advance to chunk 1 (the non-evidence chunk) WITHOUT writing in chunk 0.
    obs, _, done, _ = env.step([_tc("finish_event")])
    assert not done
    # Write the memory while reading chunk 1 (chunk_lineage = [1], NOT [0]).
    obs, _, done, _ = env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    assert not done
    # Finish chunk 1 → the ingest-only fixed-query finish fires.
    obs, reward, done, info = env.step([_tc("finish_event")])
    assert done
    # Chunk 0 (the evidence chunk) has no lineage entry → empty set → 0.
    assert info["metadata"]["per_qa_A_fixed"] == [0.0]
