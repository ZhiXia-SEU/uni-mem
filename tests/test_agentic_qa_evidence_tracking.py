"""Per-QA retrieval-evidence tracking for the agentic eval path (tmp3 §七②).

The agentic env stashes, for each QA, the memories its policy retrieved plus the
search queries / effective top_k it issued. That evidence rides the reward
metadata (index-aligned with ``per_qa_f1``) and is unpacked by
``report.build_eval_records`` into ``EvalRecord.retrieved_memories /
search_queries / top_k``. Without it, agent-side reports can't separate
"memory-store quality" from "policy retrieval behavior".

These tests use MockMemory (no real mem0/qdrant) and the REAL ``memory_reward_fn``
so the env → reward → report contract is exercised end to end.
"""
from __future__ import annotations

import functools

import pytest

from uni_mem.environments.agentic_memory_env import AgenticMemoryEnv
from uni_mem.eval.report import build_eval_records
from uni_mem.rewards.memory_reward import memory_reward_fn
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.tools.memory_tools import TOOL_MAP


def _task(qa_pairs: list[dict]) -> dict:
    return {
        "conversation_id": "evidence_test",
        "conversation": [
            {"role": "system", "content": "[Session 1 date: 2024-01-01]"},
            {"role": "user", "content": "Alice prefers jasmine tea.", "session_id": 1, "date": "2024-01-01"},
            {"role": "assistant", "content": "Noted.", "session_id": 1, "date": "2024-01-01"},
        ],
        "qa_pairs": qa_pairs,
        "data_source": "locomo",
    }


def _tc(name: str, **args) -> dict:
    return {"function": {"name": name, "arguments": args}}


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


def _new_env(qa_pairs: list[dict], **kwargs) -> AgenticMemoryEnv:
    # Real reward fn, self-answer mode (external_answerer=None), exclude nothing
    # by default so the env keeps every QA — matching eval's exclude_categories=[]
    # wiring where the reward fn (not the env) handles category placeholders.
    reward_fn = functools.partial(
        memory_reward_fn,
        bonus_weight=0.0,
        exclude_categories=kwargs.pop("reward_exclude", ()),
    )
    return AgenticMemoryEnv.from_dict(
        {
            **_task(qa_pairs),
            "tool_map": TOOL_MAP,
            "reward_fn": reward_fn,
            "exclude_categories": [],
            **kwargs,
        }
    )


def _seed_and_finish_ingest(env: AgenticMemoryEnv) -> None:
    env.strict_agentic_protocol = False
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    env.strict_agentic_protocol = True
    env.step([_tc("finish_event")])


def _answer_one_qa(env: AgenticMemoryEnv, query: str, limit: int, answer: str):
    env.step([_tc("memory_search", query=query, limit=limit)])
    env.step([_tc("answer_query", answer=answer)])
    return env.step([_tc("finish_event")])


def test_per_qa_evidence_reaches_reward_metadata():
    env = _new_env([
        {"question": "What tea does Alice like?", "answer": ["jasmine tea"], "category": "1"},
    ])
    env.reset()
    _seed_and_finish_ingest(env)

    _, reward, done, info = _answer_one_qa(env, "Alice tea preference", 5, "jasmine tea")
    assert done

    md = info["metadata"]
    n = 1
    # All per-QA lists are positionally aligned with per_qa_f1.
    assert len(md["per_qa_f1"]) == n
    assert len(md["per_qa_retrieved_memories"]) == n
    assert len(md["per_qa_search_queries"]) == n
    assert len(md["per_qa_top_k"]) == n

    # The query string and effective top_k the policy issued were captured.
    assert md["per_qa_search_queries"][0] == ["Alice tea preference"]
    assert md["per_qa_top_k"][0] == [env.agentic_query_search_limit]  # floored to query limit (>=5)

    # Retrieved memories carry the baseline-uniform fields.
    retrieved = md["per_qa_retrieved_memories"][0]
    assert retrieved, "expected at least one retrieved memory for this QA"
    assert "memory" in retrieved[0] and "id" in retrieved[0]
    assert any("jasmine" in str(m.get("memory", "")) for m in retrieved)


def test_evidence_aligned_across_multiple_qas_including_excluded():
    # Two QAs: one scorable (cat 1) and one excluded (cat 5). The env presents a
    # query event for BOTH (eval keeps all QAs); reward zero-places the excluded
    # f1 but the evidence list must stay full-length, not shortened.
    env = _new_env(
        [
            {"question": "What tea?", "answer": ["jasmine tea"], "category": "1"},
            {"question": "Adversarial?", "answer": ["n/a"], "category": "5"},
        ],
        reward_exclude=(5,),
    )
    env.reset()
    _seed_and_finish_ingest(env)

    _answer_one_qa(env, "tea q0", 5, "jasmine tea")
    _, _, done, info = _answer_one_qa(env, "adv q1", 7, "whatever")
    assert done

    md = info["metadata"]
    # per_qa_f1 carries a 0.0 placeholder for the excluded QA…
    assert len(md["per_qa_f1"]) == 2
    assert md["per_qa_f1"][1] == 0.0
    assert md["num_excluded"] == 1
    # …and every evidence list is the SAME length (no shortening).
    assert len(md["per_qa_retrieved_memories"]) == 2
    assert len(md["per_qa_search_queries"]) == 2
    assert len(md["per_qa_top_k"]) == 2
    # Evidence for the excluded QA was still captured at its own index.
    assert md["per_qa_search_queries"][0] == ["tea q0"]
    assert md["per_qa_search_queries"][1] == ["adv q1"]
    # raw_answers mirrors the evidence lists: full-length, carrying the REAL
    # submitted answer at the excluded index (not the "" extracted placeholder),
    # so pred_raw is never blanked for excluded QAs.
    assert len(md["raw_answers"]) == 2
    assert md["raw_answers"][0] == "jasmine tea"
    assert md["raw_answers"][1] == "whatever"
    assert md["extracted_answers"][1] == ""


def test_build_eval_records_fills_retrieval_fields():
    env = _new_env([
        {"question": "What tea does Alice like?", "answer": ["jasmine tea"], "category": "1"},
    ])
    env.reset()
    _seed_and_finish_ingest(env)
    _, _, done, info = _answer_one_qa(env, "Alice tea", 5, "jasmine tea")
    assert done

    # Minimal trajectory stub: build_eval_records reads .task and .steps[-1].info.
    class _Step:
        def __init__(self, info):
            self.info = info

    class _Traj:
        task = {
            "conversation_id": "evidence_test",
            "qa_pairs": [
                {"question": "What tea does Alice like?", "answer": ["jasmine tea"], "category": "1"},
            ],
        }
        uid = "t0"

        def __init__(self, info):
            self.steps = [_Step(info)]

    records = build_eval_records([_Traj(info)])
    assert len(records) == 1
    rec = records[0]
    assert rec.search_queries == ["Alice tea"]
    assert rec.top_k == [env.agentic_query_search_limit]
    assert rec.retrieved_memories, "EvalRecord.retrieved_memories should be populated"
    assert any("jasmine" in str(m.get("memory", "")) for m in rec.retrieved_memories)
    # pred_raw carries the agent's actual submitted answer (end-to-end through the
    # raw_answers metadata), not the extract_answer form.
    assert rec.pred_raw == "jasmine tea"


def test_structured_path_metadata_is_empty_not_missing():
    # When the env never captured evidence (no _qa_evidence attr / empty), the
    # reward fn must still emit empty lists, and build_eval_records must leave the
    # record fields empty rather than throwing.
    out = memory_reward_fn(
        task_info={"qa_pairs": [{"question": "q", "answer": ["a"], "category": "1"}]},
        action=["a"],
        info={"truncated": False},  # no qa_retrieved_memories key
        bonus_weight=0.0,
        exclude_categories=(),
    )
    md = out.metadata
    assert md["per_qa_retrieved_memories"] == [[]]
    assert md["per_qa_search_queries"] == [[]]
    assert md["per_qa_top_k"] == [[]]
    # raw_answers is full-length and carries the submitted answer even when no
    # evidence was captured (structured/baseline path).
    assert md["raw_answers"] == ["a"]


# ---------------------------------------- write-side evidence → ingest chunk linking


def _evidence_task(qa_pairs: list[dict]) -> dict:
    """Two single-turn sessions so chunk_size=1 yields one chunk per turn; each
    turn carries a LoCoMo-style dia_id so evidence can be linked to its chunk."""
    return {
        "conversation_id": "evidence_chunk_test",
        "conversation": [
            {"role": "user", "content": "Alice adopted a dog named Max in 2019.",
             "speaker": "Alice", "dia_id": "D1:1", "session_id": 1, "date": "August 15, 2023"},
            {"role": "user", "content": "Bob moved to Berlin last spring.",
             "speaker": "Bob", "dia_id": "D2:1", "session_id": 2, "date": "August 22, 2023"},
        ],
        "qa_pairs": qa_pairs,
        "data_source": "locomo",
    }


def test_evidence_chunks_linked_at_reset_and_reach_reward_metadata():
    # chunk_size=1 → chunk 0 owns D1:1 (the dog turn), chunk 1 owns D2:1.
    env = AgenticMemoryEnv.from_dict({
        **_evidence_task([
            {"question": "What is Alice's dog named?", "answer": ["Max"],
             "category": "1", "evidence": ["D1:1"]},
        ]),
        "tool_map": TOOL_MAP,
        "reward_fn": functools.partial(memory_reward_fn, bonus_weight=0.0, exclude_categories=()),
        "exclude_categories": [],
        "ingestion_chunk_size": 1,
    })
    env.reset()
    # The per-QA owning-chunk map is computed at reset, index-aligned with sampled_qa.
    assert env._qa_evidence_chunks == [[0]]

    # Walk both ingest chunks, then answer the single QA.
    env.strict_agentic_protocol = False
    env.step([_tc("create_memory", content="Alice adopted a dog named Max in 2019.")])
    env.strict_agentic_protocol = True
    env.step([_tc("finish_event")])  # finish ingest chunk 0
    env.step([_tc("finish_event")])  # finish ingest chunk 1 (nothing written)

    _, _, done, info = _answer_one_qa(env, "Alice dog name", 5, "Max")
    assert done

    md = info["metadata"]
    # Provenance rides the per_qa_* channel, index-aligned with per_qa_f1.
    assert len(md["per_qa_evidence_chunks"]) == len(md["per_qa_f1"]) == 1
    assert md["per_qa_evidence_chunks"][0] == [0]


def test_evidence_chunks_full_length_with_excluded_qa():
    env = AgenticMemoryEnv.from_dict({
        **_evidence_task([
            {"question": "Dog?", "answer": ["Max"], "category": "1", "evidence": ["D1:1"]},
            {"question": "Where is Bob?", "answer": ["Berlin"], "category": "2",
             "evidence": ["D2:1"]},
        ]),
        "tool_map": TOOL_MAP,
        "reward_fn": functools.partial(memory_reward_fn, bonus_weight=0.0, exclude_categories=(5,)),
        "exclude_categories": [],
        "ingestion_chunk_size": 1,
    })
    env.reset()
    assert env._qa_evidence_chunks == [[0], [1]]

    env.strict_agentic_protocol = False
    env.step([_tc("create_memory", content="Alice adopted a dog named Max in 2019.")])
    env.strict_agentic_protocol = True
    env.step([_tc("finish_event")])
    env.step([_tc("finish_event")])

    _answer_one_qa(env, "dog", 5, "Max")
    _, _, done, info = _answer_one_qa(env, "bob city", 5, "Berlin")
    assert done

    md = info["metadata"]
    # Full-length, index-aligned, distinct owning chunks per QA.
    assert md["per_qa_evidence_chunks"] == [[0], [1]]


def test_evidence_chunks_empty_when_no_evidence_field():
    out = memory_reward_fn(
        task_info={"qa_pairs": [{"question": "q", "answer": ["a"], "category": "1"}]},
        action=["a"],
        info={"truncated": False},  # no qa_evidence_chunks key
        bonus_weight=0.0,
        exclude_categories=(),
    )
    assert out.metadata["per_qa_evidence_chunks"] == [[]]


# --------------------------------------------------------------- per_qa_A (Phase A)


class _MockJudge:
    """Stand-in for RewardJudge: verdict from a {pred-substring: bool} script.

    Records each (question, pred) it saw so tests can assert the env fed it the
    synthesized answer at the right index.
    """

    def __init__(self, correct_if: str = "Max"):
        self.correct_if = correct_if
        self.seen: list[tuple[str, str]] = []

    def judge(self, *, question, reference, pred, evidence="", category=None) -> bool:
        self.seen.append((question, pred))
        return self.correct_if.lower() in str(pred).lower()


def test_per_qa_A_reaches_reward_metadata_index_aligned():
    judge = _MockJudge(correct_if="Max")
    env = _new_env(
        [{"question": "Dog name?", "answer": ["Max"], "category": "1", "evidence": ["D1:1"]}],
        reward_judge=judge,
    )
    env.reset()
    _seed_and_finish_ingest(env)

    # Self-answer mode: the agent submits "Max" → judge marks CORRECT → A=1.0.
    _, _, done, info = _answer_one_qa(env, "dog", 5, "Max")
    assert done

    md = info["metadata"]
    # A(q) rides the per_qa_* channel, index-aligned with per_qa_f1.
    assert md["per_qa_A"] == [1.0]
    assert len(md["per_qa_A"]) == len(md["per_qa_f1"]) == 1
    assert md["avg_A"] == 1.0
    assert md["num_judged"] == 1
    # Default flip is OFF → reward outcome is still F1, not A.
    assert md["use_judge_outcome"] is False
    # The env fed the judge the submitted answer for the right question.
    assert judge.seen == [("Dog name?", "Max")]


def test_per_qa_A_wrong_verdict_is_zero():
    judge = _MockJudge(correct_if="Max")
    env = _new_env(
        [{"question": "Dog name?", "answer": ["Max"], "category": "1", "evidence": ["D1:1"]}],
        reward_judge=judge,
    )
    env.reset()
    _seed_and_finish_ingest(env)
    _, _, done, info = _answer_one_qa(env, "dog", 5, "Rex")  # wrong answer
    assert done
    md = info["metadata"]
    assert md["per_qa_A"] == [0.0]  # judged WRONG → 0.0, distinct from None
    assert md["avg_A"] == 0.0


def test_per_qa_A_none_when_no_judge():
    # No reward_judge wired → per_qa_A is None-filled (not 0.0), avg_A=0.0.
    env = _new_env(
        [{"question": "Dog name?", "answer": ["Max"], "category": "1", "evidence": ["D1:1"]}],
    )
    env.reset()
    _seed_and_finish_ingest(env)
    _, _, done, info = _answer_one_qa(env, "dog", 5, "Max")
    assert done
    md = info["metadata"]
    assert md["per_qa_A"] == [None]
    assert md["num_judged"] == 0
    assert md["avg_A"] == 0.0


def test_per_qa_A_none_placeholder_for_excluded_category():
    # cat=5 excluded → judge never runs for it; A list stays full-length with None
    # at the excluded index, parallel to the per_qa_f1 0.0 placeholder.
    judge = _MockJudge(correct_if="Max")
    env = _new_env(
        [
            {"question": "Dog?", "answer": ["Max"], "category": "1", "evidence": ["D1:1"]},
            {"question": "Adv?", "answer": ["n/a"], "category": "5", "evidence": ["D1:1"]},
        ],
        reward_exclude=(5,),
        reward_judge=judge,
    )
    env.reset()
    _seed_and_finish_ingest(env)
    _answer_one_qa(env, "dog", 5, "Max")
    _, _, done, info = _answer_one_qa(env, "adv", 5, "whatever")
    assert done
    md = info["metadata"]
    assert len(md["per_qa_A"]) == 2
    assert md["per_qa_A"][0] == 1.0
    assert md["per_qa_A"][1] is None  # excluded → reward fn places None
    assert md["num_judged"] == 1
    # The reward fn is the single authority on exclusion: it nulls the cat=5 index
    # regardless of what the env computed. This eval-style env keeps all QAs
    # (exclude_categories=[]), so the env-side judge ran on both; in production RL
    # the env's own exclude_categories=[5] filters cat=5 at _sample_qa, so it never
    # reaches a query event (and thus never the judge) in the first place.
    assert judge.seen[0] == ("Dog?", "Max")
    assert len(judge.seen) == 2


# --------------------------------------------------- R probe (Phase B, B2)
#
# The R probe recovers, for each QA, the ingest chunk_idx its retrieval surfaced
# — by joining retrieved memory ids back to their write-time chunk_idx via a
# live-store get_all (the retrieval cache itself is metadata-stripped, analysis
# §3.3). Paired with per_qa_evidence_chunks, a downstream strategy computes
# retrieval recall R. These tests use MockMemory's metadata-bearing get_all.


def test_mock_get_all_surfaces_chunk_idx_metadata():
    # MockMemory.get_all must nest write metadata under "metadata" (real-mem0
    # shape) so the R-probe join can recover chunk_idx — the model-facing tool
    # layer strips it, but the live-store read keeps it.
    Mem0Factory.use_mock(True)
    mem = Mem0Factory.get_or_create("rid_meta")
    res = mem.add_raw(content="Alice adopted Max.", run_id="rid_meta",
                      metadata={"chunk_idx": 3, "session_date": "August 15, 2023"})
    mid = res["id"]
    got = mem.get_all(filters={"run_id": "rid_meta"})["results"]
    assert len(got) == 1
    assert got[0]["id"] == mid
    assert got[0]["metadata"]["chunk_idx"] == 3
    assert got[0]["metadata"]["session_date"] == "August 15, 2023"
    # A write with no metadata yields no "metadata" key (not an empty dict).
    res2 = mem.add_raw(content="bare", run_id="rid_meta")
    bare = mem.get(res2["id"])
    assert "metadata" not in bare


def test_r_probe_retrieved_chunks_reach_reward_metadata():
    # chunk_size=1 → chunk 0 owns the dog turn. Write it during ingest 0 (so the
    # store stamps chunk_idx=0), then the QA retrieves it → retrieved_chunks=[0],
    # matching evidence_chunks=[0] (R recall = 1).
    env = AgenticMemoryEnv.from_dict({
        **_evidence_task([
            {"question": "What is Alice's dog named?", "answer": ["Max"],
             "category": "1", "evidence": ["D1:1"]},
        ]),
        "tool_map": TOOL_MAP,
        "reward_fn": functools.partial(memory_reward_fn, bonus_weight=0.0, exclude_categories=()),
        "exclude_categories": [],
        "ingestion_chunk_size": 1,
    })
    env.reset()
    assert env._qa_evidence_chunks == [[0]]

    # Write during ingest chunk 0 so the memory carries chunk_idx=0 metadata.
    env.strict_agentic_protocol = False
    env.step([_tc("create_memory", content="Alice adopted a dog named Max in 2019.")])
    env.strict_agentic_protocol = True
    env.step([_tc("finish_event")])  # finish ingest chunk 0
    env.step([_tc("finish_event")])  # finish ingest chunk 1 (nothing written)

    _, _, done, info = _answer_one_qa(env, "Alice dog Max", 5, "Max")
    assert done

    md = info["metadata"]
    # Retrieved-chunk set rides the per_qa_* channel, index-aligned with per_qa_f1.
    assert len(md["per_qa_retrieved_chunks"]) == len(md["per_qa_f1"]) == 1
    assert md["per_qa_retrieved_chunks"][0] == [0]
    # R set-membership: the chunk the retrieval surfaced IS the evidence's owning
    # chunk → recall hit (intersection non-empty).
    retrieved = set(md["per_qa_retrieved_chunks"][0])
    evidence = set(md["per_qa_evidence_chunks"][0])
    assert retrieved & evidence == {0}


def test_r_probe_miss_when_retrieval_finds_wrong_chunk():
    # Two single-turn chunks; the store holds BOTH memories (chunk 0 = dog,
    # chunk 1 = Berlin). QA0 asks the dog question but searches "Berlin" with
    # limit=1, so only the top-scored (Berlin) memory comes back →
    # retrieved_chunks={1}, evidence_chunks={0}: intersection empty (R miss),
    # proving the probe distinguishes hit from miss. (MockMemory.search returns
    # everything up to top_k regardless of score, so limit=1 — with a matching
    # query-limit floor — is what isolates the single top hit.)
    env = AgenticMemoryEnv.from_dict({
        **_evidence_task([
            {"question": "Dog?", "answer": ["Max"], "category": "1", "evidence": ["D1:1"]},
        ]),
        "tool_map": TOOL_MAP,
        "reward_fn": functools.partial(memory_reward_fn, bonus_weight=0.0, exclude_categories=()),
        "exclude_categories": [],
        "ingestion_chunk_size": 1,
        "agentic_query_search_limit": 1,
    })
    env.reset()
    env.strict_agentic_protocol = False
    env.step([_tc("create_memory", content="Alice adopted a dog named Max in 2019.")])  # chunk 0
    env.strict_agentic_protocol = True
    env.step([_tc("finish_event")])
    env.strict_agentic_protocol = False
    env.step([_tc("create_memory", content="Bob moved to Berlin last spring.")])  # chunk 1
    env.strict_agentic_protocol = True
    env.step([_tc("finish_event")])

    # Search a term that scores the Berlin memory top, limit=1 → only that hit.
    _, _, done, info = _answer_one_qa(env, "Berlin", 1, "Max")
    assert done

    md = info["metadata"]
    assert md["per_qa_retrieved_chunks"][0] == [1]      # surfaced the wrong chunk
    assert md["per_qa_evidence_chunks"][0] == [0]        # evidence lived in chunk 0
    assert set(md["per_qa_retrieved_chunks"][0]) & set(md["per_qa_evidence_chunks"][0]) == set()


def test_r_probe_full_length_with_excluded_qa():
    # Full-length + index-aligned even when a QA is excluded (cat=5): the env runs
    # a query event for every QA and stashes one retrieved-chunk entry each.
    env = AgenticMemoryEnv.from_dict({
        **_evidence_task([
            {"question": "Dog?", "answer": ["Max"], "category": "1", "evidence": ["D1:1"]},
            {"question": "Adv?", "answer": ["n/a"], "category": "5", "evidence": ["D1:1"]},
        ]),
        "tool_map": TOOL_MAP,
        "reward_fn": functools.partial(memory_reward_fn, bonus_weight=0.0, exclude_categories=(5,)),
        "exclude_categories": [],
        "ingestion_chunk_size": 1,
    })
    env.reset()
    env.strict_agentic_protocol = False
    env.step([_tc("create_memory", content="Alice adopted a dog named Max in 2019.")])
    env.strict_agentic_protocol = True
    env.step([_tc("finish_event")])
    env.step([_tc("finish_event")])

    _answer_one_qa(env, "Alice dog Max", 5, "Max")
    _, _, done, info = _answer_one_qa(env, "adv", 5, "whatever")
    assert done

    md = info["metadata"]
    assert len(md["per_qa_retrieved_chunks"]) == 2  # not shortened by exclusion
    assert md["per_qa_retrieved_chunks"][0] == [0]   # scorable QA found the chunk


def test_r_probe_empty_when_no_retrieved_chunks_field():
    # Structured/self-answer path passes no qa_retrieved_chunks → empty placeholder.
    out = memory_reward_fn(
        task_info={"qa_pairs": [{"question": "q", "answer": ["a"], "category": "1"}]},
        action=["a"],
        info={"truncated": False},  # no qa_retrieved_chunks key
        bonus_weight=0.0,
        exclude_categories=(),
    )
    assert out.metadata["per_qa_retrieved_chunks"] == [[]]


# --------------------------------------------------- W probe (Phase D, B3)
#
# The W probe runs in the same live-store window as A(q) / the R probe. A mock
# WProbe stands in for the real search/get_all + WChecker LLM; these tests pin the
# env→reward wiring: per_qa_W is index-aligned with per_qa_f1 (full-length,
# None-filled when no probe / excluded), and per_qa_category rides the same
# channel. The whole probe is default OFF (no w_probe → per_qa_W all None).


class _MockWProbe:
    """Stand-in for WProbe: W from a {gold-substring in store-content: bool} rule.

    Records each (question, run_id) it probed so tests can assert the env ran it
    in the live-store window (mem still alive). ``raise_on`` makes it throw so the
    env's fail-soft-to-None path can be exercised.
    """

    def __init__(self, hit_if: str = "Max", raise_on: str | None = None):
        self.hit_if = hit_if
        self.raise_on = raise_on
        self.seen: list[tuple[str, str]] = []

    def probe(self, *, mem, run_id, question, reference, evidence="", category=None) -> float:
        self.seen.append((question, run_id))
        if self.raise_on is not None and self.raise_on in question:
            raise RuntimeError("probe backend hiccup")
        # Look at the live store directly (mem is the live mem0 instance).
        all_mem = mem.get_all(filters={"run_id": run_id})["results"]
        joined = " ".join(str(m.get("memory", "")) for m in all_mem)
        return 1.0 if self.hit_if.lower() in joined.lower() else 0.0


def test_per_qa_W_reaches_reward_metadata_index_aligned():
    probe = _MockWProbe(hit_if="Max")
    env = _new_env(
        [{"question": "Dog name?", "answer": ["Max"], "category": "1", "evidence": ["D1:1"]}],
        w_probe=probe,
    )
    env.reset()
    _seed_and_finish_ingest(env)  # writes "Alice prefers jasmine tea." (no Max) → W=0

    _, _, done, info = _answer_one_qa(env, "dog", 5, "Max")
    assert done

    md = info["metadata"]
    # W(q) rides the per_qa_* channel, index-aligned with per_qa_f1.
    assert len(md["per_qa_W"]) == len(md["per_qa_f1"]) == 1
    assert md["per_qa_W"][0] == 0.0  # store had no faithful "Max" memory
    # category rides the same channel, full-length.
    assert md["per_qa_category"] == [1]
    # The probe ran in the live-store window for the right question, with a
    # non-None run_id (proving mem was still alive; env.run_id is nulled at
    # episode end by cleanup).
    assert probe.seen and probe.seen[0][0] == "Dog name?"
    assert probe.seen[0][1]  # non-empty run_id captured at probe time


def test_per_qa_W_hit_when_store_holds_faithful_memory():
    probe = _MockWProbe(hit_if="Max")
    env = _new_env(
        [{"question": "Dog name?", "answer": ["Max"], "category": "1", "evidence": ["D1:1"]}],
        w_probe=probe,
    )
    env.reset()
    # Write a memory that DOES contain Max.
    env.strict_agentic_protocol = False
    env.step([_tc("create_memory", content="Alice adopted a dog named Max.")])
    env.strict_agentic_protocol = True
    env.step([_tc("finish_event")])

    _, _, done, info = _answer_one_qa(env, "dog", 5, "Max")
    assert done
    assert info["metadata"]["per_qa_W"] == [1.0]


def test_per_qa_W_none_when_no_probe():
    # Default OFF: no w_probe wired → per_qa_W is None-filled (carried, unused).
    env = _new_env(
        [{"question": "Dog name?", "answer": ["Max"], "category": "1", "evidence": ["D1:1"]}],
    )
    env.reset()
    _seed_and_finish_ingest(env)
    _, _, done, info = _answer_one_qa(env, "dog", 5, "Max")
    assert done
    md = info["metadata"]
    assert md["per_qa_W"] == [None]
    # category is still emitted regardless of the probe.
    assert md["per_qa_category"] == [1]


def test_per_qa_W_fail_soft_to_none_on_probe_error():
    # A probe exception must fail-soft to None (Phase D carries W; a backend hiccup
    # must not crash the rollout), NOT propagate or collapse to 0.0.
    probe = _MockWProbe(hit_if="Max", raise_on="dog")
    env = _new_env(
        [{"question": "dog name?", "answer": ["Max"], "category": "1", "evidence": ["D1:1"]}],
        w_probe=probe,
    )
    env.reset()
    _seed_and_finish_ingest(env)
    _, _, done, info = _answer_one_qa(env, "dog", 5, "Max")
    assert done
    assert info["metadata"]["per_qa_W"] == [None]


def test_per_qa_W_none_placeholder_for_excluded_category():
    # cat=5 excluded → probe never runs for it; W stays full-length with None at
    # the excluded index (parallel to per_qa_A / per_qa_f1 placeholders).
    probe = _MockWProbe(hit_if="Max")
    env = _new_env(
        [
            {"question": "Dog?", "answer": ["Max"], "category": "1", "evidence": ["D1:1"]},
            {"question": "Adv?", "answer": ["n/a"], "category": "5", "evidence": ["D1:1"]},
        ],
        reward_exclude=(5,),
        w_probe=probe,
    )
    env.reset()
    env.strict_agentic_protocol = False
    env.step([_tc("create_memory", content="Alice adopted a dog named Max.")])
    env.strict_agentic_protocol = True
    env.step([_tc("finish_event")])

    _answer_one_qa(env, "dog", 5, "Max")
    _, _, done, info = _answer_one_qa(env, "adv", 5, "whatever")
    assert done
    md = info["metadata"]
    assert len(md["per_qa_W"]) == 2
    assert md["per_qa_W"][0] == 1.0
    assert md["per_qa_W"][1] is None  # excluded → None
    assert md["per_qa_category"] == [1, 5]


def test_per_qa_W_full_length_via_timeout_path():
    # The timeout/forced finish path (_timeout_query_event → _stash_qa_evidence)
    # must also stash exactly one W entry, keeping the list index-aligned. Force a
    # stall by exhausting the per-event step budget without answering.
    probe = _MockWProbe(hit_if="Max")
    env = _new_env(
        [{"question": "Dog name?", "answer": ["Max"], "category": "1", "evidence": ["D1:1"]}],
        w_probe=probe,
        max_event_steps=2,
    )
    env.reset()
    env.strict_agentic_protocol = False
    env.step([_tc("create_memory", content="Alice adopted a dog named Max.")])
    env.strict_agentic_protocol = True
    env.step([_tc("finish_event")])

    # Burn the query-event step budget with invalid/no-op actions until the env
    # force-advances the query event (timeout path), terminating the episode.
    done = False
    info = {}
    for _ in range(10):
        _, _, done, info = env.step([])  # empty action → no answer
        if done:
            break
    assert done
    md = info["metadata"]
    # Exactly one W entry, index-aligned — proves the timeout path stashed it too.
    assert len(md["per_qa_W"]) == len(md["per_qa_f1"]) == 1


