"""Tests for AgenticMemoryEnv's event-driven memory loop."""
from __future__ import annotations

import pytest

from uni_mem._rllm_shim import RewardOutput
from uni_mem.environments.agentic_memory_env import (
    _DUPLICATE_SEARCH_HINT,
    _SEARCH_BUDGET_EXHAUSTED_HINT,
    AgenticMemoryEnv,
)
from uni_mem.rewards.memory_reward import memory_reward_fn
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.tools.memory_tools import TOOL_MAP


def _stub_reward(task_info, action):
    answered = [a for a in action if a]
    score = 1.0 if answered else 0.0
    return RewardOutput(
        reward=score,
        metadata={"num_answered": len(answered), "qa_count": len(task_info.get("qa_pairs", []))},
        is_correct=score > 0.5,
    )


def _make_task(num_qa: int = 1) -> dict:
    return {
        "conversation_id": "agentic_test",
        "conversation": [
            {"role": "system", "content": "[Session 1 date: 2024-01-01]"},
            {"role": "user", "content": "Alice says she prefers jasmine tea.", "session_id": 1, "date": "2024-01-01"},
            {"role": "assistant", "content": "Noted.", "session_id": 1, "date": "2024-01-01"},
        ],
        "qa_pairs": [
            {"question": f"What does Alice prefer? {i}", "answer": ["jasmine tea"], "category": "1"}
            for i in range(num_qa)
        ],
        "data_source": "locomo",
    }


def _tc(name: str, **args) -> dict:
    return {"function": {"name": name, "arguments": args}}


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


def _new_env(num_qa: int = 1, **kwargs) -> AgenticMemoryEnv:
    return AgenticMemoryEnv.from_dict(
        {
            **_make_task(num_qa=num_qa),
            "tool_map": TOOL_MAP,
            "reward_fn": _stub_reward,
            **kwargs,
        }
    )


def _finish_ingest(env: AgenticMemoryEnv):
    return env.step([_tc("finish_event")])


def _seed_memories(env: AgenticMemoryEnv, n: int) -> None:
    original_strict = env.strict_agentic_protocol
    env.strict_agentic_protocol = False
    for i in range(n):
        env.step([_tc("create_memory", content=f"Alice durable memory {i}")])
    env.strict_agentic_protocol = original_strict


def _memory_search_result_len(obs: dict, key: str = "0:memory_search") -> int:
    """Count results in a compact-rendered memory_search output.

    Output shape (memory_id_alias on, the default): a leading ``query: ...``
    line, a ``results:`` header line, then one line per result, or
    ``(no results)`` when empty.
    """
    out = obs["tool_outputs"][key]
    lines = [
        ln
        for ln in out.splitlines()
        if ln and not ln.startswith("query:") and ln != "results:"
    ]
    if lines == ["(no results)"]:
        return 0
    return len(lines)


def test_reset_starts_with_ingest_event_without_phase_tags():
    env = _new_env()
    obs, info = env.reset()
    assert env.event_type == "ingest"
    assert "EVENT TYPE: ingest" in obs["question"]
    assert "[Phase:" not in obs["question"]
    assert info["num_qa"] == 1
    # conversation_id is plumbed into reset info so the live truncation probe
    # (and any reader) can attribute a dumped event to its conversation.
    assert info["conversation_id"] == "agentic_test"


def test_direct_ingest_write_is_rejected_in_strict_mode():
    env = _new_env()
    env.reset()

    obs, _, done, info = env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])

    assert not done
    assert info["event"] == "memory_op"
    assert "before writing memory" in obs["tool_outputs"]["0:create_memory"]
    assert Mem0Factory.get_or_create(env.run_id).get_all(filters={"run_id": env.run_id})["results"] == []


def test_ingest_search_before_write_is_not_counted_as_direct_write():
    env = _new_env()
    env.reset()
    env.step([_tc("memory_search", query="Alice tea", limit=5)])
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    env.step([_tc("finish_event")])
    env.step([_tc("memory_search", query="Alice tea", limit=5)])
    env.step([_tc("answer_query", answer="jasmine tea")])
    _, reward, done, info = env.step([_tc("finish_event")])

    assert done
    assert reward == 1.0
    assert info["agentic_ingest_retrieval_tool_calls"] == 1
    assert info["agentic_ingest_events_with_observed_retrieval"] == 1
    assert info["agentic_ingest_write_tool_calls"] == 1
    assert info["agentic_ingest_write_without_observed_retrieval_turns"] == 0


def test_direct_ingest_write_soft_mode_is_counted_without_blocking():
    env = _new_env(strict_agentic_protocol=False)
    env.reset()
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    env.step([_tc("finish_event")])
    env.step([_tc("memory_search", query="Alice tea", limit=5)])
    env.step([_tc("answer_query", answer="jasmine tea")])
    _, reward, done, info = env.step([_tc("finish_event")])

    assert done
    assert reward == 1.0
    assert info["agentic_ingest_write_tool_calls"] == 1
    assert info["agentic_ingest_retrieval_tool_calls"] == 0
    assert info["agentic_ingest_write_without_observed_retrieval_turns"] == 1


def test_ingest_write_per_op_split_rides_terminal_info():
    """create/update/delete are counted separately and sum to the write bucket."""
    env = _new_env(strict_agentic_protocol=False)
    env.reset()
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    env.step([_tc("create_memory", content="Alice lives in Seattle.")])
    env.step([_tc("finish_event")])
    env.step([_tc("memory_search", query="Alice", limit=5)])
    env.step([_tc("answer_query", answer="jasmine tea")])
    _, _, done, info = env.step([_tc("finish_event")])

    assert done
    assert info["agentic_ingest_create_memory_tool_calls"] == 2
    assert info["agentic_ingest_update_memory_tool_calls"] == 0
    assert info["agentic_ingest_delete_memory_tool_calls"] == 0
    # Per-op counters partition the write bucket.
    assert (
        info["agentic_ingest_create_memory_tool_calls"]
        + info["agentic_ingest_update_memory_tool_calls"]
        + info["agentic_ingest_delete_memory_tool_calls"]
        == info["agentic_ingest_write_tool_calls"]
    )


def test_final_memory_count_snapshots_live_store():
    """Terminal info carries the live-store size at episode end."""
    env = _new_env(strict_agentic_protocol=False)
    env.reset()
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    env.step([_tc("create_memory", content="Alice lives in Seattle.")])
    env.step([_tc("finish_event")])
    env.step([_tc("memory_search", query="Alice", limit=5)])
    env.step([_tc("answer_query", answer="jasmine tea")])
    _, _, done, info = env.step([_tc("finish_event")])

    assert done
    assert info["agentic_final_memory_count"] == 2


def test_final_memory_count_zero_when_nothing_written():
    """An episode that writes nothing records a real 0 (not a missing key)."""
    env = _new_env(strict_agentic_protocol=False)
    env.reset()
    env.step([_tc("finish_event")])
    env.step([_tc("memory_search", query="Alice", limit=5)])
    env.step([_tc("answer_query", answer="unknown")])
    _, _, done, info = env.step([_tc("finish_event")])

    assert done
    assert info["agentic_final_memory_count"] == 0


def test_ingest_memory_search_limit_is_floored_by_hyperparameter():
    env = _new_env(agentic_search_limit=7, max_event_steps=0)
    env.reset()
    _seed_memories(env, 12)

    obs, _, done, info = env.step([_tc("memory_search", query="Alice", limit=1)])

    assert not done
    assert info["event"] == "memory_op"
    assert _memory_search_result_len(obs) == 7


def test_search_and_write_same_turn_rejects_write_in_strict_mode():
    env = _new_env()
    env.reset()
    obs, _, done, info = env.step([
        _tc("memory_search", query="Alice tea", limit=5),
        _tc("create_memory", content="Alice prefers jasmine tea."),
    ])

    assert not done
    assert info["event"] == "memory_op"
    assert "before writing memory" in obs["tool_outputs"]["1:create_memory"]
    assert Mem0Factory.get_or_create(env.run_id).get_all(filters={"run_id": env.run_id})["results"] == []

    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    env.step([_tc("finish_event")])
    env.step([_tc("memory_search", query="Alice tea", limit=5)])
    env.step([_tc("answer_query", answer="jasmine tea")])
    _, reward, done, info = env.step([_tc("finish_event")])

    assert done
    assert reward == 1.0
    assert info["agentic_ingest_retrieval_tool_calls"] == 1
    assert info["agentic_ingest_write_tool_calls"] == 1
    assert info["agentic_ingest_write_without_observed_retrieval_turns"] == 1


def test_ingest_can_skip_with_finish_event():
    env = _new_env()
    env.reset()
    obs, _, done, info = _finish_ingest(env)
    assert not done
    assert env.event_type == "query"
    assert info["event"] == "query_event_start"


def test_structured_workflow_tools_rejected_in_agentic_mode():
    env = _new_env()
    env.reset()
    obs, _, done, info = env.step([_tc("extract_memory_facts", facts=["x"])])
    assert not done
    assert info["event"] == "memory_op"
    assert "not available in agentic mode" in obs["tool_outputs"]["0:extract_memory_facts"]


def test_memory_get_all_rejected_in_agentic_mode():
    env = _new_env()
    env.reset()
    obs, _, done, info = env.step([_tc("memory_get_all", limit=50)])
    assert not done
    assert info["event"] == "memory_op"
    assert "not available in agentic mode" in obs["tool_outputs"]["0:memory_get_all"]


def test_answer_query_rejected_during_ingest():
    env = _new_env()
    env.reset()
    obs, _, done, info = env.step([_tc("answer_query", answer="too early")])
    assert not done
    assert info["event"] == "memory_op"
    assert "not available during ingest events" in obs["tool_outputs"]["0:answer_query"]


def test_query_search_answer_finish_terminates():
    env = _new_env()
    env.reset()
    env.step([_tc("memory_search", query="Alice tea", limit=5)])
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    env.step([_tc("finish_event")])

    obs, _, done, info = env.step([_tc("memory_search", query="Alice tea", limit=5)])
    assert not done
    assert info["event"] == "memory_op"
    assert "jasmine" in obs["tool_outputs"]["0:memory_search"]

    env.step([_tc("answer_query", answer="jasmine tea")])
    obs, reward, done, info = env.step([_tc("finish_event")])
    assert done
    assert reward == 1.0
    assert info["reason"] == "all_qa_answered"
    assert env.qa_answers == ["jasmine tea"]


@pytest.mark.parametrize("tool_name,args", [
    ("create_memory", {"content": "query-time pollution"}),
    ("update_memory", {"memory_id": "m1", "content": "query-time update"}),
    ("delete_memory", {"memory_id": "m1"}),
])
def test_query_event_rejects_write_tools(tool_name, args):
    env = _new_env()
    env.reset()
    env.step([_tc("memory_search", query="Alice tea", limit=5)])
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    env.step([_tc("finish_event")])
    before = Mem0Factory.get_or_create(env.run_id).get_all(filters={"run_id": env.run_id})

    obs, _, done, info = env.step([_tc(tool_name, **args)])

    after = Mem0Factory.get_or_create(env.run_id).get_all(filters={"run_id": env.run_id})
    assert not done
    assert info["event"] == "memory_op"
    assert f"tool '{tool_name}' is not available during query events" in obs["tool_outputs"][f"0:{tool_name}"]
    assert after == before


def test_memory_get_rejected_in_agentic_mode():
    # memory_get is not part of the agentic policy tool set: search already
    # returns full memory text, so there is no per-memory fetch step.
    env = _new_env()
    env.reset()
    obs, _, done, info = env.step([_tc("memory_get", memory_id="any-id")])
    assert not done
    assert info["event"] == "memory_op"
    assert "not available in agentic mode" in obs["tool_outputs"]["0:memory_get"]


def test_query_memory_search_limit_is_floored_by_hyperparameter():
    env = _new_env(agentic_query_search_limit=20, max_event_steps=0)
    env.reset()
    _seed_memories(env, 25)
    env.step([_tc("finish_event")])

    obs, _, done, info = env.step([_tc("memory_search", query="Alice", limit=5)])

    assert not done
    assert info["event"] == "memory_op"
    assert _memory_search_result_len(obs) == 20


def test_query_memory_search_missing_limit_uses_hyperparameter():
    env = _new_env(agentic_query_search_limit=11, max_event_steps=0)
    env.reset()
    _seed_memories(env, 15)
    env.step([_tc("finish_event")])

    obs, _, done, info = env.step([_tc("memory_search", query="Alice")])

    assert not done
    assert info["event"] == "memory_op"
    assert _memory_search_result_len(obs) == 11


def test_query_memory_search_allows_larger_policy_limit():
    env = _new_env(agentic_query_search_limit=4, max_event_steps=0)
    env.reset()
    _seed_memories(env, 12)
    env.step([_tc("finish_event")])

    obs, _, done, info = env.step([_tc("memory_search", query="Alice", limit=9)])

    assert not done
    assert info["event"] == "memory_op"
    assert _memory_search_result_len(obs) == 9


def test_query_memory_search_limit_is_capped_by_hyperparameter():
    env = _new_env(
        agentic_query_search_limit=20,
        agentic_search_max_limit=200,
        max_event_steps=0,
        max_steps=1000,
    )
    env.reset()
    _seed_memories(env, 250)
    env.step([_tc("finish_event")])

    obs, _, done, info = env.step([_tc("memory_search", query="Alice", limit=10000)])

    assert not done
    assert info["event"] == "memory_op"
    assert _memory_search_result_len(obs) == 200


def test_query_answer_without_observed_retrieval_is_rejected_in_strict_mode():
    env = _new_env()
    env.reset()
    env.step([_tc("finish_event")])

    obs, _, done, info = env.step([_tc("answer_query", answer="jasmine tea")])

    assert not done
    assert "before answer_query" in obs["tool_outputs"]["0:answer_query"]
    env.step([_tc("memory_search", query="Alice tea", limit=5)])
    env.step([_tc("answer_query", answer="jasmine tea")])
    _, reward, done, info = env.step([_tc("finish_event")])

    assert done
    assert reward == 1.0
    assert info["agentic_query_answer_tool_calls"] == 1
    assert info["agentic_query_retrieval_tool_calls"] == 1
    assert info["agentic_query_answer_without_observed_retrieval_turns"] == 1


def test_query_answer_without_observed_retrieval_soft_mode_is_counted():
    env = _new_env(strict_agentic_protocol=False)
    env.reset()
    env.step([_tc("finish_event")])
    env.step([_tc("answer_query", answer="jasmine tea")])
    _, reward, done, info = env.step([_tc("finish_event")])

    assert done
    assert reward == 1.0
    assert info["agentic_query_answer_tool_calls"] == 1
    assert info["agentic_query_retrieval_tool_calls"] == 0
    assert info["agentic_query_answer_without_observed_retrieval_turns"] == 1


def test_finish_event_bundled_with_memory_op_is_counted_and_absorbed():
    env = _new_env(strict_agentic_protocol=False)
    env.reset()
    obs, _, done, info = env.step([
        _tc("create_memory", content="Alice prefers jasmine tea."),
        _tc("finish_event"),
    ])

    assert not done  # the absorbed finish does not advance the event
    assert info["event"] == "finish_event_bundled_absorbed"
    # The non-finish call DID execute (soft mode: no retrieval gate) ...
    assert not obs["tool_outputs"]["0:create_memory"].startswith("error")
    assert Mem0Factory.get_or_create(env.run_id).get_all(filters={"run_id": env.run_id})["results"]
    # ... and only the finish itself was swallowed, with the guidance note.
    assert obs["tool_outputs"]["1:finish_event"].startswith("note:")
    assert "finish_event alone" in obs["tool_outputs"]["1:finish_event"]

    env.step([_tc("finish_event")])
    env.step([_tc("memory_search", query="Alice tea", limit=5)])
    env.step([_tc("answer_query", answer="jasmine tea")])
    _, reward, done, info = env.step([_tc("finish_event")])

    assert done
    assert reward == 1.0
    assert info["agentic_finish_bundled_turns"] == 1


def test_finish_event_bundled_write_still_gated_under_strict_protocol():
    # The absorbed finish must NOT advance the event: under the strict write
    # gate a [search, create, finish] bundle executes the search but rejects
    # the create (retrieval from the same response is not yet "observed"), so
    # advancing on the bundled finish would commit the chunk with zero writes.
    env = _new_env()
    env.reset()
    obs, _, done, info = env.step([
        _tc("memory_search", query="Alice tea", limit=5),
        _tc("create_memory", content="Alice prefers jasmine tea."),
        _tc("finish_event"),
    ])

    assert not done
    assert info["event"] == "finish_event_bundled_absorbed"
    # Search executed (not the old blanket rejection) ...
    assert "no tool calls in this response were executed" not in obs["tool_outputs"]["0:memory_search"]
    assert not obs["tool_outputs"]["0:memory_search"].startswith("error")
    # ... the write is still gated ...
    assert obs["tool_outputs"]["1:create_memory"].startswith("error")
    assert Mem0Factory.get_or_create(env.run_id).get_all(filters={"run_id": env.run_id})["results"] == []
    # ... and the event did not advance, so the NEXT turn can write legally.
    obs2, _, done2, _ = env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    assert not done2
    assert not obs2["tool_outputs"]["0:create_memory"].startswith("error")
    assert Mem0Factory.get_or_create(env.run_id).get_all(filters={"run_id": env.run_id})["results"]


def test_bundled_duplicate_search_still_feeds_stall_guard():
    # The absorbed finish is excluded from the duplicate-stall denominator:
    # alternating [dup_search, finish_event] must still trip the guard rather
    # than dodge it forever.
    env = _new_env(max_consecutive_duplicate_search=2, max_event_steps=0)
    env.reset()
    assert env.event_type == "ingest"
    env.step([_tc("memory_search", query="loop", limit=1)])  # new → streak 0
    _, _, _, info1 = env.step([_tc("memory_search", query="loop", limit=1), _tc("finish_event")])
    assert "forced_advance_on_duplicate_search" not in info1  # dup → streak 1
    _, _, done, info2 = env.step([_tc("memory_search", query="loop", limit=1), _tc("finish_event")])
    assert not done
    assert info2.get("forced_advance_on_duplicate_search") is True  # dup → 2 → advance
    assert env.event_type == "query"


def test_ingest_event_timeout_auto_advances_to_query():
    env = _new_env(max_event_steps=2)
    env.reset()
    env.step([_tc("memory_search", query="loop", limit=1)])
    obs, _, done, info = env.step([_tc("memory_search", query="loop", limit=1)])
    assert not done
    assert env.event_type == "query"
    assert info["event_truncated"] is True
    assert info["truncated_event_type"] == "ingest"
    assert info["event_step_count"] == 2
    assert "EVENT TYPE: query" in obs["question"]


def test_query_event_timeout_submits_empty_answer_in_self_answer_mode():
    env = _new_env(max_event_steps=2)
    env.reset()
    env.step([_tc("finish_event")])
    env.step([_tc("memory_search", query="loop", limit=1)])
    obs, reward, done, info = env.step([_tc("memory_search", query="loop", limit=1)])
    assert done
    assert reward == 0.0
    assert info["event_truncated"] is True
    assert info["truncated_event_type"] == "query"
    assert env.qa_answers == [""]


def test_query_event_timeout_preserves_pending_answer():
    env = _new_env(max_event_steps=2)
    env.reset()
    env.step([_tc("finish_event")])
    env.step([_tc("memory_search", query="Alice tea", limit=1)])
    obs, reward, done, info = env.step([_tc("answer_query", answer="jasmine tea")])
    assert done
    assert reward == 1.0
    assert info["event_truncated"] is True
    assert env.qa_answers == ["jasmine tea"]


def test_finish_query_requires_answer_in_self_answer_mode():
    env = _new_env()
    env.reset()
    env.step([_tc("finish_event")])
    obs, reward, done, info = env.step([_tc("finish_event")])
    assert not done
    assert reward == 0.0
    assert info["event"] == "finish_event_requires_answer"
    assert "answer_query must be called" in obs["tool_outputs"]["0:finish_event"]


class _Answerer:
    def __init__(self):
        self.calls = []

    def synthesize(self, question, memories, reference_date=""):
        self.calls.append((question, memories, reference_date))
        return "external answer"


def test_external_answerer_finish_requires_retrieval_in_strict_mode():
    answerer = _Answerer()
    env = _new_env(external_answerer=answerer)
    env.reset()
    env.step([_tc("finish_event")])

    obs, reward, done, info = env.step([_tc("finish_event")])

    assert not done
    assert reward == 0.0
    assert info["event"] == "finish_event_requires_retrieval"
    assert "before finish_event" in obs["tool_outputs"]["0:finish_event"]
    assert answerer.calls == []


def test_external_answerer_allows_empty_evidence_after_retrieval_attempt():
    answerer = _Answerer()
    env = _new_env(external_answerer=answerer)
    env.reset()
    env.step([_tc("finish_event")])

    env.step([_tc("memory_search", query="no matching memory", limit=5)])
    obs, reward, done, info = env.step([_tc("finish_event")])

    assert done
    assert reward == 1.0
    assert env.qa_answers == ["external answer"]
    assert answerer.calls
    assert answerer.calls[0][1] == []


def test_external_answerer_query_uses_finish_event():
    answerer = _Answerer()
    env = _new_env(external_answerer=answerer)
    env.reset()
    env.step([_tc("memory_search", query="Alice tea", limit=5)])
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    env.step([_tc("finish_event")])

    env.step([_tc("memory_search", query="Alice tea", limit=5)])
    obs, reward, done, info = env.step([_tc("finish_event")])
    assert done
    assert reward == 1.0
    assert env.qa_answers == ["external answer"]
    assert answerer.calls
    assert any("jasmine" in m["memory"] for m in answerer.calls[0][1])
    retrieved = next(m for m in answerer.calls[0][1] if "jasmine" in m["memory"])
    assert retrieved["updated_at"] == "2024-01-01T00:00:00+00:00"
    assert "created_at" not in retrieved


def test_external_answerer_query_timeout_invokes_answerer_after_retrieval_attempt():
    answerer = _Answerer()
    env = _new_env(external_answerer=answerer, max_event_steps=0)
    env.reset()
    env.step([_tc("memory_search", query="Alice tea", limit=5)])
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    env.step([_tc("finish_event")])
    env.max_event_steps = 2

    env.step([_tc("memory_search", query="Alice tea", limit=5)])
    obs, reward, done, info = env.step([_tc("memory_search", query="Alice tea", limit=5)])
    assert done
    assert reward == 1.0
    assert info["event_truncated"] is True
    assert info["truncated_event_type"] == "query"
    assert env.qa_answers == ["external answer"]
    assert answerer.calls


def test_external_answerer_query_timeout_force_advances_with_zero_retrieval():
    """Deadlock regression: a query event that never produced a parseable
    memory_search must still force-advance at max_event_steps in
    external-answerer strict mode. The strict search-before-finish guard used to
    block EVERY forced-advance path (all funnel through _timeout_query_event ->
    _finish_query_event), so a base policy with a broken tool-call format spun
    until the prompt blew the context window. forced=True now bypasses the guard.
    """
    answerer = _Answerer()
    env = _new_env(external_answerer=answerer, max_event_steps=2)
    env.reset()
    env.step([_tc("finish_event")])  # skip the single ingest chunk -> query

    # `finish` is the rllm parse-failure fallback name (invalid here); no
    # successful memory_search ever happens, so _event_observed_retrieval stays
    # False — exactly the case the guard used to deadlock on.
    _obs1, _r1, done1, _info1 = env.step([_tc("finish")])
    assert not done1
    assert env.event_type == "query"

    _obs2, _reward, done, info = env.step([_tc("finish")])  # event_step_count == 2
    assert done
    assert info["event_truncated"] is True
    assert info["truncated_event_type"] == "query"
    assert env.qa_answers == ["external answer"]
    assert answerer.calls
    assert answerer.calls[0][1] == []  # synthesized from empty evidence


def test_external_answerer_invalid_action_force_advances_query_with_zero_retrieval():
    """The repeated-invalid stall guard must also force a zero-retrieval query
    event forward in external strict mode — it routes through the same
    _timeout_query_event(forced=True) path as the step-count timeout."""
    answerer = _Answerer()
    env = _new_env(external_answerer=answerer, max_consecutive_invalid_actions=3)
    env.reset()
    env.step([_tc("finish_event")])  # skip ingest -> query

    env.step([_tc("finish")])
    env.step([_tc("finish")])
    _obs, _reward, done, info = env.step([_tc("finish")])  # 3rd hits the cap

    assert info["forced_advance_on_invalid"] is True
    assert info["stalled_event_type"] == "query"
    assert info["invalid_action_count"] == 3
    assert done
    assert env.qa_answers == ["external answer"]
    assert answerer.calls
    assert answerer.calls[0][1] == []


def test_external_answerer_voluntary_finish_spam_eventually_advances():
    """A policy that only ever emits a (legal) finish_event with zero retrieval
    is rejected each turn but is NOT an invalid action, so the invalid/duplicate
    stall guards never fire. The finish branch returns before _finalize_step, so
    the step-count timeout is applied explicitly there; verify it force-advances
    at max_event_steps instead of spinning until the global max_steps / context
    limit."""
    answerer = _Answerer()
    env = _new_env(external_answerer=answerer, max_event_steps=3)
    env.reset()
    env.step([_tc("finish_event")])  # skip ingest -> query

    # The first max_event_steps-1 voluntary finishes are rejected (need search).
    for _ in range(2):
        _obs, _r, done, info = env.step([_tc("finish_event")])
        assert not done
        assert info["event"] == "finish_event_requires_retrieval"
        assert env._consecutive_invalid_actions == 0  # noqa: SLF001 (finish_event is legal)

    # The max_event_steps-th step trips the step-count timeout -> force advance.
    _obs, _reward, done, info = env.step([_tc("finish_event")])
    assert done
    assert info["event_truncated"] is True
    assert info["truncated_event_type"] == "query"
    assert env.qa_answers == ["external answer"]
    assert answerer.calls and answerer.calls[0][1] == []


def test_answer_query_rejected_in_external_answerer_mode():
    env = _new_env(external_answerer=_Answerer())
    env.reset()
    env.step([_tc("finish_event")])
    obs, _, done, info = env.step([_tc("answer_query", answer="bad")])
    assert not done
    assert info["event"] == "memory_op"
    assert "unavailable" in obs["tool_outputs"]["0:answer_query"]


def test_query_only_task_starts_at_query_event():
    task = {
        "conversation_id": "query_only",
        "conversation": [],
        "question": "What does Alice like?",
        "answer": ["tea"],
    }
    env = AgenticMemoryEnv.from_dict({**task, "tool_map": TOOL_MAP, "reward_fn": _stub_reward})
    obs, info = env.reset()
    assert env.event_type == "query"
    assert "EVENT TYPE: query" in obs["question"]
    assert info["num_qa"] == 1


def test_max_steps_truncation_runs_cleanup():
    env = AgenticMemoryEnv.from_dict(
        {
            **_make_task(num_qa=1),
            "tool_map": TOOL_MAP,
            "reward_fn": _stub_reward,
            "max_steps": 2,
        }
    )
    env.reset()
    rid = env.run_id
    env.step([_tc("memory_search", query="one")])
    obs, reward, done, info = env.step([_tc("create_memory", content="one")])
    assert done
    assert info["truncated"] is True
    assert info["reason"] == "max_steps"
    assert env.run_id is None
    assert rid not in Mem0Factory.active_run_ids()


def test_agentic_finish_truncated_passes_info_to_reward_fn_format_bonus_zero():
    task = {
        "conversation_id": "agentic_truncated_reward",
        "conversation": [],
        "qa_pairs": [{"question": "What is the answer?", "answer": ["c"], "category": "1"}],
        "data_source": "locomo",
    }
    env = AgenticMemoryEnv.from_dict({
        **task,
        "tool_map": TOOL_MAP,
        "reward_fn": memory_reward_fn,
        "max_steps": 10,
        "max_event_steps": 0,
    })
    env.reset()
    env.qa_answers = ["c"]
    obs, reward, done, info = env._finish(reason="max_steps", truncated=True)  # noqa: SLF001

    assert done
    assert info["truncated"] is True
    assert info["metadata"]["avg_f1"] == 1.0
    assert info["metadata"]["format_bonus"] == 0.0
    assert reward == 1.0


def test_extra_reward_info_passes_write_count_to_reward_fn():
    """The agentic env surfaces agentic_ingest_write_tool_calls into the reward
    fn's info dict (the heuristic-shaping write signal, tmp3 §七③)."""
    captured = {}

    def _spy_reward(task_info, action, info=None):
        captured["info"] = dict(info or {})
        return RewardOutput(reward=0.0, metadata={}, is_correct=False)

    env = _new_env()
    env.reset()
    # Seed one create_memory so the write counter is non-zero.
    env.strict_agentic_protocol = False
    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    env.strict_agentic_protocol = True
    env.reward_fn = _spy_reward

    env.qa_answers = ["jasmine tea"]
    env._finish(reason="manual", truncated=False)  # noqa: SLF001

    assert "agentic_ingest_write_tool_calls" in captured["info"]
    assert captured["info"]["agentic_ingest_write_tool_calls"] >= 1


def test_extra_reward_info_zero_when_no_write():
    """No create_memory → write count 0, still present in info (so the reward
    fn's write penalty can fire rather than degrade to 'no signal')."""
    captured = {}

    def _spy_reward(task_info, action, info=None):
        captured["info"] = dict(info or {})
        return RewardOutput(reward=0.0, metadata={}, is_correct=False)

    env = _new_env()
    env.reset()
    env.reward_fn = _spy_reward
    env.qa_answers = ["jasmine tea"]
    env._finish(reason="manual", truncated=False)  # noqa: SLF001

    assert captured["info"]["agentic_ingest_write_tool_calls"] == 0


def test_base_memory_env_extra_reward_info_is_empty():
    """The base MemoryEnv hook returns {} so a non-agentic subclass never injects
    agentic keys — the reward fn then degrades to 'wrote_memory=True' (no penalty).
    MemoryEnv is an abstract shared base now, so call the base hook explicitly on
    a concrete instance (the agentic override is bypassed)."""
    from uni_mem.environments.memory_env import MemoryEnv

    env = _new_env()
    assert MemoryEnv._extra_reward_info(env) == {}  # noqa: SLF001


# ---------------------------------------------------------- stall guard
# Repeated unparseable tool calls surface as rllm's `finish` fallback action
# (tool_agent.py:132-144). At temperature=0 the policy repeats them forever, so
# the env force-advances the event after N consecutive invalid actions.


def test_repeated_finish_fallback_force_advances_ingest_event():
    """3 consecutive `finish` fallbacks force the stalled ingest to advance
    instead of spinning until max_event_steps."""
    env = _new_env(max_consecutive_invalid_actions=3)
    env.reset()
    assert env.event_type == "ingest"

    # First two are below the cap: still ingest, counter climbs, no advance.
    for expected in (1, 2):
        obs, _, done, info = env.step([_tc("finish")])
        assert not done
        assert env.event_type == "ingest"
        assert env._consecutive_invalid_actions == expected  # noqa: SLF001
        assert "forced_advance_on_invalid" not in info
        assert "0:finish" in obs["tool_outputs"]

    # Third hits the cap: force-advance the event (single chunk -> query).
    _, _, done, info = env.step([_tc("finish")])
    assert info["forced_advance_on_invalid"] is True
    assert info["stalled_event_type"] == "ingest"
    assert info["invalid_action_count"] == 3
    assert env.event_type == "query"
    assert env._consecutive_invalid_actions == 0  # noqa: SLF001 (reset on advance)


def test_legal_action_resets_invalid_streak():
    """A legal tool name resets the streak, so a transient format blip does not
    skip a chunk and later invalids start counting from zero again."""
    env = _new_env(max_consecutive_invalid_actions=3)
    env.reset()

    env.step([_tc("finish")])
    env.step([_tc("finish")])
    assert env._consecutive_invalid_actions == 2  # noqa: SLF001

    # A legal search (allowed during ingest) resets the streak.
    env.step([_tc("memory_search", query="Alice", limit=5)])
    assert env._consecutive_invalid_actions == 0  # noqa: SLF001

    # Two more invalids: back to 2, still below cap -> no forced advance.
    env.step([_tc("finish")])
    _, _, done, info = env.step([_tc("finish")])
    assert not done
    assert env.event_type == "ingest"
    assert env._consecutive_invalid_actions == 2  # noqa: SLF001
    assert "forced_advance_on_invalid" not in info


def test_invalid_action_hint_states_real_cause():
    """The empty action and the `finish` fallback share the same diagnostic
    hint (real cause + wire format), not a misleading 'tool not available'."""
    env = _new_env()
    env.reset()

    obs_fallback, _, _, _ = env.step([_tc("finish")])
    hint = obs_fallback["tool_outputs"]["0:finish"]
    assert '"name"' in hint and "<tool_call>" in hint
    assert "not available" not in hint

    env.reset()
    obs_empty, _, _, _ = env.step([])
    assert obs_empty["tool_outputs"]["0:empty"] == hint


def test_stall_guard_disabled_when_threshold_non_positive():
    """max_consecutive_invalid_actions<=0 disables the guard: the streak still
    counts but never force-advances (max_event_steps stays the only cap)."""
    env = _new_env(max_consecutive_invalid_actions=0)
    env.reset()

    for _ in range(5):
        _, _, done, info = env.step([_tc("finish")])
        assert not done
        assert env.event_type == "ingest"
        assert "forced_advance_on_invalid" not in info
    assert env._consecutive_invalid_actions == 5  # noqa: SLF001


# ---------------------------------------------------------- duplicate-search gate
# + per-event output-token budget + per-event state reset (harness 防崩去噪)


def _seed_mem0_direct(env: AgenticMemoryEnv, n: int, prefix: str = "Alice durable memory") -> None:
    """Seed memories straight into the backend, bypassing env.step.

    Used where the test must NOT consume env steps or accumulate the per-event
    output-token estimate before the search under test runs.
    """
    mem = Mem0Factory.get_or_create(env.run_id)
    for i in range(n):
        mem.add_raw(content=f"{prefix} {i} " + "x" * 40, run_id=env.run_id)


def _count_search_calls(env: AgenticMemoryEnv) -> dict:
    """Wrap the backend's search() with a call counter; returns the counter."""
    mem = Mem0Factory.get_or_create(env.run_id)
    counter = {"n": 0}
    original = mem.search

    def _counting(*a, **k):
        counter["n"] += 1
        return original(*a, **k)

    mem.search = _counting  # type: ignore[method-assign]
    return counter


def test_duplicate_search_short_circuits_without_hitting_mem0():
    """A repeat of the same (normalized query, effective limit) in one event is
    short-circuited: it returns the hint and does NOT re-query the backend."""
    env = _new_env(max_event_steps=0)  # disable step timeout; isolate the gate
    env.reset()
    _seed_mem0_direct(env, 3)
    counter = _count_search_calls(env)

    obs1, _, _, _ = env.step([_tc("memory_search", query="Alice", limit=5)])
    assert counter["n"] == 1
    assert _memory_search_result_len(obs1) >= 1  # really hit the backend

    obs2, _, done, _ = env.step([_tc("memory_search", query="Alice", limit=5)])
    assert counter["n"] == 1  # NOT queried again
    assert obs2["tool_outputs"]["0:memory_search"] == _DUPLICATE_SEARCH_HINT
    assert not done
    assert env._consecutive_duplicate_search == 1  # noqa: SLF001


def test_distinct_searches_are_not_treated_as_duplicates():
    """Different normalized queries both hit the backend and never short-circuit;
    the duplicate streak stays at 0."""
    env = _new_env(max_event_steps=0)
    env.reset()
    _seed_mem0_direct(env, 3)
    counter = _count_search_calls(env)

    env.step([_tc("memory_search", query="Alice", limit=5)])
    obs2, _, _, _ = env.step([_tc("memory_search", query="Bob elsewhere", limit=5)])

    assert counter["n"] == 2
    assert obs2["tool_outputs"]["0:memory_search"] != _DUPLICATE_SEARCH_HINT
    assert env._consecutive_duplicate_search == 0  # noqa: SLF001


def test_consecutive_duplicate_searches_force_event_advance():
    """After max_consecutive_duplicate_search repeats the event is force-advanced
    via the same path as the step timeout (no write/answer needed)."""
    env = _new_env(max_event_steps=0, max_consecutive_duplicate_search=2)
    env.reset()
    assert env.event_type == "ingest"

    env.step([_tc("memory_search", query="Alice", limit=5)])   # new → streak 0
    _, _, _, info1 = env.step([_tc("memory_search", query="Alice", limit=5)])  # dup → 1
    assert "forced_advance_on_duplicate_search" not in info1

    _, _, _, info2 = env.step([_tc("memory_search", query="Alice", limit=5)])  # dup → 2 → advance
    assert info2.get("forced_advance_on_duplicate_search") is True
    assert info2.get("duplicate_search_count") == 2
    assert env._agentic_stats["agentic_forced_advance_duplicate_search"] == 1  # noqa: SLF001
    # single ingest chunk → advancing it lands on the query event
    assert env.event_type == "query"


def test_duplicate_search_gate_disabled_when_threshold_non_positive():
    """max_consecutive_duplicate_search<=0 is a full off-switch: no signature
    tracking, no short-circuit, no force-advance — every search hits the backend
    (the output-budget gate still backstops crashes independently)."""
    env = _new_env(max_event_steps=0, max_consecutive_duplicate_search=0)
    env.reset()
    _seed_mem0_direct(env, 3)
    counter = _count_search_calls(env)

    for _ in range(5):
        obs, _, _, info = env.step([_tc("memory_search", query="Alice", limit=5)])
        assert obs["tool_outputs"]["0:memory_search"] != _DUPLICATE_SEARCH_HINT
        assert "forced_advance_on_duplicate_search" not in info
    assert counter["n"] == 5  # every search reached the backend
    assert env.event_type == "ingest"
    assert env._event_search_signatures == set()  # noqa: SLF001  (not tracked)


def test_event_output_budget_forces_finish():
    """When the cumulative tool-output estimate crosses max_event_output_tokens
    the event is force-finished before the prompt could trip truncation."""
    env = _new_env(
        max_event_steps=0,
        max_consecutive_duplicate_search=0,  # isolate the budget gate
        max_event_output_tokens=10,          # tiny: one real search crosses it
    )
    env.reset()
    _seed_mem0_direct(env, 5)
    assert env.event_type == "ingest"

    _, _, _, info = env.step([_tc("memory_search", query="Alice", limit=10)])

    assert info.get("event_output_budget_exceeded") is True
    assert info.get("event_output_tokens_est", 0) >= 10
    assert env._agentic_stats["agentic_event_output_budget_trips"] == 1  # noqa: SLF001
    assert env.event_type == "query"  # single ingest chunk → advanced to query


def test_event_output_budget_disabled_when_non_positive():
    """max_event_output_tokens<=0 disables the gate even with large outputs."""
    env = _new_env(max_event_steps=0, max_event_output_tokens=0)
    env.reset()
    _seed_mem0_direct(env, 5)

    _, _, _, info = env.step([_tc("memory_search", query="Alice", limit=10)])

    assert "event_output_budget_exceeded" not in info
    assert env.event_type == "ingest"


def test_search_signatures_reset_across_events():
    """Signatures are per-event: the same search reused in the next event hits
    the backend again instead of short-circuiting."""
    env = _new_env(
        max_event_steps=0,
        agentic_search_limit=5,
        agentic_query_search_limit=5,  # equal floors → identical effective limit
    )
    env.reset()
    _seed_mem0_direct(env, 2)

    obs_ingest, _, _, _ = env.step([_tc("memory_search", query="Alice", limit=5)])
    assert obs_ingest["tool_outputs"]["0:memory_search"] != _DUPLICATE_SEARCH_HINT
    env.step([_tc("finish_event")])  # advance ingest → query, reset per-event state
    assert env.event_type == "query"
    assert env._event_search_signatures == set()  # noqa: SLF001

    obs_query, _, _, _ = env.step([_tc("memory_search", query="Alice", limit=5)])
    assert obs_query["tool_outputs"]["0:memory_search"] != _DUPLICATE_SEARCH_HINT
    assert _memory_search_result_len(obs_query) >= 1


def test_reset_event_state_clears_all_per_event_counters():
    """_reset_event_state zeroes every per-event guard in one place so a new
    field can't be added to one advance path and forgotten in another."""
    env = _new_env()
    env.reset()
    env.event_step_count = 7
    env._consecutive_invalid_actions = 3          # noqa: SLF001
    env._event_observed_retrieval = True          # noqa: SLF001
    env._event_search_signatures = {("alice", 5)}  # noqa: SLF001
    env._consecutive_duplicate_search = 2          # noqa: SLF001
    env._event_output_tokens_est = 999             # noqa: SLF001
    env._event_search_count = 4                    # noqa: SLF001

    env._reset_event_state()  # noqa: SLF001

    assert env.event_step_count == 0
    assert env._consecutive_invalid_actions == 0   # noqa: SLF001
    assert env._event_observed_retrieval is False  # noqa: SLF001
    assert env._event_search_signatures == set()   # noqa: SLF001
    assert env._consecutive_duplicate_search == 0  # noqa: SLF001
    assert env._event_output_tokens_est == 0       # noqa: SLF001
    assert env._event_search_count == 0            # noqa: SLF001


# ---------------------------------------------------------------- search_limit_mode


def test_cap_only_mode_respects_smaller_policy_limit():
    """search_limit_mode='cap_only': an explicit limit below the event value is
    honored verbatim (NOT floored up), so limit is a real learnable action."""
    env = _new_env(
        agentic_query_search_limit=20,
        search_limit_mode="cap_only",
        max_event_steps=0,
    )
    env.reset()
    _seed_memories(env, 25)
    env.step([_tc("finish_event")])

    obs, _, done, info = env.step([_tc("memory_search", query="Alice", limit=5)])

    assert not done
    assert info["event"] == "memory_op"
    assert _memory_search_result_len(obs) == 5  # floor mode would return 20


def test_cap_only_mode_missing_limit_uses_event_default():
    """cap_only still fills in the event value when the agent omits limit."""
    env = _new_env(
        agentic_query_search_limit=11,
        search_limit_mode="cap_only",
        max_event_steps=0,
    )
    env.reset()
    _seed_memories(env, 15)
    env.step([_tc("finish_event")])

    obs, _, done, _ = env.step([_tc("memory_search", query="Alice")])
    assert _memory_search_result_len(obs) == 11


def test_cap_only_mode_still_enforces_hard_ceiling():
    env = _new_env(
        agentic_query_search_limit=20,
        agentic_search_max_limit=200,
        search_limit_mode="cap_only",
        max_event_steps=0,
        max_steps=1000,
    )
    env.reset()
    _seed_memories(env, 250)
    env.step([_tc("finish_event")])

    obs, _, _, _ = env.step([_tc("memory_search", query="Alice", limit=10000)])
    assert _memory_search_result_len(obs) == 200


def test_cap_only_mode_clamps_zero_to_one():
    """A degenerate limit<=0 is clamped to 1 (not floored to the event value)."""
    env = _new_env(
        agentic_query_search_limit=20,
        search_limit_mode="cap_only",
        max_event_steps=0,
    )
    env.reset()
    _seed_memories(env, 5)
    env.step([_tc("finish_event")])

    obs, _, _, _ = env.step([_tc("memory_search", query="Alice", limit=0)])
    assert _memory_search_result_len(obs) == 1


def test_floor_mode_is_the_default():
    """Absent the knob, legacy floor semantics apply (smaller limit raised)."""
    env = _new_env(agentic_query_search_limit=20, max_event_steps=0)
    env.reset()
    assert env.search_limit_mode == "floor"
    _seed_memories(env, 25)
    env.step([_tc("finish_event")])

    obs, _, _, _ = env.step([_tc("memory_search", query="Alice", limit=5)])
    assert _memory_search_result_len(obs) == 20


def test_invalid_search_limit_mode_rejected():
    with pytest.raises(ValueError, match="search_limit_mode"):
        _new_env(search_limit_mode="nonsense")


# ---------------------------------------------------------------- max_searches_per_event


def test_search_budget_blocks_after_limit_without_forced_advance():
    """After max_searches_per_event executed searches, further searches return
    the budget-exhausted hint and DO NOT advance the event (agent keeps its
    remaining steps to write / answer)."""
    env = _new_env(
        max_event_steps=0,
        max_consecutive_duplicate_search=0,  # isolate the budget gate
        max_searches_per_event=2,
        agentic_query_search_limit=5,
    )
    env.reset()
    _seed_memories(env, 10)
    env.step([_tc("finish_event")])  # advance to query

    o1, _, d1, i1 = env.step([_tc("memory_search", query="q one", limit=5)])
    o2, _, d2, i2 = env.step([_tc("memory_search", query="q two", limit=5)])
    o3, _, d3, i3 = env.step([_tc("memory_search", query="q three", limit=5)])

    assert _memory_search_result_len(o1) >= 1
    assert _memory_search_result_len(o2) >= 1
    # 3rd is over budget: hint, no execution, no advance.
    assert o3["tool_outputs"]["0:memory_search"] == _SEARCH_BUDGET_EXHAUSTED_HINT
    assert not d3
    assert env.event_type == "query"
    assert env._agentic_stats["agentic_search_budget_blocked_calls"] == 1  # noqa: SLF001
    assert env._event_search_count == 2  # noqa: SLF001 — blocked call didn't count


def test_search_budget_resets_across_events():
    """The per-event search budget is fresh each event."""
    env = _new_env(
        max_event_steps=0,
        max_consecutive_duplicate_search=0,
        max_searches_per_event=1,
        agentic_search_limit=5,
        agentic_query_search_limit=5,
    )
    env.reset()
    _seed_memories(env, 10)

    # ingest event: one search allowed, second blocked.
    env.step([_tc("memory_search", query="ing one", limit=5)])
    ob, _, _, _ = env.step([_tc("memory_search", query="ing two", limit=5)])
    assert ob["tool_outputs"]["0:memory_search"] == _SEARCH_BUDGET_EXHAUSTED_HINT
    env.step([_tc("finish_event")])  # advance to query

    # query event: budget refreshed, first search executes again.
    oq, _, _, _ = env.step([_tc("memory_search", query="ing one", limit=5)])
    assert oq["tool_outputs"]["0:memory_search"] != _SEARCH_BUDGET_EXHAUSTED_HINT
    assert _memory_search_result_len(oq) >= 1


def test_search_budget_does_not_count_duplicates():
    """A short-circuited duplicate search must not consume the budget."""
    env = _new_env(
        max_event_steps=0,
        max_consecutive_duplicate_search=5,
        max_searches_per_event=2,
        agentic_query_search_limit=5,
    )
    env.reset()
    _seed_memories(env, 10)
    env.step([_tc("finish_event")])  # query

    env.step([_tc("memory_search", query="same", limit=5)])       # counts (1)
    dup, _, _, _ = env.step([_tc("memory_search", query="same", limit=5)])  # duplicate
    assert dup["tool_outputs"]["0:memory_search"] == _DUPLICATE_SEARCH_HINT
    # budget still has 1 slot: a NEW query executes rather than being blocked.
    fresh, _, _, _ = env.step([_tc("memory_search", query="other", limit=5)])
    assert fresh["tool_outputs"]["0:memory_search"] != _SEARCH_BUDGET_EXHAUSTED_HINT
    assert _memory_search_result_len(fresh) >= 1
    assert env._event_search_count == 2  # noqa: SLF001


def test_search_budget_disabled_when_non_positive():
    """max_searches_per_event<=0 = unlimited (default)."""
    env = _new_env(
        max_event_steps=0,
        max_consecutive_duplicate_search=0,
        max_searches_per_event=0,
        agentic_query_search_limit=5,
    )
    env.reset()
    assert env.max_searches_per_event == 0
    _seed_memories(env, 10)
    env.step([_tc("finish_event")])

    for i in range(6):
        o, _, _, _ = env.step([_tc("memory_search", query=f"q{i}", limit=5)])
        assert o["tool_outputs"]["0:memory_search"] != _SEARCH_BUDGET_EXHAUSTED_HINT


# --------------- SwanLab gap-audit counters (monitoring-only, 2026-07-19) ----
# These pin the _agentic_stats counters added so invalid actions / stall-guard
# firings / tool errors / retrieval yield reach batch/* via the terminal-info
# flatten + EPISODE_METRIC_KEYS whitelist.


def test_invalid_action_and_forced_advance_counters_reach_terminal_info():
    """Invalid steps are counted cumulatively, and a stall-guard forced advance
    on the episode's LAST event still lands both counters on the terminal info
    (the count-before-advance ordering the _finish flatten requires)."""
    answerer = _Answerer()
    env = _new_env(external_answerer=answerer, max_consecutive_invalid_actions=3)
    env.reset()
    env.step([_tc("finish_event")])  # skip ingest -> query

    env.step([_tc("finish")])
    env.step([_tc("finish")])
    _obs, _reward, done, info = env.step([_tc("finish")])  # cap -> advance -> episode end

    assert done
    assert info["agentic_invalid_action_steps"] == 3
    assert info["agentic_forced_advance_invalid"] == 1
    assert info["agentic_event_timeouts"] == 0


def test_event_timeout_counter_counts_step_budget_advances():
    """The max_event_steps timeout increments agentic_event_timeouts (and not
    the invalid-streak forced-advance counter)."""
    answerer = _Answerer()
    env = _new_env(external_answerer=answerer, max_event_steps=2)
    env.reset()
    env.step([_tc("finish_event")])  # skip ingest -> query

    env.step([_tc("finish")])
    _obs, _reward, done, info = env.step([_tc("finish")])  # event_step_count == 2

    assert done
    assert info["event_truncated"] is True
    assert info["agentic_event_timeouts"] == 1
    assert info["agentic_forced_advance_invalid"] == 0
    assert info["agentic_invalid_action_steps"] == 2


def test_tool_error_counters_split_validation_vs_backend(monkeypatch):
    """agentic_tool_error_calls counts every error an EXECUTED tool forward
    returned to the model (env dispatch-gate rejections have their own
    counters); agentic_tool_backend_errors only the exception-shaped subset
    (the "{Type}: {msg}" format every tool except-block produces)."""
    env = _new_env()
    env.reset()
    env.strict_agentic_protocol = False  # let create_memory reach the tool

    obs, _, _, _ = env.step([_tc("create_memory", content="")])
    assert "must be a non-empty string" in obs["tool_outputs"]["0:create_memory"]
    assert env._agentic_stats["agentic_tool_error_calls"] == 1  # noqa: SLF001
    assert env._agentic_stats["agentic_tool_backend_errors"] == 0  # noqa: SLF001

    mem = Mem0Factory.get_or_create(env.run_id)

    def _boom(**kwargs):
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(mem, "add_raw", _boom)
    obs, _, _, _ = env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    assert "RuntimeError" in obs["tool_outputs"]["0:create_memory"]
    assert env._agentic_stats["agentic_tool_error_calls"] == 2  # noqa: SLF001
    assert env._agentic_stats["agentic_tool_backend_errors"] == 1  # noqa: SLF001


def test_search_yield_counters_count_empty_and_hits():
    """agentic_empty_search_calls counts zero-result searches;
    agentic_search_hits_total accumulates returned items."""
    env = _new_env()
    env.reset()

    env.step([_tc("memory_search", query="unrelated zebra")])  # empty store
    assert env._agentic_stats["agentic_empty_search_calls"] == 1  # noqa: SLF001
    assert env._agentic_stats["agentic_search_hits_total"] == 0  # noqa: SLF001

    env.step([_tc("create_memory", content="Alice prefers jasmine tea.")])
    env.step([_tc("memory_search", query="jasmine")])
    assert env._agentic_stats["agentic_empty_search_calls"] == 1  # noqa: SLF001
    assert env._agentic_stats["agentic_search_hits_total"] >= 1  # noqa: SLF001


def _drive_self_answer_episode(env):
    """reset -> finish ingest -> search -> answer -> finish: one full episode."""
    env.reset()
    env.step([_tc("finish_event")])  # ingest -> query
    env.step([_tc("memory_search", query="Alice tea")])
    env.step([_tc("answer_query", answer="jasmine tea")])
    return env.step([_tc("finish_event")])


def test_reward_error_flag_zero_on_success():
    env = _new_env()
    _obs, _reward, done, info = _drive_self_answer_episode(env)
    assert done
    assert info["reward_error_flag"] == 0.0
    assert "reward_error" not in info["metadata"]


def test_reward_error_flag_one_when_reward_fn_raises():
    """A crashed reward fn must be visible as a flagged terminal scalar, not an
    ordinary reward=0 episode."""

    def _boom_reward(task_info, action):
        raise ValueError("judge endpoint dead")

    env = _new_env(reward_fn=_boom_reward)
    _obs, reward, done, info = _drive_self_answer_episode(env)
    assert done
    assert reward == 0.0
    assert info["reward_error_flag"] == 1.0
    assert info["metadata"]["reward_error"].startswith("ValueError")


def test_backend_error_counter_excludes_hallucinated_id_misses(monkeypatch):
    """A hallucinated/stale memory_id raises mem0's not-found ValueError —
    exception-shaped, but a policy mistake: counted in error_calls, EXCLUDED
    from the infra-alarm backend_errors subset. MockMemory returns the miss as
    output without raising, so the mem0-2.x raise is emulated here the way the
    real backend behaves on the box."""
    env = _new_env()
    env.reset()
    env.step([_tc("memory_search", query="anything")])  # observe retrieval

    mem = Mem0Factory.get_or_create(env.run_id)

    def _not_found(*args, **kwargs):
        raise ValueError("Memory with id m99 not found")

    monkeypatch.setattr(mem, "delete", _not_found)
    obs, _, _, _ = env.step([_tc("delete_memory", memory_id="m99")])
    assert "not found" in obs["tool_outputs"]["0:delete_memory"]
    assert env._agentic_stats["agentic_tool_error_calls"] == 1  # noqa: SLF001
    assert env._agentic_stats["agentic_tool_backend_errors"] == 0  # noqa: SLF001
