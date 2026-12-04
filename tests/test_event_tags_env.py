"""Event-tag plumbing for credit assignment: every step's info carries
``event_type`` / ``event_index`` snapshotted at step() ENTRY.

The load-bearing regression: a ``finish_event`` step must be tagged with the
event it acted in, NOT the one it advanced into (the off-by-one the credit seam
would otherwise mis-group on).
"""
from __future__ import annotations

import pytest

from uni_mem._rllm_shim import RewardOutput
from uni_mem.environments.agentic_memory_env import AgenticMemoryEnv
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.tools.memory_tools import TOOL_MAP


def _stub_reward(task_info, action):
    answered = [a for a in action if a]
    return RewardOutput(reward=1.0 if answered else 0.0, metadata={}, is_correct=bool(answered))


def _make_task(num_qa: int = 1) -> dict:
    return {
        "conversation_id": "event_tag_test",
        "conversation": [
            {"role": "system", "content": "[Session 1 date: 2024-01-01]"},
            {"role": "user", "content": "Alice prefers jasmine tea.", "session_id": 1, "date": "2024-01-01"},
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
        {**_make_task(num_qa=num_qa), "tool_map": TOOL_MAP, "reward_fn": _stub_reward, **kwargs}
    )


def test_ingest_step_carries_ingest_event_tag():
    env = _new_env()
    env.reset()
    _, _, _, info = env.step([_tc("memory_search", query="Alice", limit=5)])
    assert info["event_type"] == "ingest"
    assert info["event_index"] == 0


def test_ingest_finish_step_tagged_ingest_not_query():
    """The finish_event that moves ingest→query belongs to the INGEST event."""
    env = _new_env()
    env.reset()
    _, _, done, info = env.step([_tc("finish_event")])
    assert not done
    assert env.event_type == "query"          # env advanced...
    assert info["event_type"] == "ingest"     # ...but the step is credited to ingest
    assert info["event_index"] == 0


def test_query_step_carries_query_event_tag():
    env = _new_env()
    env.reset()
    env.step([_tc("finish_event")])  # skip ingest -> query
    _, _, _, info = env.step([_tc("memory_search", query="Alice", limit=5)])
    assert info["event_type"] == "query"
    assert info["event_index"] == 0


def test_terminal_finish_step_tagged_query0_not_1():
    """Terminal finish_event (ends QA0) is tagged q0, not the advanced-to q1."""
    env = _new_env(num_qa=1)
    env.reset()
    env.step([_tc("finish_event")])                       # ingest -> query0
    env.step([_tc("memory_search", query="Alice", limit=5)])
    env.step([_tc("answer_query", answer="jasmine tea")])
    _, _, done, info = env.step([_tc("finish_event")])    # ends QA0 -> done
    assert done
    assert info["event_type"] == "query"
    assert info["event_index"] == 0                       # NOT 1


def test_query_event_index_advances_across_qas():
    env = _new_env(num_qa=2)
    env.reset()
    env.step([_tc("finish_event")])  # ingest -> query0

    # QA0
    _, _, _, info0 = env.step([_tc("memory_search", query="Alice", limit=5)])
    assert (info0["event_type"], info0["event_index"]) == ("query", 0)
    env.step([_tc("answer_query", answer="jasmine tea")])
    _, _, done, fin0 = env.step([_tc("finish_event")])    # advances QA0 -> QA1
    assert not done
    assert (fin0["event_type"], fin0["event_index"]) == ("query", 0)  # the finishing step is q0

    # QA1
    _, _, _, info1 = env.step([_tc("memory_search", query="Alice", limit=5)])
    assert (info1["event_type"], info1["event_index"]) == ("query", 1)


def test_empty_action_step_is_also_tagged():
    env = _new_env()
    env.reset()
    _, _, _, info = env.step([])  # empty action
    assert info["event"] == "empty_action"
    assert info["event_type"] == "ingest"
    assert info["event_index"] == 0


# --------------------------------------------------------------------------- #
# step_format: per-step tool-call format signal (+1 legal / -1 malformed),
# stamped by _tag_step_info on every step() return path. Consumed by the
# event-credit seam's _apply_step_format increment (rllm.credit.format_step_coeff).
# --------------------------------------------------------------------------- #
def test_step_format_legal_tool_call_is_plus_one():
    env = _new_env()
    env.reset()
    _, _, _, info = env.step([_tc("memory_search", query="Alice", limit=5)])
    assert info["step_format"] == 1


def test_step_format_finish_event_is_plus_one():
    """finish_event is a legal executable tool — counts as +1."""
    env = _new_env()
    env.reset()
    _, _, _, info = env.step([_tc("finish_event")])
    assert info["step_format"] == 1


def test_step_format_empty_action_is_minus_one():
    env = _new_env()
    env.reset()
    _, _, _, info = env.step([])  # no tool call → malformed
    assert info["step_format"] == -1


def test_step_format_unknown_tool_name_is_minus_one():
    """A non-executable tool name (parse-failure shape) is malformed."""
    env = _new_env()
    env.reset()
    _, _, _, info = env.step([_tc("not_a_real_tool", foo="bar")])
    assert info["step_format"] == -1


def test_step_format_stamped_on_every_path_incl_query():
    """The signal rides every return path, including query-event steps."""
    env = _new_env()
    env.reset()
    env.step([_tc("finish_event")])  # ingest -> query0
    _, _, _, info = env.step([_tc("answer_query", answer="jasmine tea")])
    assert info["step_format"] == 1


# --- Diagnostic fields consumed by the truncation probe (phase / global_step /
# event_step_count). Stamped on reset info + every step() return path; never enter
# credit assignment or spec_hash. -------------------------------------------


def test_reset_info_carries_diagnostic_fields():
    env = _new_env()
    _obs, info = env.reset()
    # No RL seam fields on the task → default train / -1 (eval / non-RL bucket).
    assert info["phase"] == "train"
    assert info["global_step"] == -1
    assert info["event_step_count"] == 0


def test_train_row_reports_global_step_from_resample_key():
    env = _new_env(num_qa=1)
    env.task["_rl_resample_key"] = 7
    env.reset()
    _, _, _, info = env.step([_tc("memory_search", query="Alice", limit=5)])
    assert info["phase"] == "train"
    assert info["global_step"] == 7


def test_val_row_reports_val_phase_and_stamped_step():
    env = _new_env(num_qa=1)
    env.task["_rl_validate"] = True
    env.task["_rl_validate_step"] = 6
    env.reset()
    _, _, _, info = env.step([_tc("memory_search", query="Alice", limit=5)])
    assert info["phase"] == "val"
    assert info["global_step"] == 6


def test_val_row_without_stamped_step_falls_back_to_minus_one():
    # A val row is valid without the diagnostic step (older seam / non-RL): phase
    # is still val, step degrades to -1 rather than crashing.
    env = _new_env(num_qa=1)
    env.task["_rl_validate"] = True
    env.reset()
    _, _, _, info = env.step([_tc("memory_search", query="Alice", limit=5)])
    assert info["phase"] == "val"
    assert info["global_step"] == -1


def test_event_step_count_advances_within_event():
    env = _new_env(num_qa=1)
    env.reset()
    _, _, _, i1 = env.step([_tc("memory_search", query="Alice", limit=5)])
    _, _, _, i2 = env.step([_tc("memory_search", query="tea", limit=5)])
    # Two steps in the same ingest event → event_step_count climbs.
    assert i2["event_step_count"] > i1["event_step_count"]

