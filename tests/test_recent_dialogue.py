"""Tests for the recent-dialogue feature (window / tool modes).

When ingestion is chunked (e.g. chunk_size=1) each ingest event is otherwise
isolated, so a chunk that uses a pronoun or back-reference cannot be understood
on its own. Two opt-in modes restore the needed context:

- "window": pre-inject the last k preceding same-session turns (read-only).
- "tool":  expose read_recent_dialogue so the agent pulls them on demand.

Both must never cross a session boundary and must leave the default "off"
behavior byte-identical.
"""
from __future__ import annotations


import pytest

from uni_mem._rllm_shim import RewardOutput
from uni_mem.data.conversation_utils import format_recent_dialogue
from uni_mem.environments.agentic_memory_env import AgenticMemoryEnv
from uni_mem.prompts.agentic_memory_agent import AGENTIC_INGEST_EVENT_PROMPT
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.tools.memory_tools import (
    ReadRecentDialogueTool,
    TOOL_MAP,
    make_agentic_policy_tool_map,
)


def _stub_reward(task_info, action):
    answered = [a for a in action if a]
    score = 1.0 if answered else 0.0
    return RewardOutput(reward=score, metadata={}, is_correct=score > 0.5)


def _turn(role, content, sid, date, speaker=None):
    t = {"role": role, "content": content, "session_id": sid, "date": date}
    if speaker:
        t["speaker"] = speaker
    return t


def _two_session_task() -> dict:
    """Session 1: 4 turns; Session 2: 2 turns. chunk_size=1 -> 6 chunks."""
    return {
        "conversation_id": "recent_test",
        "conversation": [
            {"role": "system", "content": "[Session 1 date: 2024-01-01]"},
            _turn("user", "I adopted a dog yesterday.", 1, "2024-01-01", "Alice"),
            _turn("assistant", "Congrats! What's the breed?", 1, "2024-01-01", "Bot"),
            _turn("user", "She is a corgi named Maya.", 1, "2024-01-01", "Alice"),
            _turn("assistant", "Lovely name.", 1, "2024-01-01", "Bot"),
            {"role": "system", "content": "[Session 2 date: 2024-02-01]"},
            _turn("user", "We went to the vet today.", 2, "2024-02-01", "Alice"),
            _turn("assistant", "Hope it went well.", 2, "2024-02-01", "Bot"),
        ],
        "qa_pairs": [{"question": "What is Alice's dog?", "answer": ["Maya"], "category": "1"}],
        "data_source": "locomo",
    }


def _new_env(mode: str = "off", k: int = 8, **kwargs) -> AgenticMemoryEnv:
    return AgenticMemoryEnv.from_dict(
        {
            **_two_session_task(),
            "tool_map": TOOL_MAP,
            "reward_fn": _stub_reward,
            "ingestion_chunk_size": 1,
            "recent_dialogue_mode": mode,
            "recent_dialogue_k": k,
            **kwargs,
        }
    )


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


def _advance_to_chunk(env: AgenticMemoryEnv, target_idx: int) -> dict:
    """finish_event repeatedly until _chunk_idx reaches target_idx; return its obs."""
    obs, _info = env.reset()
    while env._chunk_idx < target_idx:
        obs, _, done, _ = env.step([{"function": {"name": "finish_event", "arguments": {}}}])
        assert not done
    return obs


# ---------------------------------------------------------------- helper unit

def test_format_recent_dialogue_uses_speaker_and_omits_date_markers():
    turns = [
        _turn("user", "I adopted a dog.", 1, "2024-01-01", "Alice"),
        _turn("assistant", "Nice!", 1, "2024-01-01", "Bot"),
        {"role": "system", "content": "[Session 1 date: 2024-01-01]"},
    ]
    out = format_recent_dialogue(turns)
    assert out == "Alice: I adopted a dog.\nBot: Nice!"
    assert "Observation Date" not in out


# ---------------------------------------------------------------- off (default)

def test_off_mode_is_byte_identical_to_plain_template():
    env = _new_env(mode="off")
    obs = _advance_to_chunk(env, 2)  # 3rd turn of session 1: "She is a corgi..."
    expected = AGENTIC_INGEST_EVENT_PROMPT.format(
        convo="Observation Date: 2024-01-01\nAlice: She is a corgi named Maya.",
        search_limit=env.agentic_search_limit,
    )
    assert obs["question"] == expected
    assert "RECENT DIALOGUE" not in obs["question"]


# ---------------------------------------------------------------- window mode

def test_window_injects_preceding_same_session_turns():
    env = _new_env(mode="window", k=8)
    obs = _advance_to_chunk(env, 2)  # chunk 2 = 3rd turn of session 1
    q = obs["question"]
    assert "RECENT DIALOGUE" in q
    # The two preceding session-1 turns appear as read-only context...
    assert "Alice: I adopted a dog yesterday." in q
    assert "Bot: Congrats! What's the breed?" in q
    # ...and the current chunk is still the NEW MESSAGES target.
    assert "NEW MESSAGES:" in q
    assert "Alice: She is a corgi named Maya." in q.split("NEW MESSAGES:")[1]


def test_window_empty_at_session_start_falls_back_to_plain():
    env = _new_env(mode="window", k=8)
    obs, _ = env.reset()  # chunk 0 = first turn of session 1
    assert "RECENT DIALOGUE" not in obs["question"]
    assert obs["question"] == AGENTIC_INGEST_EVENT_PROMPT.format(
        convo="Observation Date: 2024-01-01\nAlice: I adopted a dog yesterday.",
        search_limit=env.agentic_search_limit,
    )


def test_window_never_crosses_session_boundary():
    env = _new_env(mode="window", k=8)
    obs = _advance_to_chunk(env, 4)  # chunk 4 = first turn of SESSION 2
    q = obs["question"]
    # Session 2's first chunk has no preceding turns *in session 2*; session 1
    # turns must NOT leak in.
    assert "RECENT DIALOGUE" not in q
    assert "I adopted a dog" not in q
    assert "We went to the vet today." in q


def test_window_respects_k_limit():
    env = _new_env(mode="window", k=1)
    obs = _advance_to_chunk(env, 3)  # 4th turn of session 1; 3 precede it
    q = obs["question"]
    recent_block = q.split("NEW MESSAGES:")[0]
    # Only the single most recent preceding turn is shown.
    assert "Alice: She is a corgi named Maya." in recent_block
    assert "I adopted a dog yesterday." not in recent_block


# ---------------------------------------------------------------- tool mode

def test_tool_mode_advertises_tool_not_window():
    env = _new_env(mode="tool")
    obs = _advance_to_chunk(env, 2)
    q = obs["question"]
    assert "RECENT DIALOGUE" not in q
    assert "read_recent_dialogue" in q


def test_tool_serves_preceding_turns_and_counts_stat():
    env = _new_env(mode="tool", k=8)
    _advance_to_chunk(env, 2)  # 3rd turn of session 1
    obs, _, done, info = env.step(
        [{"function": {"name": "read_recent_dialogue", "arguments": {"num_turns": 8}}}]
    )
    out = obs["tool_outputs"]["0:read_recent_dialogue"]
    assert "Alice: I adopted a dog yesterday." in out
    assert "Bot: Congrats! What's the breed?" in out
    assert env._agentic_stats["agentic_read_recent_dialogue_calls"] == 1
    assert not done


def test_tool_does_not_satisfy_write_gate():
    """Reading dialogue is not memory evidence; a write right after must still fail."""
    env = _new_env(mode="tool")
    _advance_to_chunk(env, 2)
    env.step([{"function": {"name": "read_recent_dialogue", "arguments": {}}}])
    obs, _, _, _ = env.step(
        [{"function": {"name": "create_memory", "arguments": {"content": "Alice owns a corgi named Maya."}}}]
    )
    assert "before writing memory" in obs["tool_outputs"]["0:create_memory"]


def test_tool_message_at_session_start_is_informative():
    env = _new_env(mode="tool")
    env.reset()  # chunk 0, session start
    obs, _, _, _ = env.step(
        [{"function": {"name": "read_recent_dialogue", "arguments": {}}}]
    )
    assert "start the session" in obs["tool_outputs"]["0:read_recent_dialogue"]


def test_read_recent_dialogue_rejected_in_query_event():
    env = _new_env(mode="tool")
    obs, _ = env.reset()
    # Drain all 6 ingest chunks to reach the query event.
    done = False
    for _ in range(6):
        obs, _, done, _ = env.step([{"function": {"name": "finish_event", "arguments": {}}}])
    assert env.event_type == "query"
    obs, _, _, _ = env.step(
        [{"function": {"name": "read_recent_dialogue", "arguments": {}}}]
    )
    assert "only available during ingest" in obs["tool_outputs"]["0:read_recent_dialogue"]


def test_tool_disabled_when_mode_is_window():
    """The tool must be inert if a run is in window (or off) mode."""
    env = _new_env(mode="window")
    _advance_to_chunk(env, 2)
    obs, _, _, _ = env.step(
        [{"function": {"name": "read_recent_dialogue", "arguments": {}}}]
    )
    assert "not enabled" in obs["tool_outputs"]["0:read_recent_dialogue"]


# ---------------------------------------------------------------- config wiring

def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        _new_env(mode="bogus")


def test_tool_map_flag_includes_read_recent_dialogue():
    with_tool = make_agentic_policy_tool_map(include_read_recent_dialogue=True)
    without = make_agentic_policy_tool_map(include_read_recent_dialogue=False)
    assert ReadRecentDialogueTool.NAME in with_tool
    assert ReadRecentDialogueTool.NAME not in without
