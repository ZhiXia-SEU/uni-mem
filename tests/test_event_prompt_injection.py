"""A1 — event_prompts injection seam.

AgenticMemoryEnv accepts an injected event-prompt bundle (build_harness threads
a spec's EventPromptBundle through env_args); when none is given it falls back to
the module constants byte-for-byte. These tests pin both: a custom bundle's
literals reach the obs, and the default path still equals the constant template.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from uni_mem._rllm_shim import RewardOutput
from uni_mem.environments.agentic_memory_env import AgenticMemoryEnv
from uni_mem.prompts.agentic_memory_agent import (
    AGENTIC_INGEST_EVENT_PROMPT,
    AGENTIC_QUERY_EVENT_PROMPT,
)
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.tools.memory_tools import TOOL_MAP


def _stub_reward(task_info, action):
    answered = [a for a in action if a]
    score = 1.0 if answered else 0.0
    return RewardOutput(reward=score, metadata={}, is_correct=score > 0.5)


def _turn(role, content, sid, date, speaker=None):
    t = {"role": role, "content": content, "session_id": sid, "date": date}
    if speaker:
        t["speaker"] = speaker
    return t


def _task() -> dict:
    return {
        "conversation_id": "evt_prompt_test",
        "conversation": [
            {"role": "system", "content": "[Session 1 date: 2024-01-01]"},
            _turn("user", "I adopted a dog yesterday.", 1, "2024-01-01", "Alice"),
            _turn("assistant", "Congrats!", 1, "2024-01-01", "Bot"),
        ],
        "qa_pairs": [
            {"question": "What is Alice's dog?", "answer": ["a dog"], "category": "1",
             "reference_date": "2024-03-01"},
        ],
        "data_source": "locomo",
    }


# Sentinel templates: unique literals so we can prove the injected bundle is the
# one rendered. Keep every required {placeholder} the env formats with.
_CUSTOM_BUNDLE = SimpleNamespace(
    ingest_off="OFF_SENTINEL search={search_limit}\n{convo}",
    ingest_window="WINDOW_SENTINEL search={search_limit}\n{recent}\nNEW: {convo}",
    ingest_tool="TOOL_SENTINEL search={search_limit}\n{convo}",
    query="QUERY_SENTINEL date={reference_date} search={search_limit}\nQ: {question}",
)


def _new_env(event_prompts=None, mode="off", **kwargs) -> AgenticMemoryEnv:
    return AgenticMemoryEnv.from_dict({
        **_task(),
        "tool_map": TOOL_MAP,
        "reward_fn": _stub_reward,
        "ingestion_chunk_size": 1,
        "recent_dialogue_mode": mode,
        "event_prompts": event_prompts,
        **kwargs,
    })


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


# ---------------------------------------------------------------- injection

def test_injected_bundle_drives_ingest_obs():
    env = _new_env(event_prompts=_CUSTOM_BUNDLE)
    obs, _ = env.reset()  # first chunk -> ingest event
    assert "OFF_SENTINEL" in obs["question"]
    # ...and the convo still formats into it.
    assert "Alice: I adopted a dog yesterday." in obs["question"]


def test_injected_bundle_drives_query_obs():
    env = _new_env(event_prompts=_CUSTOM_BUNDLE)
    env.reset()
    # finish_event through both ingest chunks (2 user/assistant turns) into query.
    for _ in range(5):
        if env.event_type == "query":
            break
        env.step([{"function": {"name": "finish_event", "arguments": {}}}])
    assert env.event_type == "query"
    q = env._event_obs()["question"]
    assert "QUERY_SENTINEL" in q
    assert "What is Alice's dog?" in q
    assert "2024-03-01" in q  # reference_date threaded through


# ---------------------------------------------------------------- default fallback

def test_no_bundle_falls_back_to_module_constants_byte_for_byte():
    env = _new_env(event_prompts=None)  # explicit None -> fallback
    obs, _ = env.reset()
    expected = AGENTIC_INGEST_EVENT_PROMPT.format(
        convo="Observation Date: 2024-01-01\nAlice: I adopted a dog yesterday.",
        search_limit=env.agentic_search_limit,
    )
    assert obs["question"] == expected
    assert "SENTINEL" not in obs["question"]


def test_default_query_obs_matches_constant():
    env = _new_env(event_prompts=None)
    env.reset()
    for _ in range(5):
        if env.event_type == "query":
            break
        env.step([{"function": {"name": "finish_event", "arguments": {}}}])
    assert env.event_type == "query"
    q = env._event_obs()["question"]
    assert q == AGENTIC_QUERY_EVENT_PROMPT.format(
        question="What is Alice's dog?",
        reference_date="2024-03-01",
        search_limit=env.agentic_query_search_limit,
    )
