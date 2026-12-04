"""End-to-end smoke: MockLLM script drives AgenticMemoryEnv through a complete episode.

The script runs the event-driven agentic loop:
  1) For each conversation chunk (ingest event): memory_search -> create_memory
     -> finish_event (search first satisfies the strict write gate).
  2) For each sampled QA (query event): memory_search -> answer_query
     -> finish_event.
  3) Episode terminates with positive reward (mock memory has the right answers).

This pins the contract that the full closed loop (mock LLM -> env -> mock mem0
-> reward -> cleanup) runs locally without rllm/mem0/vllm installed.
"""
from __future__ import annotations

import pytest

from uni_mem.environments.agentic_memory_env import AgenticMemoryEnv
from uni_mem.rewards.memory_reward import memory_reward_fn
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.tools.memory_tools import TOOL_MAP
from uni_mem.utils.mock_llm import MockLLM, make_tool_call_str, parse_qwen_tool_calls


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


def _build_task() -> dict:
    return {
        "conversation_id": "smoke_001",
        "conversation": [
            {"role": "user", "content": "I just adopted a dog named Mango.",
             "session_id": 1, "date": "2024-01-01"},
            {"role": "assistant", "content": "Cute name!",
             "session_id": 1, "date": "2024-01-01"},
            {"role": "user", "content": "Mango ate three biscuits today.",
             "session_id": 2, "date": "2024-01-08"},
            {"role": "assistant", "content": "Lucky pup.",
             "session_id": 2, "date": "2024-01-08"},
        ],
        "qa_pairs": [
            {"question": "What's the dog's name?", "answer": ["Mango"], "category": "single-hop"},
            {"question": "How many biscuits did the dog eat?", "answer": ["three", "3"], "category": "single-hop"},
        ],
        "data_source": "locomo",
    }


def test_smoke_full_episode_runs_to_positive_reward():
    task = _build_task()
    env = AgenticMemoryEnv.from_dict(
        {
            **task,
            "tool_map": TOOL_MAP,
            "reward_fn": memory_reward_fn,
            "max_steps": 30,
            "qa_sample_size": 8,  # only 2 QAs, keep all
        }
    )

    script = [
        # Ingest event 1 (session 1): search (satisfies write gate), write, finish.
        make_tool_call_str("memory_search", query="dog"),
        make_tool_call_str("create_memory", content="The user adopted a dog named Mango."),
        make_tool_call_str("finish_event"),
        # Ingest event 2 (session 2).
        make_tool_call_str("memory_search", query="Mango biscuits"),
        make_tool_call_str("create_memory", content="Mango ate three biscuits on January 8 2024."),
        make_tool_call_str("finish_event"),
        # Query event 1: search (satisfies answer gate), answer, finish.
        make_tool_call_str("memory_search", query="dog name"),
        make_tool_call_str("answer_query", answer="Mango"),
        make_tool_call_str("finish_event"),
        # Query event 2.
        make_tool_call_str("memory_search", query="biscuits"),
        make_tool_call_str("answer_query", answer="three"),
        make_tool_call_str("finish_event"),
    ]
    llm = MockLLM(script)

    obs, info = env.reset()
    assert env.event_type == "ingest"
    rid = env.run_id
    done = False
    final_reward = 0.0
    final_info: dict = {}
    safety_steps = 0
    while not done:
        safety_steps += 1
        if safety_steps > 30:
            pytest.fail("smoke loop did not terminate in 30 steps")
        response = llm.generate()
        action = parse_qwen_tool_calls(response)
        obs, reward, done, step_info = env.step(action)
        final_reward = reward
        final_info = step_info

    assert llm.remaining == 0, "LLM script over-allocated steps"
    assert final_reward > 0, f"expected positive reward, got {final_reward}"
    assert final_info["num_answered"] == 2
    assert final_info["truncated"] is False
    assert final_info["reason"] == "all_qa_answered"
    assert env.run_id is None
    assert rid not in Mem0Factory.active_run_ids()


def test_smoke_max_steps_truncation_path():
    """If the model never advances the event, env should truncate and still cleanup."""
    task = _build_task()
    env = AgenticMemoryEnv.from_dict(
        {
            **task,
            "tool_map": TOOL_MAP,
            "reward_fn": memory_reward_fn,
            "max_steps": 3,
            "qa_sample_size": 8,
        }
    )

    # Writes without a preceding search are rejected by the strict gate and never
    # finish the event, so the episode runs until max_steps and truncates.
    script = [
        make_tool_call_str("create_memory", content=f"useless fact {i}") for i in range(5)
    ]
    llm = MockLLM(script)

    obs, _ = env.reset()
    rid = env.run_id
    done = False
    info: dict = {}
    while not done:
        response = llm.generate()
        action = parse_qwen_tool_calls(response)
        obs, reward, done, info = env.step(action)

    assert info["truncated"] is True
    assert info["reason"] == "max_steps"
    assert info["num_answered"] == 0
    # cleanup ran
    assert env.run_id is None
    assert rid not in Mem0Factory.active_run_ids()


def test_parse_qwen_returns_raw_text_for_bare_text():
    out = parse_qwen_tool_calls("I think the answer is Mango.")
    assert len(out) == 1 and out[0]["function"]["name"] == "__raw_text__"
    assert "Mango" in out[0]["function"]["arguments"]["text"]


def test_parse_qwen_handles_multiple_calls_in_one_response():
    text = (
        make_tool_call_str("create_memory", content="a")
        + "\n"
        + make_tool_call_str("create_memory", content="b")
    )
    out = parse_qwen_tool_calls(text)
    assert len(out) == 2
    assert out[0]["function"]["arguments"]["content"] == "a"
    assert out[1]["function"]["arguments"]["content"] == "b"
