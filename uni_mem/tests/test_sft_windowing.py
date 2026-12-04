"""Tests for the per-event windowing that shapes SFT rows (generate_sft_data).

Why windowing (generate_sft_data.window_messages_by_event): the RL MemoryAgent
conditions each model call on ``system + current event`` (it trims to
_CURRENT_EVENT_ROUNDS=1). Storing the full episode as one SFT row would both
diverge from that windowing AND, at chunk<K, blow the SFT trainer's
max_length=16384 right-truncation (dropping all QA events). So each stored row is
one event window. Event boundaries are role=="user"; role:tool feedback stays
inside its event — the reason tool outputs must be role:tool, not user.
"""
from __future__ import annotations

import pytest

from uni_mem.sft.generate_sft_data import window_messages_by_event


def _roles(window):
    return [m["role"] for m in window]


# ---------------------------------------------------------- unit: windowing


def test_splits_on_user_boundaries_keeps_system_and_tool_in_event():
    msgs = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "event1 (ingest)"},
        {"role": "assistant", "content": "create_memory"},
        {"role": "tool", "content": "ok id=m1"},
        {"role": "assistant", "content": "finish_event"},
        {"role": "user", "content": "event2 (query)"},
        {"role": "assistant", "content": "memory_search"},
        {"role": "tool", "content": "m1 ..."},
        {"role": "assistant", "content": "finish_event"},
    ]
    windows = window_messages_by_event(msgs)
    assert len(windows) == 2
    # Each window is system + exactly one user event + that event's turns; the
    # role:tool feedback stays inside its event (never starts a new window).
    assert _roles(windows[0]) == ["system", "user", "assistant", "tool", "assistant"]
    assert _roles(windows[1]) == ["system", "user", "assistant", "tool", "assistant"]
    assert windows[0][1]["content"].startswith("event1")
    assert windows[1][1]["content"].startswith("event2")
    # exactly one user (event boundary) per window
    for w in windows:
        assert sum(1 for m in w if m["role"] == "user") == 1


def test_drops_window_whose_only_assistant_is_an_abort_marker():
    msgs = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "event1"},
        {"role": "assistant", "content": "create_memory"},
        {"role": "user", "content": "event2"},
        {"role": "assistant", "content": "(policy error: APIConnectionError: Connection error.)"},
    ]
    windows = window_messages_by_event(msgs)
    # The abort event is dropped; the real one survives.
    assert len(windows) == 1
    assert windows[0][1]["content"] == "event1"


def test_drops_window_with_no_assistant_target():
    msgs = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "event1"},
        {"role": "tool", "content": "some feedback"},  # no assistant → no target
        {"role": "user", "content": "event2"},
        {"role": "assistant", "content": "finish_event"},
    ]
    windows = window_messages_by_event(msgs)
    assert len(windows) == 1
    assert windows[0][1]["content"] == "event2"


def test_teacher_error_marker_also_dropped():
    msgs = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "e1"},
        {"role": "assistant", "content": "(teacher error: RuntimeError: boom)"},
    ]
    assert window_messages_by_event(msgs) == []


def test_no_system_prefix_is_tolerated():
    msgs = [
        {"role": "user", "content": "e1"},
        {"role": "assistant", "content": "finish_event"},
    ]
    windows = window_messages_by_event(msgs)
    assert len(windows) == 1
    assert _roles(windows[0]) == ["user", "assistant"]


def test_empty_input():
    assert window_messages_by_event([]) == []


# ---------------------------------------------------------- integration: windows
# come from a REAL external-answerer eval rollout (same code SFT generation uses).


def test_windows_from_real_eval_rollout_are_per_event_and_answerless():
    """Drive run_eval_episode (the exact rollout generate_sft_data now uses) with a
    mock teacher + stub answerer over MockMem0, then window the stored record
    history: one row per event, each starts system+user, none contains answer_query
    (external-answerer path), and every tool feedback is role:tool."""
    from uni_mem.sft.teacher_rollout import run_eval_episode
    from uni_mem.harness import build_harness
    from uni_mem.sft.format_convert import NormalizedToolCall
    from uni_mem.sft.teacher_client import MockTeacherClient, TeacherResponse
    from uni_mem.tools.mem0_factory import Mem0Factory

    class _StubAnswerer:
        def synthesize(self, question, memories, reference_date=""):
            return "coffee"

    Mem0Factory.use_mock(True)
    try:
        built = build_harness("v4_3", mode="eval", answerer=_StubAnswerer())
        env_args = dict(built.env_args)
        env_args["max_steps"] = 20
        env_args["qa_sample_size"] = 10**9
        env = built.env_class.from_dict(env_args)

        task = {
            "conversation_id": "sft_win_test",
            "conversation": [
                {"role": "system", "content": "[Session 1, 2024-01-01]"},
                {"role": "user", "content": "I love coffee in the morning."},
                {"role": "assistant", "content": "Noted!"},
            ],
            "qa_pairs": [{"question": "What does the user love?", "answer": ["coffee"], "category": "1"}],
            "data_source": "locomo",
            "ground_truth": ["coffee"],
        }
        # ingest: search -> create -> finish ; query: search -> finish (no answer_query)
        script = [
            TeacherResponse(content=None, tool_calls=[NormalizedToolCall(name="memory_search", arguments={"query": "coffee"}, id="a")]),
            TeacherResponse(content=None, tool_calls=[NormalizedToolCall(name="create_memory", arguments={"content": "user loves coffee"}, id="b")]),
            TeacherResponse(content=None, tool_calls=[NormalizedToolCall(name="finish_event", arguments={}, id="c")]),
            TeacherResponse(content=None, tool_calls=[NormalizedToolCall(name="memory_search", arguments={"query": "coffee"}, id="d")]),
            TeacherResponse(content=None, tool_calls=[NormalizedToolCall(name="finish_event", arguments={}, id="e")]),
        ]
        traj = run_eval_episode(
            task,
            MockTeacherClient(script=script),
            env,
            tools_schema=built.tools_schema,
            system_prompt=built.agent_args["system_prompt"],
            max_assistant_turns=50,
        )
    finally:
        Mem0Factory.reset_all()

    windows = window_messages_by_event(traj.steps[-1].chat_completions)
    assert len(windows) == 2  # one ingest event + one query event
    for w in windows:
        assert w[0]["role"] == "system"
        assert w[1]["role"] == "user"
        assert sum(1 for m in w if m["role"] == "user") == 1  # single event per row
        # external-answerer: the teacher never CALLS answer_query (the system prompt
        # may still mention it to say it's unavailable — so check assistant turns only)
        for a in (m for m in w if m["role"] == "assistant"):
            assert "answer_query" not in str(a.get("content", ""))
            assert "tool_call_id" not in str(a.get("content", ""))  # clean Qwen record
    # tool feedback is role:tool (so it never mis-splits a window)
    all_roles = [m["role"] for w in windows for m in w]
    assert "tool" in all_roles
