"""End-to-end SFT rollout tests with MockTeacherClient + MockMem0 (agentic path).

Drives ``run_teacher_episode`` over ``AgenticMemoryEnv`` wired exactly like the
SFT mainline (``build_harness(mode="sft")``: teacher self-answers, bare
``memory_reward_fn``, no external answerer). The teacher script follows the
agentic event protocol — per ingest event: memory_search -> create_memory ->
finish_event (search first satisfies the strict write gate); per query event:
memory_search -> answer_query -> finish_event.
"""
from __future__ import annotations

import pytest

from uni_mem.harness import build_harness
from uni_mem.rewards.memory_reward import memory_reward_fn
from uni_mem.sft.format_convert import NormalizedToolCall
from uni_mem.sft.rollout import render_obs_for_teacher, run_teacher_episode
from uni_mem.sft.teacher_client import MockTeacherClient, TeacherResponse
from uni_mem.tools.mem0_factory import Mem0Factory


# Build the SFT harness once (pure); reused for the system prompt, teacher tool
# schema, and env wiring so the rollout mirrors generate_sft_data's mainline.
_BUILT = build_harness("v4_3", mode="sft")
_AGENTIC_SYS = _BUILT.agent_args["system_prompt"]
_AGENTIC_SCHEMA = _BUILT.tools_schema


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


def _task(num_qa: int = 1) -> dict:
    return {
        "conversation_id": "rollout_test",
        "conversation": [
            {"role": "system", "content": "[Session 1, 2024-01-01]"},
            {"role": "user", "content": "I love coffee in the morning."},
            {"role": "assistant", "content": "Noted!"},
        ],
        "qa_pairs": [
            {"question": "What does the user love?", "answer": ["coffee"], "category": "pref"}
            for _ in range(num_qa)
        ],
        "data_source": "locomo",
        "ground_truth": ["coffee"] * num_qa,
    }


def _make_env(reward_fn=memory_reward_fn, qa_sample_size: int = 1):
    """A fresh agentic env wired like the SFT mainline (build_harness env_args)."""
    env_args = dict(_BUILT.env_args)
    env_args["reward_fn"] = reward_fn
    env_args["max_steps"] = 20
    env_args["qa_sample_size"] = qa_sample_size
    return _BUILT.env_class.from_dict(env_args)


def _ingest_then_qa_script() -> list[TeacherResponse]:
    """Happy-path agentic script: search->write->finish, then search->answer->finish."""
    return [
        TeacherResponse(
            content=None,
            tool_calls=[NormalizedToolCall(name="memory_search", arguments={"query": "coffee"})],
        ),
        TeacherResponse(
            content=None,
            tool_calls=[NormalizedToolCall(name="create_memory", arguments={"content": "user loves coffee"})],
        ),
        TeacherResponse(
            content=None,
            tool_calls=[NormalizedToolCall(name="finish_event", arguments={})],
        ),
        TeacherResponse(
            content=None,
            tool_calls=[NormalizedToolCall(name="memory_search", arguments={"query": "coffee"})],
        ),
        TeacherResponse(
            content="The user loves coffee.",
            tool_calls=[NormalizedToolCall(name="answer_query", arguments={"answer": "coffee"})],
        ),
        TeacherResponse(
            content=None,
            tool_calls=[NormalizedToolCall(name="finish_event", arguments={})],
        ),
    ]


# ---------------------------------------------------------- happy path


def test_full_episode_writes_qwen_format_into_messages():
    """Ingest (search -> create -> finish) -> query (search -> answer -> finish).
    Final message history must contain Qwen-format <tool_call> text inside content.
    """
    teacher = MockTeacherClient(script=_ingest_then_qa_script())

    traj = run_teacher_episode(
        task=_task(num_qa=1),
        teacher=teacher,
        env=_make_env(),
        tools_schema=_AGENTIC_SCHEMA,
        system_prompt=_AGENTIC_SYS,
    )

    # Trajectory shape that AgentSFTTrainer.process_trajectories will read.
    assert len(traj.steps) == 1
    step = traj.steps[0]
    assert step.done is True
    msgs = step.chat_completions
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"  # ingest event prompt
    # All six teacher turns landed as assistant messages with Qwen text in content.
    assistants = [m for m in msgs if m["role"] == "assistant"]
    assert len(assistants) == 6
    assert '"name":"memory_search"' in assistants[0]["content"].replace(" ", "")
    assert '"name":"create_memory"' in assistants[1]["content"].replace(" ", "")
    assert "finish_event" in assistants[2]["content"]
    # Reasoning text + tool call get joined on the answer turn.
    assert "The user loves coffee." in assistants[4]["content"]
    assert "answer_query" in assistants[4]["content"]


def test_episode_reward_matches_memory_reward_fn():
    """When the answer is correct the reward should be ~1.0 + format_bonus."""
    teacher = MockTeacherClient(script=_ingest_then_qa_script())

    traj = run_teacher_episode(
        task=_task(num_qa=1),
        teacher=teacher,
        env=_make_env(),
        tools_schema=_AGENTIC_SCHEMA,
        system_prompt=_AGENTIC_SYS,
    )
    # Exact-match -> F1 = 1.0 -> reward = 1.0 + 0.05 bonus (write/skip weights 0).
    assert traj.reward == pytest.approx(1.05)
    # Surfaced metadata reaches trajectory info.
    assert traj.info.get("avg_f1") == pytest.approx(1.0)
    assert traj.info["data_source"] == "locomo"


def test_intermediate_tool_outputs_returned_to_teacher():
    """After a memory tool runs, its output is fed back as a role:tool message.

    Tool feedback is now a role:tool turn (Qwen <tool_response> at template time),
    matching the eval teacher rollout and Qwen wire format; only event prompts are
    user turns. (Previously tool feedback was a 'Tool results:' user turn.)
    """
    teacher = MockTeacherClient(script=_ingest_then_qa_script())

    traj = run_teacher_episode(
        task=_task(num_qa=1),
        teacher=teacher,
        env=_make_env(),
        tools_schema=_AGENTIC_SCHEMA,
        system_prompt=_AGENTIC_SYS,
    )
    msgs = traj.steps[0].chat_completions
    tool_turns = [m for m in msgs if m["role"] == "tool"]
    # memory_search feedback landed as a role:tool "Tool results" block.
    assert any("Tool results" in m["content"] for m in tool_turns)
    # User turns are ONLY event prompts now (ingest chunk / query question).
    user_turns = [m for m in msgs if m["role"] == "user"]
    assert all("Tool results" not in m["content"] for m in user_turns)



# ---------------------------------------------------------- failure handling


def test_malformed_tool_call_uses_event_local_fallback():
    """Plain text without tool calls should not terminate the whole episode."""
    teacher = MockTeacherClient(
        script=[
            # Malformed (no tool call): event-local fallback hint, episode continues.
            TeacherResponse(content="I have no idea.", tool_calls=[]),
            TeacherResponse(
                content="",
                tool_calls=[NormalizedToolCall(name="memory_search", arguments={"query": "coffee"})],
            ),
            TeacherResponse(
                content="",
                tool_calls=[NormalizedToolCall(name="create_memory", arguments={"content": "user loves coffee"})],
            ),
            TeacherResponse(
                content="",
                tool_calls=[NormalizedToolCall(name="finish_event", arguments={})],
            ),
            TeacherResponse(
                content="",
                tool_calls=[NormalizedToolCall(name="memory_search", arguments={"query": "coffee"})],
            ),
            TeacherResponse(
                content="",
                tool_calls=[NormalizedToolCall(name="answer_query", arguments={"answer": "coffee"})],
            ),
            TeacherResponse(
                content="",
                tool_calls=[NormalizedToolCall(name="finish_event", arguments={})],
            ),
        ]
    )

    traj = run_teacher_episode(
        task=_task(num_qa=1),
        teacher=teacher,
        env=_make_env(),
        tools_schema=_AGENTIC_SCHEMA,
        system_prompt=_AGENTIC_SYS,
    )
    assert traj.steps[0].done is True
    assert traj.reward > 0.0
    assert traj.steps[0].info.get("reason") == "all_qa_answered"


def test_teacher_exception_caught_and_episode_terminates():
    """If the teacher client raises, rollout records the error and runs cleanup."""

    class _BoomClient:
        def chat(self, messages, tools):
            raise RuntimeError("simulated API failure")

    traj = run_teacher_episode(
        task=_task(num_qa=1),
        teacher=_BoomClient(),
        env=_make_env(),
        tools_schema=_AGENTIC_SCHEMA,
        system_prompt=_AGENTIC_SYS,
    )
    assert traj.steps[0].done is True
    msgs = traj.steps[0].chat_completions
    last_assistant = [m for m in msgs if m["role"] == "assistant"][-1]
    assert "teacher error" in last_assistant["content"].lower()


class _TransientError(Exception):
    pass


_TransientError.__name__ = "APIConnectionError"  # classified transient by name


class _FlakyTeacher:
    """Raise a transient error for the first ``n_fail`` calls, then play ``script``."""

    def __init__(self, script, n_fail):
        self._script = list(script)
        self._idx = 0
        self._fails_left = n_fail
        self.n_raised = 0

    def chat(self, messages, tools):
        if self._fails_left > 0:
            self._fails_left -= 1
            self.n_raised += 1
            raise _TransientError("Connection error.")
        out = self._script[self._idx]
        self._idx += 1
        return out


def test_transient_teacher_error_is_retried_and_episode_recovers():
    """A transient drop is retried at the turn level; the SFT rollout completes
    normally (reaches all_qa_answered) instead of aborting on teacher_error."""
    teacher = _FlakyTeacher(_ingest_then_qa_script(), n_fail=2)
    traj = run_teacher_episode(
        task=_task(num_qa=1),
        teacher=teacher,
        env=_make_env(),
        tools_schema=_AGENTIC_SCHEMA,
        system_prompt=_AGENTIC_SYS,
        teacher_turn_retries=5,
        teacher_turn_backoff_base=0.0,  # no real sleeping
    )
    assert teacher.n_raised == 2
    assert traj.steps[0].done is True
    assert traj.steps[0].info.get("reason") == "all_qa_answered"
    joined = " ".join(m.get("content", "") for m in traj.steps[0].chat_completions)
    assert "teacher error" not in joined.lower()


def test_env_run_id_released_after_episode():
    """After rollout completes, the per-episode Mem0 instance must be cleaned up."""
    teacher = MockTeacherClient(script=_ingest_then_qa_script())
    env = _make_env()
    run_teacher_episode(
        task=_task(num_qa=1),
        teacher=teacher,
        env=env,
        tools_schema=_AGENTIC_SCHEMA,
        system_prompt=_AGENTIC_SYS,
    )
    assert env.run_id is None
    # No live Mem0 instances remain.
    assert Mem0Factory.active_run_ids() == set() or Mem0Factory.active_run_ids() == []


# ---------------------------------------------------------- helpers


def test_render_obs_for_teacher_handles_tool_outputs():
    obs = {"tool_outputs": {"0:create_memory": {"id": "abc123", "memory": "fact"}}}
    rendered = render_obs_for_teacher(obs)
    assert "Tool results:" in rendered
    assert "abc123" in rendered


def test_render_obs_for_teacher_handles_question():
    obs = {"question": "What is 2+2?"}
    assert render_obs_for_teacher(obs) == "What is 2+2?"


def test_render_obs_for_teacher_empty_obs():
    assert render_obs_for_teacher({}) == ""
    assert render_obs_for_teacher(None) == ""


def test_get_tools_schema_returns_model_facing_entries():
    from uni_mem.tools.memory_tools import AGENTIC_POLICY_TOOL_MAP, get_tools_schema

    schema = get_tools_schema()
    names = [t["function"]["name"] for t in schema]
    assert "memory_search" in names
    assert set(names) == set(AGENTIC_POLICY_TOOL_MAP)
    assert len(schema) == 6
