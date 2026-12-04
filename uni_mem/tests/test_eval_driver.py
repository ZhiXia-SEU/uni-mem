"""Local tests for the new-stack eval driver (``uni_mem.eval.run_eval``).

No rllm/torch/vllm: the driver's rollout glue (``_episodes_to_trajectories``) is
pure, and the workflow→env→mock-mem0→reward→postprocess loop runs under ``_shim`` +
``MockRolloutEngine`` + ``Mem0Factory.use_mock(True)`` — exactly the harness
``test_memory_workflow.py`` uses. These pin the two things the migration adds:

1. episode → trajectory flatten + ``traj.task`` attach, so the reused
   ``report.build_eval_records`` produces per-QA records from the workflow's
   terminal-step metadata (the same duck-typed contract the old rllm trajectories
   satisfied);
2. the eval-only truncation probe is invoked by the workflow when wired, and is a
   no-op when absent (training).

The rllm-touching parts of the driver (``_build_workflow_engine`` /
``_run_rollout``'s ``UnifiedWorkflowEngine.execute_tasks``) are box-only and covered
by the A800 smoke, not here.
"""
from __future__ import annotations

import asyncio
import itertools
import re

import pytest

from uni_mem.eval.report import build_eval_records
from uni_mem.harness.builder import build_harness
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.utils.mock_llm import make_tool_call_str
from uni_mem._shim import Episode, ModelOutput, RolloutEngine, Step, Trajectory
from uni_mem.eval.run_eval import _aligned_run_ids, _episodes_to_trajectories
from uni_mem.workflow.memory_workflow import MemoryAgentWorkflow

_TOK = itertools.count(1)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


def _mo(text: str, *, finish_reason: str = "stop") -> ModelOutput:
    """ModelOutput with synthetic ids; content has <tool_call> stripped (real-engine
    shape) so any code wrongly parsing content fails here too."""
    return ModelOutput(
        text=text,
        content=_TOOL_CALL_BLOCK_RE.sub("", text).strip(),
        reasoning="",
        prompt_ids=[next(_TOK) for _ in range(4)],
        completion_ids=[next(_TOK) for _ in range(3)],
        logprobs=[-0.1, -0.2, -0.3],
        finish_reason=finish_reason,
    )


class MockRolloutEngine(RolloutEngine):
    def __init__(self, script, is_validation=False):
        super().__init__()
        self._script = list(script)
        self._idx = 0
        self.is_validation = is_validation

    async def get_model_response(self, messages, **kwargs):
        if self._idx >= len(self._script):
            return _mo(make_tool_call_str("finish_event"))
        out = self._script[self._idx]
        self._idx += 1
        return out


class SpyProbe:
    """Stand-in for TruncationProbe that records every check_and_dump call (so the
    test needs no real tokenizer/chat parser)."""

    def __init__(self):
        self.calls: list[dict] = []

    def check_and_dump(self, messages, **kwargs):
        self.calls.append({"num_messages": len(messages), **kwargs})
        return None


def _build_task() -> dict:
    return {
        "conversation_id": "eval_smoke_001",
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


def _make_eval_workflow(engine, *, truncation_probe=None, max_steps=30):
    """Build the workflow the way the eval driver does: mode='eval' harness
    (answerer=None → self-answer path, qa_sample_size=1e9 → full QA pool), mock mem0."""
    built = build_harness("v4_3", mode="eval")
    env_args = dict(built.env_args)
    env_args["mem0_config"] = {"use_mock": True}
    return MemoryAgentWorkflow(
        rollout_engine=engine,
        executor=None,
        system_prompt=built.agent_args["system_prompt"],
        tools_schema=built.tools_schema,
        env_args=env_args,
        max_steps=max_steps,
        truncation_probe=truncation_probe,
    )


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


def _run(workflow, task, uid="eval_smoke_001:0", **kwargs):
    return asyncio.run(workflow.run_with_termination_handling(task=task, uid=uid, **kwargs))


_HAPPY_SCRIPT = [
    _mo(make_tool_call_str("memory_search", query="dog")),
    _mo(make_tool_call_str("create_memory", content="The user adopted a dog named Mango.")),
    _mo(make_tool_call_str("finish_event")),
    _mo(make_tool_call_str("memory_search", query="Mango biscuits")),
    _mo(make_tool_call_str("create_memory", content="Mango ate three biscuits on January 8 2024.")),
    _mo(make_tool_call_str("finish_event")),
    _mo(make_tool_call_str("memory_search", query="dog name")),
    _mo(make_tool_call_str("answer_query", answer="Mango")),
    _mo(make_tool_call_str("finish_event")),
    _mo(make_tool_call_str("memory_search", query="biscuits")),
    _mo(make_tool_call_str("answer_query", answer="three")),
    _mo(make_tool_call_str("finish_event")),
]


# ------------------------------------------- pure flatten glue (no workflow needed)


def test_episodes_to_trajectories_attaches_task_and_builds_records():
    """The driver's flatten step must attach task to each trajectory (the engine
    leaves traj.task None) so build_eval_records — which reads traj.task +
    steps[-1].info['metadata'] — yields one record per QA."""
    task = _build_task()
    terminal = Step(
        reward=0.5,
        done=True,
        metadata={
            "run_id": "run_x",
            "metadata": {
                "per_qa_f1": [0.5, 1.0],
                "per_qa_em": [0.0, 1.0],
                "extracted_answers": ["Mango", "three"],
                "raw_answers": ["Mango", "three biscuits"],
            },
        },
    )
    traj = Trajectory(name="episode", steps=[terminal])
    # Engine sets episode.task, NOT traj.task → the flatten must propagate it.
    episode = Episode(id="eval_smoke_001:0", task=task, trajectories=[traj])

    trajs = _episodes_to_trajectories([episode], [task])
    assert len(trajs) == 1
    assert trajs[0].task is task, "flatten must attach the task to the trajectory"

    records = build_eval_records(trajs)
    assert len(records) == 2  # one per QA
    assert records[0].category == "single-hop"
    assert records[0].pred_extracted == "Mango"
    assert records[1].f1 == 1.0 and records[1].em == 1.0
    # pred_raw uses the raw prose when full-length, not the extracted form.
    assert records[1].pred_raw == "three biscuits"


def test_flatten_falls_back_to_input_task_when_episode_task_missing():
    """If the engine didn't stamp episode.task (defensive), the positional input
    task is used so records are never silently dropped for empty qa_pairs."""
    task = _build_task()
    traj = Trajectory(name="episode", steps=[Step(done=True, metadata={"metadata": {}})])
    episode = Episode(id="x:0", task=None, trajectories=[traj])
    trajs = _episodes_to_trajectories([episode], [task])
    assert trajs[0].task is task


def test_flatten_skips_none_episode():
    """A permanently-failed task leaves a None result slot (raise_on_error=False);
    the flatten must skip it, not crash, so the rest of the eval still reports."""
    task_a, task_b = _build_task(), _build_task()
    traj = Trajectory(name="episode", steps=[Step(done=True, metadata={"metadata": {}})])
    ep_b = Episode(id="b:0", task=task_b, trajectories=[traj])
    trajs = _episodes_to_trajectories([None, ep_b], [task_a, task_b])
    assert len(trajs) == 1
    assert trajs[0].task is task_b


def _traj_with_run_id(conv_id: str, run_id: str) -> Trajectory:
    step = Step(done=True, metadata={"metadata": {"run_id": run_id}, "run_id": run_id})
    return Trajectory(name="episode", task={"conversation_id": conv_id}, steps=[step])


def test_aligned_run_ids_stays_task_aligned_when_an_episode_is_dropped():
    """Regression: a task whose episode committed zero trajectories is absent from the
    flattened list. run_ids must still be len(tasks), in task order, keyed by
    conversation_id — NOT a shorter positional list that mis-pairs later tasks with the
    wrong conversation's store (which would corrupt the mem0-aligned pass)."""
    tasks = [
        {"conversation_id": "convA"},
        {"conversation_id": "convB"},  # dropped: errored before any step committed
        {"conversation_id": "convC"},
    ]
    # convB produced no trajectory; only A and C survive the flatten.
    trajectories = [_traj_with_run_id("convA", "run_A"), _traj_with_run_id("convC", "run_C")]
    run_ids = _aligned_run_ids(trajectories, tasks)
    assert run_ids == ["run_A", None, "run_C"], (
        "run_ids must be task-aligned (convB→None), not positionally shifted"
    )


def test_aligned_run_ids_duplicate_conversation_stays_within_conversation():
    """Even with duplicate conversation_ids (prefix-curriculum), the recovered run_id
    always belongs to the SAME conversation, never a different one."""
    tasks = [{"conversation_id": "convA"}, {"conversation_id": "convA"}]
    trajectories = [_traj_with_run_id("convA", "run_A1")]
    run_ids = _aligned_run_ids(trajectories, tasks)
    assert run_ids == ["run_A1", "run_A1"]


# ------------------------------------------- end-to-end: workflow episode → records


def test_workflow_episode_flattens_to_per_qa_records():
    """A full self-answered episode's terminal metadata → build_eval_records yields
    a record per QA with the F1/EM the reward fn computed. This is the exact path
    the driver runs (minus UnifiedWorkflowEngine, which is box-only)."""
    task = _build_task()
    wf = _make_eval_workflow(MockRolloutEngine(_HAPPY_SCRIPT))
    wf.reset(task=_build_task(), uid="eval_smoke_001:0")
    episode = _run(wf, _build_task(), is_validation=True)

    assert isinstance(episode, Episode)
    trajs = _episodes_to_trajectories([episode], [task])
    records = build_eval_records(trajs)
    assert len(records) == len(task["qa_pairs"]) == 2
    # Both QAs answered correctly by the scripted self-answers → non-trivial F1.
    assert all(r.f1 is not None for r in records)
    assert max(r.f1 for r in records) > 0.0


# ------------------------------------------- truncation probe wiring


def test_truncation_probe_invoked_when_wired():
    """When a probe is passed via workflow_args, the workflow calls check_and_dump
    once per turn (before each get_model_response), with the event metadata contract
    the reused TruncationProbe expects."""
    spy = SpyProbe()
    wf = _make_eval_workflow(MockRolloutEngine(_HAPPY_SCRIPT), truncation_probe=spy)
    wf.reset(task=_build_task(), uid="eval_smoke_001:0")
    _run(wf, _build_task(), is_validation=True)

    assert len(spy.calls) >= 1, "probe was never invoked"
    call = spy.calls[0]
    for key in ("run_id", "conversation_id", "event_type", "step_count", "phase", "global_step"):
        assert key in call, f"probe call missing {key!r}"
    # conversation_id is latched from the task on the very first probe (pre-first-step).
    assert spy.calls[0]["conversation_id"] == "eval_smoke_001"


def test_truncation_probe_none_is_noop():
    """No probe wired (the training default) → the run completes with no probe attr
    errors and still scores."""
    wf = _make_eval_workflow(MockRolloutEngine(_HAPPY_SCRIPT), truncation_probe=None)
    wf.reset(task=_build_task(), uid="eval_smoke_001:0")
    episode = _run(wf, _build_task(), is_validation=True)
    assert episode.trajectories and episode.trajectories[0].reward is not None
