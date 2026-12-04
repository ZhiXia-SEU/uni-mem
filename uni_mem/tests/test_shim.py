"""Unit tests for the new-stack compat shim (``uni_mem/_shim.py``).

These exercise the stub branch behaviors the workflow relies on: Step backfill
from model_output (R-4), Trajectory.reward defaulting to None (R-5),
is_cumulative prefix logic (R-6), and the Workflow None-return → postprocess
contract.
"""
from __future__ import annotations

import asyncio

from uni_mem import _shim
from uni_mem._shim import (
    Episode,
    ModelOutput,
    Step,
    TerminationEvent,
    TerminationReason,
    Trajectory,
    Workflow,
)


def test_step_from_model_output_backfills_training_payload():
    mo = ModelOutput(content="hi", prompt_ids=[1, 2, 3], completion_ids=[4, 5], logprobs=[-0.1, -0.2])
    s = Step.from_model_output(mo, messages=[{"role": "user", "content": "q"}])
    assert s.model_output is not None and s.model_output.prompt_ids == [1, 2, 3]
    assert s.prompt_ids == [1, 2, 3]
    assert s.response_ids == [4, 5]
    assert s.logprobs == [-0.1, -0.2]
    assert s.chat_completions[-1]["role"] == "assistant"


def test_step_without_model_output_is_the_dropped_shape():
    """A Step built without model_output is exactly what transform.py:293-296
    drops. The shim mirrors that: model_output is None."""
    s = Step(chat_completions=[{"role": "assistant", "content": "x"}])
    assert s.model_output is None


def test_trajectory_reward_defaults_none():
    t = Trajectory(steps=[Step(reward=1.0)])
    assert t.reward is None  # not 0.0 — matches rllm.types.Trajectory


def test_store_is_concrete_and_sync():
    """Regression (landed on-box 2026-07-19, migration-validation step 6 —
    docs/archive/a800_migration_validation_2026-07.md §6): the entry does
    ``Store()`` and both call sites (backend_ext global_step write,
    memory_workflow._current_global_step read) call get/set SYNCHRONOUSLY.
    rllm's ``Store`` ABC is async-abstract — exporting it raised at launch, and
    its async ``InMemoryStore`` would turn both calls into never-awaited
    coroutines (silent no-op plumb). The shim must export a concrete store
    whose get/set return plain values. Runs on both envs: stub locally, the
    ABC subclass on the box."""
    import inspect

    assert not inspect.isabstract(_shim.Store)
    s = _shim.Store()
    s.set("k", 3)
    val = s.get("k")
    assert not inspect.iscoroutine(val) and val == 3
    assert s.get("missing", 7) == 7
    assert "k" in s.keys()
    assert s.delete("k") is True
    assert s.delete("k") is False


def test_store_satisfies_rllm_abc_when_available():
    """On the box the sync store must still be an instance of rllm's Store ABC
    (the type rllm threads through workflow/engine constructors)."""
    if not _shim.HAVE_RLLM:
        import pytest

        pytest.skip("rllm not installed locally — box-only assertion")
    from rllm.workflows.store import Store as RllmStoreABC  # type: ignore

    assert isinstance(_shim.Store(), RllmStoreABC)


def test_is_cumulative_true_for_prefix_chain_false_otherwise():
    a = Step(chat_completions=[{"role": "user", "content": "u"}])
    b = Step(chat_completions=[{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}])
    assert Trajectory(steps=[a, b]).is_cumulative() is True
    # b2 drops the shared prefix (trimmed window) → non-cumulative
    b2 = Step(chat_completions=[{"role": "user", "content": "different"}])
    assert Trajectory(steps=[a, b2]).is_cumulative() is False


def test_workflow_none_return_triggers_postprocess_hooks():
    """run() returning None → framework runs postprocess_episode → our hooks fire
    and termination_reason is UNKNOWN (the None-return path, workflow.py:96)."""

    class W(Workflow):
        hooks_ran = {"reward": 0, "correct": 0, "metrics": 0}

        async def run(self, task, uid, **kwargs):
            mo = ModelOutput(content="x", prompt_ids=[1], completion_ids=[2], logprobs=[-0.1])
            step = Step.from_model_output(mo)
            step.reward = 1.0
            traj = Trajectory(name="episode", steps=[step])
            self.commit(trajectory=traj, name="episode")
            return None

        def compute_trajectory_reward(self, trajectory):
            W.hooks_ran["reward"] += 1
            super().compute_trajectory_reward(trajectory)

        def assign_episode_correctness(self, episode):
            W.hooks_ran["correct"] += 1
            super().assign_episode_correctness(episode)

        def collect_metrics(self, episode):
            W.hooks_ran["metrics"] += 1
            super().collect_metrics(episode)

    wf = W(rollout_engine=None, executor=None)
    wf.reset(task={"t": 1}, uid="task:0")
    ep = asyncio.run(wf.run_with_termination_handling(task={"t": 1}, uid="task:0"))

    assert isinstance(ep, Episode)
    assert ep.termination_reason == TerminationReason.UNKNOWN
    assert W.hooks_ran == {"reward": 1, "correct": 1, "metrics": 1}
    assert ep.trajectories[0].reward == 1.0


def test_workflow_termination_event_carries_reason():
    class W(Workflow):
        async def run(self, task, uid, **kwargs):
            mo = ModelOutput(content="x", prompt_ids=[1], completion_ids=[2], logprobs=[-0.1])
            step = Step.from_model_output(mo)
            step.reward = 0.5
            self.commit(trajectory=Trajectory(name="episode", steps=[step]), name="episode")
            raise TerminationEvent(TerminationReason.ENV_DONE)

    wf = W(rollout_engine=None, executor=None)
    wf.reset(task={}, uid="task:0")
    ep = asyncio.run(wf.run_with_termination_handling(task={}, uid="task:0"))
    assert ep.termination_reason == TerminationReason.ENV_DONE
    assert ep.trajectories[0].reward == 0.5


def test_have_rllm_false_locally():
    # Guards the LOCAL suite's assumption that the stub branch is exercised. On a
    # box with rllm installed the real classes are active — skip (by design; the
    # rest of the suite then exercises real-rllm compatibility instead).
    import importlib.util

    if importlib.util.find_spec("rllm") is not None:
        import pytest

        pytest.skip("stub-branch guard is meaningful only where rllm is absent")
    assert _shim.HAVE_RLLM is False
