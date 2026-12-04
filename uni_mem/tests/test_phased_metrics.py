"""``PhasedMemoryAgentWorkflow.collect_metrics`` surfaces the phased scalars.

The base whitelist (``EPISODE_METRIC_KEYS``) can't be edited, so the subclass
merges ``PHASED_METRIC_KEYS`` on top. Asserts the avg_A_* scalars reach
``episode.metrics`` when present and are omitted when absent (the "never emit 0"
convention — an omitted key drops out of the SwanLab mean).
"""
from __future__ import annotations

import pytest

from uni_mem.harness.builder import build_harness
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.utils.mock_llm import make_tool_call_str
from uni_mem._shim import Episode, ModelOutput, Step, Trajectory
from uni_mem.environments.phased_memory_env import PhasedAgenticMemoryEnv
from uni_mem.workflow.phased_workflow import PhasedMemoryAgentWorkflow


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


def _mo():
    return ModelOutput(
        text="x", content="x", reasoning="",
        prompt_ids=[1], completion_ids=[2], logprobs=[-0.1], finish_reason="stop",
    )


def _terminal_step(info):
    s = Step.from_model_output(_mo())
    s.reward = 0.5
    s.info = info
    return s


def _make_workflow():
    built = build_harness("v4_3", mode="rl")
    env_args = dict(built.env_args)
    env_args["mem0_config"] = {"use_mock": True}
    return PhasedMemoryAgentWorkflow(
        rollout_engine=None,
        executor=None,
        system_prompt=built.agent_args["system_prompt"],
        tools_schema=built.tools_schema,
        env_args=env_args,
        env_class=PhasedAgenticMemoryEnv,
        commit_mode="per_event_judge",
    )


def test_phased_scalars_surface_to_metrics():
    wf = _make_workflow()
    step = _terminal_step({
        "avg_A": 0.5,                 # base whitelisted key
        "avg_A_fixed": 0.75,          # phased key
        "avg_A_fixed_strict": 0.75,
        "agentic_fixed_query_calls": 2,
    })
    ep = Episode(id="c:0")
    ep.trajectories = [Trajectory(name="i0", reward=0.75, steps=[step])]
    wf.collect_metrics(ep)
    assert ep.metrics["avg_A"] == pytest.approx(0.5)          # base still works
    assert ep.metrics["avg_A_fixed"] == pytest.approx(0.75)   # phased merged
    assert ep.metrics["avg_A_fixed_strict"] == pytest.approx(0.75)
    assert ep.metrics["agentic_fixed_query_calls"] == pytest.approx(2.0)


def test_absent_phased_scalar_omitted():
    wf = _make_workflow()
    step = _terminal_step({"avg_A": 0.5})  # no phased keys present
    ep = Episode(id="c:0")
    ep.trajectories = [Trajectory(name="q0", reward=0.5, steps=[step])]
    wf.collect_metrics(ep)
    assert "avg_A_fixed" not in ep.metrics
    assert "avg_A_agentic" not in ep.metrics
