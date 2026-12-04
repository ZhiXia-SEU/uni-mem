"""Phase-aware commit + metrics for ``PhasedMemoryAgentWorkflow``.

Fabricates a step list with event tags + terminal metadata (the same pattern as
``test_memory_workflow`` per-event-judge tests) and drives ``_commit_per_event``
directly — no rollout engine needed. Asserts:
- ingest phase commits ONLY ``i{c}`` trajectories, reward routed from
  ``per_qa_A_fixed`` (query trajectories dropped → query policy unchanged);
- query phase commits ONLY ``q{i}`` trajectories, reward from ``per_qa_A``;
- the phased avg_A_* scalars reach ``episode.metrics`` (and are omitted when
  absent).
"""
from __future__ import annotations

import pytest

from uni_mem.harness.builder import build_harness
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.utils.mock_llm import make_tool_call_str
from uni_mem._shim import Episode, ModelOutput, Step, Trajectory
from uni_mem.environments.phased_memory_env import (
    PHASE_POOL_BUILD,
    PHASE_STAMP_FIELD,
    POOL_RUN_ID_STAMP_FIELD,
    PhasedAgenticMemoryEnv,
)
from uni_mem.workflow.phased_workflow import PhasedMemoryAgentWorkflow
from uni_mem.workflow.keys import VALIDATE_FIELD


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.set_defer_cleanup(False)
    Mem0Factory.reset_all()


def _mo(text):
    return ModelOutput(
        text=text, content=text, reasoning="",
        prompt_ids=[1, 2], completion_ids=[3], logprobs=[-0.1],
        finish_reason="stop",
    )


def _step(event_type, event_index, reward=0.0):
    s = Step.from_model_output(_mo(make_tool_call_str("finish_event")))
    s.reward = reward
    s.info = {"event_type": event_type, "event_index": event_index}
    return s


def _make_workflow(*, global_step=0, alt_ingest_steps=1, alt_query_steps=1, **kw):
    built = build_harness("v4_3", mode="rl")
    env_args = dict(built.env_args)
    env_args["mem0_config"] = {"use_mock": True}
    wf = PhasedMemoryAgentWorkflow(
        rollout_engine=None,
        executor=None,
        system_prompt=built.agent_args["system_prompt"],
        tools_schema=built.tools_schema,
        env_args=env_args,
        env_class=PhasedAgenticMemoryEnv,
        commit_mode="per_event_judge",
        alt_ingest_steps=alt_ingest_steps,
        alt_query_steps=alt_query_steps,
        **kw,
    )
    # Pin the phase decision deterministically (no Store in a unit test).
    wf._current_global_step = lambda: global_step  # type: ignore
    return wf


def _fabricate(wf, events, *, per_qa_A=None, per_qa_A_fixed=None, evidence=None,
               per_qa_reanswer_fixed=None, episode_reward=0.7, validate=False):
    task = {"conversation_id": "c", "conversation": [], "qa_pairs": []}
    if validate:
        task[VALIDATE_FIELD] = True
    wf.reset(task=task, uid="c:0")
    steps = [_step(et, ei) for et, ei in events]
    meta = {"per_qa_evidence_chunks": evidence or []}
    if per_qa_A is not None:
        meta["per_qa_A"] = per_qa_A
    if per_qa_A_fixed is not None:
        meta["per_qa_A_fixed"] = per_qa_A_fixed
    if per_qa_reanswer_fixed is not None:
        meta["per_qa_reanswer_fixed"] = per_qa_reanswer_fixed
    steps[-1].info["metadata"] = meta
    steps[-1].reward = episode_reward
    wf._traj.steps = steps
    wf._commit_per_event()
    return {t.name: t for t in wf._completed_trajectories}


_EVENTS = [("ingest", 0), ("ingest", 1), ("query", 0), ("query", 1)]


def test_ingest_phase_commits_only_ingest_with_fixed_reward():
    """Ingest step (1:1, step 0 → ingest): only i{c} committed, reward from A_fixed."""
    wf = _make_workflow(global_step=0)
    by_name = _fabricate(
        wf, _EVENTS,
        per_qa_A=[1.0, 1.0],          # agentic verdicts (should be IGNORED)
        per_qa_A_fixed=[1.0, 0.0],    # fixed verdicts drive ingest reward
        evidence=[[0], [1]],
    )
    assert set(by_name) == {"i0", "i1"}, "ingest phase must drop query trajectories"
    assert by_name["i0"].reward == pytest.approx(1.0)  # q0 fixed verdict → chunk 0
    assert by_name["i1"].reward == pytest.approx(0.0)  # q1 fixed verdict → chunk 1


def test_phased_ingest_reward_changes_when_reanswer_switch_turns_on():
    """The user's acceptance criterion: toggling reanswer_localize OFF→ON must
    change the ingest reward for the target write action.

    q1 is fixed-WRONG (A_fixed=0) and its re-answer over the evidence-indexed
    memories got it right (reanswer=1). With the switch OFF its owning chunk 1
    gets 0.0 (a write fault); with it ON chunk 1 gets +1.0 (the write side was
    fine, the fixed-query retrieval missed it).
    """
    evidence = [[0], [1]]
    per_qa_A_fixed = [1.0, 0.0]
    per_qa_reanswer_fixed = [None, 1.0]

    # OFF: no localization correction → q1's wrong verdict routes 0 to chunk 1.
    wf_off = _make_workflow(global_step=0, reanswer_localize=False)
    by_off = _fabricate(
        wf_off, _EVENTS, per_qa_A_fixed=per_qa_A_fixed,
        per_qa_reanswer_fixed=per_qa_reanswer_fixed, evidence=evidence,
    )
    assert by_off["i1"].reward == pytest.approx(0.0)

    # ON: the re-answer success credits chunk 1 → reward rises.
    wf_on = _make_workflow(global_step=0, reanswer_localize=True)
    by_on = _fabricate(
        wf_on, _EVENTS, per_qa_A_fixed=per_qa_A_fixed,
        per_qa_reanswer_fixed=per_qa_reanswer_fixed, evidence=evidence,
    )
    assert by_on["i1"].reward == pytest.approx(1.0)
    # chunk 0 (q0 correct) is unchanged by the correction.
    assert by_on["i0"].reward == pytest.approx(1.0)


def test_phased_ingest_reward_fail_closed_on_unmeasured_reanswer():
    """A routed wrong-answer QA whose re-answer is None (infra failure / no gold)
    is unmeasured, so the owning ingest event is fail-closed and not committed."""
    wf = _make_workflow(global_step=0, reanswer_localize=True)
    by_name = _fabricate(
        wf, _EVENTS,
        per_qa_A_fixed=[1.0, 0.0],
        per_qa_reanswer_fixed=[None, None],   # q1 unmeasured
        evidence=[[0], [1]],
    )
    # q1 owns chunk 1; A=0,R=None masks that ingest event for this sibling.
    assert "i1" not in by_name


def test_query_phase_commits_only_query_with_agentic_reward():
    """Query step (1:1, step 1 → query): only q{i} committed, reward from per_qa_A."""
    wf = _make_workflow(global_step=2)
    by_name = _fabricate(
        wf, _EVENTS,
        per_qa_A=[1.0, 0.0],
        per_qa_A_fixed=[0.0, 0.0],    # fixed verdicts IGNORED in query phase
        evidence=[[0], [1]],
    )
    assert set(by_name) == {"q0", "q1"}, "query phase must drop ingest trajectories"
    assert by_name["q0"].reward == pytest.approx(1.0)
    assert by_name["q1"].reward == pytest.approx(0.0)


def test_alternating_phase_flips_with_step():
    # step 0 (even) → ingest; step 1 (odd) → query, under default 1:1.
    wf_i = _make_workflow(global_step=0)
    by_i = _fabricate(wf_i, _EVENTS, per_qa_A=[1.0, 1.0],
                      per_qa_A_fixed=[1.0, 1.0], evidence=[[0], [1]])
    assert set(by_i) == {"i0", "i1"}

    wf_q = _make_workflow(global_step=2)
    by_q = _fabricate(wf_q, _EVENTS, per_qa_A=[1.0, 0.0],
                      per_qa_A_fixed=[0.0, 0.0], evidence=[[0], [1]])
    assert set(by_q) == {"q0", "q1"}


def test_ingest_terminal_trajectory_committed():
    """The trajectory owning the terminal step (carrying flattened metadata) must
    be committed so collect_metrics can read it. In ingest phase the terminal is
    a query event by tag, but the LAST ingest event still commits — assert an
    ingest trajectory exists and holds steps."""
    wf = _make_workflow(global_step=0)
    by_name = _fabricate(
        wf, [("ingest", 0), ("query", 0)],
        per_qa_A=[1.0], per_qa_A_fixed=[1.0], evidence=[[0]],
    )
    assert "i0" in by_name and by_name["i0"].steps


# ------------------------------------------------- validation is phase-exempt

@pytest.mark.parametrize("global_step", [0, 1])
def test_validation_commits_whole_episode_on_either_phase(global_step):
    """A val rollout must commit ONE whole-episode trajectory regardless of which
    phase the trainer step is in — it doesn't train, and phase-splitting it drops
    the terminal step (which carries the flattened episode scalars)."""
    wf = _make_workflow(global_step=global_step)
    by_name = _fabricate(
        wf, _EVENTS,
        per_qa_A=[1.0, 0.0],
        per_qa_A_fixed=None,   # val never runs the fixed query (all-None by design)
        evidence=[[0], [1]],
        validate=True,
    )
    assert set(by_name) == {"episode"}
    assert len(by_name["episode"].steps) == len(_EVENTS)
    # Reward left for compute_trajectory_reward to fill from the terminal step.
    assert by_name["episode"].reward is None


def test_validation_metrics_survive_on_ingest_phase_step():
    """Regression: val on an ingest-phase step used to commit only i{c}, so the
    terminal step's flattened avg_A never reached collect_metrics and
    val/locomo/avg_A vanished on every other validation."""
    from uni_mem._shim import Episode as ShimEpisode

    wf = _make_workflow(global_step=0)  # ingest phase under 1:1
    by_name = _fabricate(
        wf, _EVENTS, per_qa_A=[1.0, 0.0], evidence=[[0], [1]], validate=True,
    )
    # env flattens the episode scalars onto the terminal step's info TOP level.
    by_name["episode"].steps[-1].info.update({"avg_A": 0.5, "num_answered": 2})
    by_name["episode"].steps[-1].reward = 0.7

    ep = ShimEpisode(id="c:0")
    ep.trajectories = [by_name["episode"]]
    wf.collect_metrics(ep)
    assert ep.metrics["avg_A"] == pytest.approx(0.5)
    assert ep.metrics["traj_reward"] == pytest.approx(0.7)

    wf.assign_episode_correctness(ep)
    assert ep.is_correct is True  # num_answered reachable again (was always False)


def test_pool_build_commits_nothing_despite_validate_stamp():
    """Pool builds ride ``execute_tasks(..., is_validation=True)`` so they carry
    VALIDATE_FIELD, but they are a side-effect-only ingestion pass whose episode
    the caller discards — they must keep committing NOTHING (pre-fix behaviour:
    built only on query steps, where the phase filter drops their i* segments)."""
    wf = _make_workflow(global_step=1)  # query step — where pools are built
    task = {
        "conversation_id": "c", "conversation": [], "qa_pairs": [],
        VALIDATE_FIELD: True,
        PHASE_STAMP_FIELD: PHASE_POOL_BUILD,
        POOL_RUN_ID_STAMP_FIELD: "pool_c_0",
    }
    wf.reset(task=task, uid="c:0")
    steps = [_step("ingest", 0), _step("ingest", 1)]
    steps[-1].info["metadata"] = {"per_qa_evidence_chunks": []}
    wf._traj.steps = steps
    wf._commit_per_event()
    assert wf._completed_trajectories == []


def test_training_commit_unchanged_without_validate_stamp():
    """Guard the exemption is keyed on the stamp only: an unstamped (training)
    episode at the same step still gets the phase-split commit."""
    wf = _make_workflow(global_step=0)
    by_name = _fabricate(
        wf, _EVENTS, per_qa_A=[1.0, 1.0], per_qa_A_fixed=[1.0, 0.0],
        evidence=[[0], [1]], validate=False,
    )
    assert set(by_name) == {"i0", "i1"}
