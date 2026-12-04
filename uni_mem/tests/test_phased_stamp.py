"""``PhasedMemoryAgentWorkflow._stamp_qa_fields`` — the workflow→env stamp seam.

This is the layer the original phased test suite missed: every other phased test
either drives the env directly (already-stamped task handed to ``reset``) or
calls ``_commit_per_event`` directly, so nothing exercised the stamp the workflow
actually writes on the way into ``run()``.

The bug that motivated these tests: the backend's ``_build_pools_greedy`` drives
its pool-build tasks through the SAME ``workflow.run()`` as normal rollouts, and
``_stamp_qa_fields`` used to overwrite ``PHASE_STAMP_FIELD`` unconditionally with
the schedule phase. Pools are only built on query steps, so ``pool_build`` was
rewritten to ``query`` → the env took the query branch, SKIPPED ingestion, and
left the pool empty; the real query rollouts then answered from that empty store.
Mode B / Mode C trained on ~0 reward.

Covered here:
- pool-build stamp survives (phase + pool run_id verbatim), on both a query step
  and — defensively — an ingest step;
- normal tasks still get the schedule phase stamped (ingest / query);
- query tasks get the deterministic pool run_id, identical across siblings and
  matching what the backend's ``pool_build_tasks`` computed for that epoch;
- the stamped pool-build task drives the env down the pool_build branch
  (ingestion runs, sampled_qa empty) — the end-to-end property the bug broke.
"""
from __future__ import annotations

import functools
import asyncio

import pytest

from uni_mem.harness.builder import build_harness
from uni_mem.environments.phased_memory_env import (
    PHASE_POOL_BUILD,
    PHASE_STAMP_FIELD,
    POOL_RUN_ID_STAMP_FIELD,
    PhasedAgenticMemoryEnv,
)
from uni_mem.rewards.memory_reward import memory_reward_fn
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.tools.memory_tools import TOOL_MAP
from uni_mem.trainer.phased_backend_ext import pool_build_tasks
from uni_mem.workflow.phased_workflow import PhasedMemoryAgentWorkflow


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.set_defer_cleanup(False)
    Mem0Factory.reset_all()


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
    wf._current_global_step = lambda: global_step  # type: ignore
    return wf


def _task(**extra):
    return {"conversation_id": "conv_03", "conversation": [], "qa_pairs": [], **extra}


@pytest.mark.parametrize("temperature", [0.0, 0.3, 0.5])
def test_pool_temperature_reaches_model_and_does_not_leak(temperature):
    from uni_mem._shim import TerminationEvent, TerminationReason
    from uni_mem.trainer.pool_build_retry import POOL_BUILD_TEMPERATURE_FIELD

    calls = []

    class Engine:
        is_validation = True

        async def get_model_response(self, messages, **kwargs):
            calls.append(kwargs)
            # Exercise restoration through the actual workflow exception path.
            raise TerminationEvent(TerminationReason.MAX_PROMPT_LENGTH_EXCEEDED)

    wf = _make_workflow(global_step=2, gen_kwargs={"temperature": 0.7, "top_p": 0.95})
    wf.rollout_engine = Engine()
    conv = [{"role": "user", "content": "hello"}]
    t = pool_build_tasks({"conv_03": conv}, epoch=2, prefix="pool")[0]
    t[POOL_BUILD_TEMPERATURE_FIELD] = temperature
    wf.reset(t, "conv_03:0")
    ep = asyncio.run(wf.run_with_termination_handling(t, "conv_03:0"))
    assert ep.termination_reason == TerminationReason.MAX_PROMPT_LENGTH_EXCEEDED
    assert calls[-1] == {"application_id": "conv_03:0", "temperature": temperature, "top_p": 0.95}
    assert wf._gen_kwargs == {"temperature": 0.7, "top_p": 0.95}
    # Reuse the same workflow instance for normal validation.
    normal = _task(conversation=conv)
    wf.reset(normal, "conv_03:1")
    asyncio.run(wf.run_with_termination_handling(normal, "conv_03:1"))
    assert calls[-1]["temperature"] == 0.7


# ------------------------------------------------------- pool-build stamp survives

@pytest.mark.parametrize("step", [
    1,   # query block of a 1:1 cycle (where pools are built)
    0,   # ingest step — defensive: still must not be rewritten
])
def test_pool_build_stamp_is_preserved(step):
    """A backend-stamped pool-build task keeps phase=pool_build + its run_id.

    Overwriting it sends the pool build down the env's query branch (ingestion
    skipped → empty pool), which is exactly the Mode C failure this guards."""
    wf = _make_workflow(global_step=step)
    task = _task(**{
        PHASE_STAMP_FIELD: PHASE_POOL_BUILD,
        POOL_RUN_ID_STAMP_FIELD: "pool_conv_03_7",
    })
    stamped = wf._stamp_qa_fields(dict(task), {"is_validation": True})
    assert stamped[PHASE_STAMP_FIELD] == PHASE_POOL_BUILD
    assert stamped[POOL_RUN_ID_STAMP_FIELD] == "pool_conv_03_7"


def test_pool_build_task_from_backend_survives_stamp_end_to_end():
    """The exact dict ``pool_build_tasks`` emits, run through the workflow stamp,
    still drives the env's pool_build branch: ingestion runs into the shared
    run_id and no QA is sampled."""
    conv = [
        {"role": "user", "content": "Alice prefers jasmine tea.",
         "session_id": 1, "date": "2024-01-01"},
        {"role": "assistant", "content": "Noted.",
         "session_id": 1, "date": "2024-01-01"},
    ]
    task = pool_build_tasks({"conv_03": conv}, epoch=2, prefix="pool")[0]
    assert task[POOL_RUN_ID_STAMP_FIELD] == "pool_conv_03_2"

    wf = _make_workflow(global_step=1)  # query step
    stamped = wf._stamp_qa_fields(dict(task), {"is_validation": True})

    Mem0Factory.set_defer_cleanup(True)
    env = PhasedAgenticMemoryEnv.from_dict({
        **stamped,
        "tool_map": TOOL_MAP,
        "reward_fn": functools.partial(
            memory_reward_fn, bonus_weight=0.0, exclude_categories=()
        ),
        "exclude_categories": [],
        "strict_agentic_protocol": False,
    })
    env.reset(task=stamped)
    # pool_build branch: ingestion is ACTIVE (this is what the bug skipped).
    assert env.run_id == "pool_conv_03_2"
    assert env.event_type == "ingest"
    assert env.sampled_qa == []
    assert env._total_chunks > 0, "pool build must ingest, not skip to query"


# ------------------------------------------------------- normal tasks still stamped

@pytest.mark.parametrize("step,ni,nq,expected", [
    (1, 1, 1, "ingest"),
    (2, 1, 1, "query"),
    (3, 1, 1, "ingest"),
    (4, 1, 1, "query"),
    (1, 3, 1, "ingest"),
    (3, 3, 1, "ingest"),
    (4, 3, 1, "query"),
])
def test_normal_task_gets_schedule_phase(step, ni, nq, expected):
    wf = _make_workflow(global_step=step, alt_ingest_steps=ni, alt_query_steps=nq)
    stamped = wf._stamp_qa_fields(_task(), {})
    assert stamped[PHASE_STAMP_FIELD] == expected


def test_query_task_pool_run_id_matches_backend_and_all_siblings():
    """Query rollouts must derive the SAME pool run_id the backend built for this
    step — otherwise siblings query different (or nonexistent) stores."""
    # Pool identity is per-STEP: the 1-based 1:1 schedule queries at step 8.
    siblings = [
        _make_workflow(global_step=8, alt_ingest_steps=1, alt_query_steps=1)
        ._stamp_qa_fields(_task(), {})[POOL_RUN_ID_STAMP_FIELD]
        for _ in range(4)
    ]
    assert len(set(siblings)) == 1, "siblings must share one pool run_id"
    backend_task = pool_build_tasks({"conv_03": []}, epoch=8, prefix="pool")[0]
    assert siblings[0] == backend_task[POOL_RUN_ID_STAMP_FIELD]


def test_query_pool_run_id_differs_across_steps_within_a_query_block():
    """Regression (nq>1): consecutive query steps must derive DISTINCT pool ids,
    so a step can never attach to a pool built for another step's batch."""
    ids = [
        _make_workflow(global_step=s, alt_ingest_steps=1, alt_query_steps=3)
        ._stamp_qa_fields(_task(), {})[POOL_RUN_ID_STAMP_FIELD]
        for s in (2, 3, 4)  # all query steps of one 1:3 block
    ]
    assert len(set(ids)) == 3, f"query steps must not share a pool id: {ids}"


def test_ingest_task_gets_no_pool_run_id():
    """Ingest phases run on fresh per-episode run_ids — a pool stamp would make
    ``_on_episode_end`` skip cleanup and leak the store."""
    wf = _make_workflow(global_step=0)  # 1:1 step 0 → ingest
    stamped = wf._stamp_qa_fields(_task(), {})
    assert POOL_RUN_ID_STAMP_FIELD not in stamped


def test_base_stamp_fields_still_applied():
    """The phased override must not drop the base R-5 stamp (validation flag /
    resample key) — the H8 grouping gate reads it off episode.task."""
    from uni_mem.workflow.keys import RESAMPLE_KEY_FIELD, VALIDATE_FIELD

    wf = _make_workflow(global_step=4)
    train = wf._stamp_qa_fields(_task(), {})
    assert train[RESAMPLE_KEY_FIELD] == 4

    val = wf._stamp_qa_fields(_task(), {"is_validation": True})
    assert val[VALIDATE_FIELD] is True
    # val runs the STANDARD agentic path — no phase / pool stamp attached.
    assert PHASE_STAMP_FIELD not in val
    assert POOL_RUN_ID_STAMP_FIELD not in val
