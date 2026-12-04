"""End-to-end: ``MemoryAgentWorkflow`` drives a full episode under MockMem0.

Mirrors ``tests/test_smoke_episode.py`` but goes through the NEW workflow rather
than the old env-step loop. A ``MockRolloutEngine`` returns scripted
``ModelOutput``s (with synthetic ``prompt_ids``/``completion_ids`` so the R-4
"every Step carries model_output" contract is checked), and the reused
``AgenticMemoryEnv`` + reward run under ``Mem0Factory.use_mock(True)``.

Runs locally (no rllm/torch): the workflow uses ``_shim`` stubs, the engine is a
fake, mem0 is mocked. This pins the closed loop
(workflow → env → mock mem0 → reward → postprocess) exactly as the box will run
it (minus real token capture, which needs the A800 tokenizer — see the skipped
break-rate test).
"""
from __future__ import annotations

import asyncio
import itertools
import re

import pytest

from uni_mem.harness.builder import build_harness
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.utils.mock_llm import make_tool_call_str
from uni_mem._shim import (
    Episode,
    ModelOutput,
    RolloutEngine,
    Trajectory,
    TerminationReason,
)
from uni_mem.workflow.memory_workflow import (
    RESAMPLE_KEY_FIELD,
    VALIDATE_FIELD,
    MemoryAgentWorkflow,
)

_TOK = itertools.count(1)

# Mirrors QwenChatTemplateParser.parse_completion (chat_template_parser.py:564-568):
# the real engine strips <tool_call> blocks out of `content` into `tool_calls`.
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


def _mo(text: str, *, finish_reason: str = "stop") -> ModelOutput:
    """Build a ModelOutput with synthetic token ids so Step.from_model_output
    yields a training-valid step (prompt_ids non-None → survives transform).

    Faithful to real ``VerlEngine.assemble_model_output`` semantics: ``text`` is
    the raw completion, ``content`` has ``<tool_call>`` blocks stripped — so any
    workflow code that (wrongly) parses ``content`` fails here too, not only on
    the box.
    """
    # Distinct prompt/completion ids per call; TEXT drives env action.
    p = [next(_TOK) for _ in range(4)]
    c = [next(_TOK) for _ in range(3)]
    return ModelOutput(
        text=text,
        content=_TOOL_CALL_BLOCK_RE.sub("", text).strip(),
        reasoning="",
        prompt_ids=p,
        completion_ids=c,
        logprobs=[-0.1, -0.2, -0.3],
        finish_reason=finish_reason,
    )


class MockRolloutEngine(RolloutEngine):
    """Returns scripted ModelOutputs; records how many turns were consumed."""

    def __init__(self, script, is_validation=False):
        super().__init__()
        self._script = list(script)
        self._idx = 0
        self.is_validation = is_validation

    async def get_model_response(self, messages, **kwargs):
        if self._idx >= len(self._script):
            # Emulate a benign 'keep talking' the env will treat as invalid.
            return _mo("<tool_call>\n{\"name\": \"finish_event\"}\n</tool_call>")
        out = self._script[self._idx]
        self._idx += 1
        return out

    @property
    def remaining(self):
        return max(0, len(self._script) - self._idx)


def _build_task() -> dict:
    return {
        "conversation_id": "wf_smoke_001",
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


def _make_workflow(engine, *, qa_sample_size=8, max_steps=30):
    """Build a workflow wired to the v2_2 harness (self-answer path so the
    workflow's own answer_query drives scoring — no external answerer needed)."""
    built = build_harness("v4_3", mode="rl")
    env_args = dict(built.env_args)
    env_args["qa_sample_size"] = qa_sample_size
    env_args["mem0_config"] = {"use_mock": True}
    return MemoryAgentWorkflow(
        rollout_engine=engine,
        executor=None,
        system_prompt=built.agent_args["system_prompt"],
        tools_schema=built.tools_schema,
        env_args=env_args,
        max_steps=max_steps,
    )


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


def _run(workflow, task, uid="wf_smoke_001:0", **kwargs):
    return asyncio.run(workflow.run_with_termination_handling(task=task, uid=uid, **kwargs))


# --------------------------------------------------------------------------- R-4

def test_full_episode_commits_and_every_step_has_model_output():
    """Happy path: search→write→finish per ingest, search→answer→finish per query.
    Asserts the episode is postprocessed, reward is set, and EVERY committed step
    carries a model_output with prompt_ids (R-4 — else transform.py:293-296 drops it).
    """
    script = [
        # ingest event 1
        _mo(make_tool_call_str("memory_search", query="dog")),
        _mo(make_tool_call_str("create_memory", content="The user adopted a dog named Mango.")),
        _mo(make_tool_call_str("finish_event")),
        # ingest event 2
        _mo(make_tool_call_str("memory_search", query="Mango biscuits")),
        _mo(make_tool_call_str("create_memory", content="Mango ate three biscuits on January 8 2024.")),
        _mo(make_tool_call_str("finish_event")),
        # query event 1
        _mo(make_tool_call_str("memory_search", query="dog name")),
        _mo(make_tool_call_str("answer_query", answer="Mango")),
        _mo(make_tool_call_str("finish_event")),
        # query event 2
        _mo(make_tool_call_str("memory_search", query="biscuits")),
        _mo(make_tool_call_str("answer_query", answer="three")),
        _mo(make_tool_call_str("finish_event")),
    ]
    engine = MockRolloutEngine(script)
    wf = _make_workflow(engine)
    wf.reset(task=_build_task(), uid="wf_smoke_001:0")
    episode = _run(wf, _build_task())

    assert isinstance(episode, Episode)
    assert len(episode.trajectories) == 1
    traj = episode.trajectories[0]
    assert traj.name == "episode"
    # R-5: trajectory reward is set and non-None (broadcast advantage asserts this).
    assert traj.reward is not None
    assert traj.reward > 0, f"expected positive reward, got {traj.reward}"
    # R-4: every committed step has a usable model_output.
    assert len(traj.steps) > 0
    for i, step in enumerate(traj.steps):
        assert step.model_output is not None, f"step {i} missing model_output"
        assert step.model_output.prompt_ids is not None, f"step {i} missing prompt_ids"
        assert len(step.prompt_ids) > 0, f"step {i} empty prompt_ids after backfill"
    # metrics surfaced for batch/* logging (R-12)
    assert "avg_f1" in episode.metrics or "num_answered" in episode.metrics


# --------------------------------------------------------------------------- R-5

def test_reward_non_none_on_max_steps_truncation():
    """Model never finishes an event → env truncates at max_steps. The trajectory
    must still be committed with a NON-None reward (R-5)."""
    # create_memory without a preceding search is rejected by the strict gate, so
    # the event never finishes → truncation.
    script = [_mo(make_tool_call_str("create_memory", content=f"useless {i}")) for i in range(10)]
    engine = MockRolloutEngine(script)
    wf = _make_workflow(engine, max_steps=3)
    wf.reset(task=_build_task(), uid="wf_smoke_001:0")
    episode = _run(wf, _build_task())

    assert len(episode.trajectories) == 1
    traj = episode.trajectories[0]
    assert traj.reward is not None, "R-5: reward must be non-None even on truncation"
    assert episode.termination_reason in (
        TerminationReason.ENV_DONE,
        TerminationReason.MAX_TURNS_EXCEEDED,
    )


def test_reward_non_none_when_run_raises_midway():
    """If the rollout engine blows up mid-episode, the partial trajectory is still
    committed and postprocessed with a non-None reward (R-5, ERROR path)."""

    class BoomEngine(RolloutEngine):
        def __init__(self):
            super().__init__()
            self._n = 0

        async def get_model_response(self, messages, **kwargs):
            self._n += 1
            if self._n >= 2:
                raise RuntimeError("boom")
            return _mo(make_tool_call_str("memory_search", query="dog"))

    wf = _make_workflow(BoomEngine())
    wf.reset(task=_build_task(), uid="wf_smoke_001:0")
    episode = _run(wf, _build_task())

    assert episode.termination_reason == TerminationReason.ERROR
    # A partial trajectory (1 step) was committed; reward resolved to non-None.
    for traj in episode.trajectories:
        assert traj.reward is not None


# --------------------------------------------------------------------------- R-5 seeding

def test_validation_flag_stamped_on_task():
    """A validation rollout stamps _rl_validate on the task (full QA pool);
    training stamps _rl_resample_key. Checks the fields the reused
    MemoryEnv._sample_qa consumes."""
    engine_val = MockRolloutEngine([], is_validation=True)
    wf = _make_workflow(engine_val)
    wf.reset(task=_build_task(), uid="wf_smoke_001:0")
    task = _build_task()
    stamped = wf._stamp_qa_fields(task, {})
    assert stamped.get(VALIDATE_FIELD) is True
    assert RESAMPLE_KEY_FIELD not in stamped

    engine_train = MockRolloutEngine([])
    wf2 = _make_workflow(engine_train)
    wf2.reset(task=_build_task(), uid="wf_smoke_001:0")
    stamped2 = wf2._stamp_qa_fields(_build_task(), {})
    assert stamped2.get(RESAMPLE_KEY_FIELD) == 0  # no store → global_step 0
    assert VALIDATE_FIELD not in stamped2


def test_validation_stamp_reaches_episode_task_and_grouping_gate():
    """Regression (on-box 2026-07-19, E2-1 首跑 round 2): run() stamps a COPY of
    the task while reset's latch keeps the raw dict — and postprocess_episode
    publishes ``episode.task = self.task``. Without run() re-latching the
    stamped copy, the H8 grouping gate's validation detection saw un-stamped
    episode.task and re-raised the rollout.n "fragmentation" error on every
    val batch. Asserts the stamp survives the full episode path AND that a
    6-task × n_val=1 validation batch passes the expected_n=8 gate."""
    from uni_mem.trainer.grouping import make_grouping_hook

    episodes = []
    for i in range(6):
        eng = _happy_engine()
        eng.is_validation = True
        wf = _make_workflow(eng)
        uid = f"valconv{i}:0"
        wf.reset(task=_build_task(), uid=uid)
        ep = _run(wf, _build_task(), uid=uid)
        assert isinstance(ep.task, dict) and ep.task.get(VALIDATE_FIELD) is True
        episodes.append(ep)

    try:  # the real hook dereferences config.broadcast; the shim path ignores it
        from rllm.trainer.algorithms.config import TransformConfig

        tc = TransformConfig()
    except Exception:
        tc = None
    hook = make_grouping_hook(expected_n=8)
    groups = hook(episodes, tc, None)  # must NOT raise the rollout.n gate
    assert len(groups) == 6 and all(len(g.trajectories) == 1 for g in groups)


# ------------------------------------------------------------- text vs content

def _thinky_mo(tool_call_text: str) -> ModelOutput:
    """Real-engine shape for a truncated/unclosed <think>: QwenChatTemplateParser
    puts EVERYTHING into reasoning and returns content="" (chat_template_parser.py
    :548-553) — only `text` still carries the <tool_call>."""
    p = [next(_TOK) for _ in range(4)]
    c = [next(_TOK) for _ in range(3)]
    return ModelOutput(
        text="<think>let me update memory…" + tool_call_text,
        content="",
        reasoning="let me update memory…" + tool_call_text,
        prompt_ids=p,
        completion_ids=c,
        logprobs=[-0.1, -0.2, -0.3],
        finish_reason="stop",
    )


def test_actions_parse_from_raw_text_not_stripped_content():
    """Regression (found 2026-07-16): the workflow must parse actions from
    ``output.text``. On the real VerlEngine, ``content`` has ``<tool_call>``
    stripped (and is empty on an unclosed <think>) — a workflow reading
    ``content`` degrades every action to ``__raw_text__``: stall guards force-
    advance, nothing is written, reward collapses to ~0.
    """
    # Pin the fake engine's realism first: content must NOT contain <tool_call>.
    probe = _mo(make_tool_call_str("memory_search", query="dog"))
    assert "<tool_call>" not in (probe.content or "")
    assert "<tool_call>" in probe.text

    # Worst case end-to-end: every completion is an unclosed-<think> output whose
    # content is EMPTY; actions are only recoverable from raw text.
    script = [
        _thinky_mo(make_tool_call_str("memory_search", query="dog")),
        _thinky_mo(make_tool_call_str("create_memory", content="The user adopted a dog named Mango.")),
        _thinky_mo(make_tool_call_str("finish_event")),
        _thinky_mo(make_tool_call_str("memory_search", query="Mango biscuits")),
        _thinky_mo(make_tool_call_str("create_memory", content="Mango ate three biscuits on January 8 2024.")),
        _thinky_mo(make_tool_call_str("finish_event")),
        _thinky_mo(make_tool_call_str("memory_search", query="dog name")),
        _thinky_mo(make_tool_call_str("answer_query", answer="Mango")),
        _thinky_mo(make_tool_call_str("finish_event")),
        _thinky_mo(make_tool_call_str("memory_search", query="biscuits")),
        _thinky_mo(make_tool_call_str("answer_query", answer="three")),
        _thinky_mo(make_tool_call_str("finish_event")),
    ]
    engine = MockRolloutEngine(script)
    wf = _make_workflow(engine)
    wf.reset(task=_build_task(), uid="wf_smoke_001:0")
    episode = _run(wf, _build_task())

    traj = episode.trajectories[0]
    # Actions executed (not __raw_text__-stalled): the scripted turns were all
    # consumed in order and the self-answered episode scores positive reward.
    assert engine.remaining == 0, "stall guards fired — actions were not parsed from text"
    assert traj.reward is not None and traj.reward > 0, (
        f"expected positive reward from text-parsed actions, got {traj.reward}"
    )


# ----------------------------------------------------------------- break regime

def test_event_boundary_breaks_prefix_continuity():
    """Per-event trimming must make the trajectory NON-cumulative so the verl
    transform breaks the row at each event boundary (R-6, one row per event).

    We check the shim-level chat_completions prefix relation, which is the same
    signal the real transform uses (token-prefix on the box; message-prefix here).
    """
    script = [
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
    wf = _make_workflow(MockRolloutEngine(script))
    wf.reset(task=_build_task(), uid="wf_smoke_001:0")
    episode = _run(wf, _build_task())
    traj = episode.trajectories[0]
    # With multi-event trimming the trajectory is NOT a single cumulative prefix
    # chain → transform emits multiple rows (one per event window), not one merged.
    assert traj.is_cumulative() is False, (
        "per-event trimming should break cumulative-prefix continuity"
    )


# ------------------------------------------------------------ H4: length cuts

def test_single_length_cut_continues_episode():
    """Old-stack alignment: ONE length-cut turn must not kill the episode — its
    (truncated) text goes through env.step and the rollout continues to a normal
    finish. The pre-fix behavior (kill on first cut) zeroed the WHOLE
    conversation's QA records."""
    script = [
        _mo(make_tool_call_str("memory_search", query="dog"), finish_reason="length"),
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
    engine = MockRolloutEngine(script)
    wf = _make_workflow(engine)
    wf.reset(task=_build_task(), uid="wf_smoke_001:0")
    episode = _run(wf, _build_task())

    assert engine.remaining == 0, "episode stopped at the first length cut"
    assert episode.termination_reason != TerminationReason.MAX_RESPONSE_LENGTH_EXCEEDED
    assert episode.trajectories[0].reward is not None
    assert episode.trajectories[0].reward > 0


def test_consecutive_length_cuts_terminate():
    """The runaway brake: max_consecutive_length (default 3) cuts IN A ROW →
    MAX_RESPONSE_LENGTH_EXCEEDED; a non-length turn in between resets the counter."""
    length_mo = lambda: _mo(  # noqa: E731
        make_tool_call_str("memory_search", query="loop"), finish_reason="length"
    )
    # length, length, NORMAL (resets), length, length, length → terminate at step 6.
    script = [
        length_mo(),
        length_mo(),
        _mo(make_tool_call_str("memory_search", query="dog")),
        length_mo(),
        length_mo(),
        length_mo(),
        _mo(make_tool_call_str("finish_event")),  # must never be reached
    ]
    engine = MockRolloutEngine(script)
    wf = _make_workflow(engine)
    wf.reset(task=_build_task(), uid="wf_smoke_001:0")
    episode = _run(wf, _build_task())

    assert episode.termination_reason == TerminationReason.MAX_RESPONSE_LENGTH_EXCEEDED
    assert engine.remaining == 1, "counter did not reset on the interleaved normal turn"
    traj = episode.trajectories[0]
    assert len(traj.steps) == 6
    assert traj.reward is not None  # R-5 holds on this termination path too


# ---------------------------------------------------------------- H5: executor

def test_env_calls_run_on_a_real_executor():
    """env.reset/env.step go through run_in_executor: with a dedicated
    single-thread pool, every env call must run OFF the event-loop thread."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    loop_thread_ids = set()
    env_thread_ids = set()

    script = [
        _mo(make_tool_call_str("memory_search", query="dog")),
        _mo(make_tool_call_str("finish_event")),
    ]
    engine = MockRolloutEngine(script)
    with ThreadPoolExecutor(max_workers=1) as pool:
        wf = MemoryAgentWorkflow(
            rollout_engine=engine,
            executor=pool,
            system_prompt="s",
            tools_schema=[],
            env_args={
                **{
                    k: v
                    for k, v in build_harness("v4_3", mode="rl").env_args.items()
                },
                "qa_sample_size": 2,
                "mem0_config": {"use_mock": True},
            },
            max_steps=6,
        )
        original_reset = wf.env.reset
        original_step = wf.env.step

        def spy_reset(*a, **k):
            env_thread_ids.add(threading.get_ident())
            return original_reset(*a, **k)

        def spy_step(*a, **k):
            env_thread_ids.add(threading.get_ident())
            return original_step(*a, **k)

        wf.env.reset = spy_reset
        wf.env.step = spy_step
        wf.reset(task=_build_task(), uid="wf_smoke_001:0")

        async def drive():
            loop_thread_ids.add(threading.get_ident())
            return await wf.run_with_termination_handling(
                task=_build_task(), uid="wf_smoke_001:0"
            )

        asyncio.run(drive())

    assert env_thread_ids, "env was never called"
    assert env_thread_ids.isdisjoint(loop_thread_ids), (
        "env.reset/step ran ON the event-loop thread — run_in_executor not in effect"
    )


# ---------------------------------------------------------- M1: agentic metrics

def test_collect_metrics_includes_agentic_counters():
    """The whole AGENTIC_METRIC_KEYS counter family must surface into
    episode.metrics (batch/*) — the write-collapse diagnosis chain (store→0 =
    stopped writing vs writing concisely) and the gap-audit stability counters
    (invalid actions / stall guards / tool errors / search yield) read them."""
    from uni_mem.workflow.memory_workflow import AGENTIC_METRIC_KEYS

    script = [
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
    wf = _make_workflow(MockRolloutEngine(script))
    wf.reset(task=_build_task(), uid="wf_smoke_001:0")
    episode = _run(wf, _build_task())

    present = [k for k in AGENTIC_METRIC_KEYS if k in episode.metrics]
    assert "agentic_ingest_write_tool_calls" in episode.metrics
    assert episode.metrics["agentic_ingest_write_tool_calls"] == 2.0
    assert episode.metrics["agentic_ingest_create_memory_tool_calls"] == 2.0
    assert episode.metrics["agentic_query_answer_tool_calls"] == 2.0
    # the whole counter family flows through (final_memory_count may drop when the
    # mock get_all snapshot is unavailable — tolerate that one).
    missing = set(AGENTIC_METRIC_KEYS) - set(present) - {"agentic_final_memory_count"}
    assert not missing, f"agentic counters missing from episode.metrics: {sorted(missing)}"
    # Judge/reward whitelist extensions (SwanLab gap-audit) flow the same way:
    # avg_A_strict (the use_judge_outcome reward anchor), QA coverage
    # denominators, reward-component split, and the reward-crash flag.
    for key in (
        "avg_A_strict",
        "num_questions",
        "num_pred_unknown",
        "format_bonus",
        "heuristic_bonus",
        "reward_error_flag",
    ):
        assert key in episode.metrics, f"{key} missing from episode.metrics"
    assert episode.metrics["reward_error_flag"] == 0.0
    # A clean scripted episode fires no stall guard and no invalid action.
    assert episode.metrics["agentic_invalid_action_steps"] == 0.0
    assert episode.metrics["agentic_forced_advance_invalid"] == 0.0
    # traj_reward = the episode scalar (terminal step's reward on the terminal-
    # metadata trajectory) — episode tier: identical to the old traj.reward read.
    traj = episode.trajectories[0]
    assert episode.metrics["traj_reward"] == pytest.approx(float(traj.steps[-1].reward))


# ------------------------------------------------- M11: per-event commit tier

_HAPPY_SCRIPT = [
    ("memory_search", {"query": "dog"}),
    ("create_memory", {"content": "The user adopted a dog named Mango."}),
    ("finish_event", {}),
    ("memory_search", {"query": "Mango biscuits"}),
    ("create_memory", {"content": "Mango ate three biscuits on January 8 2024."}),
    ("finish_event", {}),
    ("memory_search", {"query": "dog name"}),
    ("answer_query", {"answer": "Mango"}),
    ("finish_event", {}),
    ("memory_search", {"query": "biscuits"}),
    ("answer_query", {"answer": "three"}),
    ("finish_event", {}),
]


def _happy_engine():
    return MockRolloutEngine([_mo(make_tool_call_str(n, **kw)) for n, kw in _HAPPY_SCRIPT])


def _make_per_event_workflow(engine, commit_mode="per_event", **kw):
    built = build_harness("v4_3", mode="rl")
    env_args = dict(built.env_args)
    env_args["qa_sample_size"] = kw.pop("qa_sample_size", 8)
    env_args["mem0_config"] = {"use_mock": True}
    return MemoryAgentWorkflow(
        rollout_engine=engine,
        executor=None,
        system_prompt=built.agent_args["system_prompt"],
        tools_schema=built.tools_schema,
        env_args=env_args,
        max_steps=kw.pop("max_steps", 30),
        commit_mode=commit_mode,
        **kw,
    )


def test_per_event_commit_names_and_rewards():
    """per_event tier: one NAMED trajectory per env event; query trajs carry
    per_qa_f1, ingest trajs carry the episode reward placeholder (mirror of
    PerEventGRPO._event_reward); every reward non-None (R-5)."""
    wf = _make_per_event_workflow(_happy_engine())
    wf.reset(task=_build_task(), uid="wf_smoke_001:0")
    episode = _run(wf, _build_task())

    by_name = {t.name: t for t in episode.trajectories}
    assert set(by_name) == {"i0", "i1", "q0", "q1"}, sorted(by_name)
    # terminal metadata lives on the LAST event's trajectory
    meta = by_name["q1"].steps[-1].info.get("metadata", {})
    per_qa_f1 = meta.get("per_qa_f1", [])
    assert len(per_qa_f1) == 2
    episode_reward = float(by_name["q1"].steps[-1].reward)
    for name, traj in by_name.items():
        assert traj.reward is not None, f"{name} reward None (R-5)"
        if name.startswith("q"):
            assert traj.reward == pytest.approx(float(per_qa_f1[int(name[1:])]))
        else:
            assert traj.reward == pytest.approx(episode_reward)
    # every step still carries model_output (R-4 holds through the re-split)
    for traj in episode.trajectories:
        for step in traj.steps:
            assert step.model_output is not None
    # total steps preserved across the split
    assert sum(len(t.steps) for t in episode.trajectories) == len(_HAPPY_SCRIPT)


def test_per_event_groups_across_siblings_pass_size_gate():
    """3 siblings in per_event mode → grouping keys per event across siblings and
    the H8 size gate validates each per-event group."""
    from uni_mem.trainer.grouping import episode_broadcast_hook

    episodes = []
    for i in range(3):
        wf = _make_per_event_workflow(_happy_engine())
        uid = f"conv_pe:{i}"
        wf.reset(task=_build_task(), uid=uid)
        ep = _run(wf, _build_task(), uid=uid)
        ep.id = uid  # sibling grouping key: same task_id, distinct rollout_idx
        episodes.append(ep)

    try:  # the real hook dereferences config.broadcast; the shim path ignores it
        from rllm.trainer.algorithms.config import TransformConfig

        tc = TransformConfig()
    except Exception:
        tc = None
    groups = episode_broadcast_hook(episodes, tc, None)  # size gate runs inside
    by_id = {g.group_id: len(g.trajectories) for g in groups}
    assert by_id == {
        "conv_pe:i0": 3, "conv_pe:i1": 3, "conv_pe:q0": 3, "conv_pe:q1": 3,
    }


def test_per_event_reward_not_clobbered_by_hook():
    """compute_trajectory_reward must only FILL None (episode tier), never
    overwrite a per-event reward set at commit."""
    wf = _make_per_event_workflow(_happy_engine())
    from uni_mem._shim import Trajectory as ShimTraj

    traj = ShimTraj(name="q0", reward=0.42, steps=[_mo_step(0.9)])
    wf.compute_trajectory_reward(traj)
    assert traj.reward == pytest.approx(0.42)
    traj_none = ShimTraj(name="episode", reward=None, steps=[_mo_step(0.9)])
    wf.compute_trajectory_reward(traj_none)
    assert traj_none.reward == pytest.approx(0.9)


def test_credit_step_metrics_derive_from_per_qa_verdicts_when_enabled():
    """Attribution counters count QA outcomes from terminal metadata arrays."""
    wf = _make_per_event_workflow(_happy_engine())
    wf._reanswer_localize = True
    terminal = _mo_step(0.0)
    terminal.info = {
        "metadata": {
            "per_qa_A": [1.0, 0.0, None, 1.0],
            "per_qa_reanswer": [None, 1.0, None, 0.0],
        }
    }
    ep = Episode(id="credit:0")
    ep.trajectories = [Trajectory(name="q0", reward=0.0, steps=[terminal])]
    wf.collect_metrics(ep)
    assert ep.metrics["credit_step_n_questions"] == pytest.approx(4.0)
    assert ep.metrics["credit_step_n_answer_correct"] == pytest.approx(2.0)
    assert ep.metrics["credit_step_n_answer_wrong"] == pytest.approx(1.0)
    assert ep.metrics["credit_step_n_reanswer_correct"] == pytest.approx(1.0)
    assert ep.metrics["credit_step_n_answer_unmeasured"] == pytest.approx(1.0)


def test_credit_step_metrics_omitted_when_attribution_disabled():
    """Baseline episodes must not emit the new attribution-only metric keys."""
    wf = _make_per_event_workflow(_happy_engine())
    terminal = _mo_step(0.0)
    terminal.info = {
        "metadata": {
            "per_qa_A": [1.0, 0.0],
            "per_qa_reanswer": [None, 1.0],
        }
    }
    ep = Episode(id="credit:off")
    ep.trajectories = [Trajectory(name="q0", reward=0.0, steps=[terminal])]
    wf.collect_metrics(ep)
    assert not any(k.startswith("credit_step_") for k in ep.metrics)


def test_credit_step_mask_metrics_split_r0_and_unmeasured():
    wf = _make_per_event_workflow(_happy_engine())
    wf._query_reanswer_gate = True
    terminal = _mo_step(0.0)
    terminal.info = {
        "metadata": {
            "per_qa_A": [0.0, 0.0, 1.0, None],
            "per_qa_reanswer": [0.0, None, 1.0, None],
        }
    }
    ep = Episode(id="credit:mask")
    ep.trajectories = [Trajectory(name="q0", reward=0.0, steps=[terminal])]
    wf.collect_metrics(ep)
    assert ep.metrics["credit_step_n_query_masked_r0"] == pytest.approx(1.0)
    assert ep.metrics["credit_step_n_query_masked_none"] == pytest.approx(1.0)


def _mo_step(reward: float):
    from uni_mem._shim import Step

    s = Step.from_model_output(_mo(make_tool_call_str("finish_event")))
    s.reward = reward
    return s


def test_invalid_commit_mode_raises():
    built = build_harness("v4_3", mode="rl")
    with pytest.raises(ValueError, match="commit_mode"):
        MemoryAgentWorkflow(
            rollout_engine=_happy_engine(),
            executor=None,
            system_prompt=built.agent_args["system_prompt"],
            tools_schema=built.tools_schema,
            env_args={**dict(built.env_args), "mem0_config": {"use_mock": True}},
            commit_mode="bogus",
        )


# ------------------------------------- per_event_judge tier (E3 attribution)


def _commit_judge_events(wf, events, per_qa_A, evidence, episode_reward=0.7,
                         per_qa_reanswer=None):
    """Fabricate a per-event trajectory and run the judge commit directly.

    ``events`` = ordered ``(event_type, event_index)`` pairs, one step each; the
    terminal step carries the flattened reward metadata + the episode reward,
    exactly where ``_commit_per_event`` reads them. Returns ``{name: traj}``.
    """
    wf.reset(task=_build_task(), uid="conv_judge:0")
    steps = []
    for event_type, event_index in events:
        s = _mo_step(0.0)
        s.info = {"event_type": event_type, "event_index": event_index}
        steps.append(s)
    steps[-1].info["metadata"] = {
        "per_qa_A": per_qa_A,
        "per_qa_evidence_chunks": evidence,
    }
    if per_qa_reanswer is not None:
        steps[-1].info["metadata"]["per_qa_reanswer"] = per_qa_reanswer
    steps[-1].reward = episode_reward
    wf._traj.steps = steps
    wf._commit_per_event()
    return {t.name: t for t in wf._completed_trajectories}


_JUDGE_EVENTS = [("ingest", 0), ("ingest", 1), ("query", 0), ("query", 1)]


def test_per_event_judge_query_rewards_and_ingest_attribution():
    """query → per_qa_A verdict; ingest → SUM of routed verdicts via evidence
    chunks; unrelated ingest commits 0.0 (left for the grouping-hook drop)."""
    wf = _make_per_event_workflow(_happy_engine(), commit_mode="per_event_judge")
    by_name = _commit_judge_events(
        wf, _JUDGE_EVENTS, per_qa_A=[1.0, 1.0], evidence=[[0], [0]]
    )
    assert set(by_name) == {"i0", "i1", "q0", "q1"}
    assert by_name["q0"].reward == pytest.approx(1.0)
    assert by_name["q1"].reward == pytest.approx(1.0)
    assert by_name["i0"].reward == pytest.approx(2.0)  # both QAs route to chunk 0
    assert by_name["i1"].reward == pytest.approx(0.0)  # no QA routes here


def test_per_event_judge_mixed_verdicts_route_separately():
    wf = _make_per_event_workflow(_happy_engine(), commit_mode="per_event_judge")
    by_name = _commit_judge_events(
        wf, _JUDGE_EVENTS, per_qa_A=[1.0, 0.0], evidence=[[0], [1]]
    )
    assert by_name["q0"].reward == pytest.approx(1.0)
    assert by_name["q1"].reward == pytest.approx(0.0)
    assert by_name["i0"].reward == pytest.approx(1.0)  # q0's verdict
    assert by_name["i1"].reward == pytest.approx(0.0)  # q1's verdict


def test_per_event_judge_reanswer_credits_wrong_query_when_switch_on():
    """reanswer_localize ON: an A=0 QA whose re-answer succeeded (per_qa_reanswer=1)
    contributes +1.0 to its owning ingest chunk, not 0.0 — the write side was fine,
    retrieval missed it."""
    wf = _make_per_event_workflow(
        _happy_engine(), commit_mode="per_event_judge", reanswer_localize=True
    )
    by_name = _commit_judge_events(
        wf, _JUDGE_EVENTS, per_qa_A=[1.0, 0.0], evidence=[[0], [1]],
        per_qa_reanswer=[None, 1.0],
    )
    # q1 is wrong (A=0) but its re-answer succeeded → chunk 1 gets the bonus.
    assert by_name["i0"].reward == pytest.approx(1.0)   # q0 only
    assert by_name["i1"].reward == pytest.approx(1.0)   # q1's re-answer bonus


def test_per_event_judge_reanswer_noop_when_switch_off():
    """reanswer_localize OFF (default): per_qa_reanswer is present but ignored —
    the A=0 QA contributes 0 to its chunk, exactly the pre-switch baseline."""
    wf = _make_per_event_workflow(_happy_engine(), commit_mode="per_event_judge")
    by_name = _commit_judge_events(
        wf, _JUDGE_EVENTS, per_qa_A=[1.0, 0.0], evidence=[[0], [1]],
        per_qa_reanswer=[None, 1.0],
    )
    assert by_name["i1"].reward == pytest.approx(0.0)   # bonus ignored


def test_per_event_judge_reanswer_wrong_still_uncounted():
    """reanswer_localize ON but the re-answer ALSO failed (0.0): the QA stays an
    uncounted write fault — no bonus."""
    wf = _make_per_event_workflow(
        _happy_engine(), commit_mode="per_event_judge", reanswer_localize=True
    )
    by_name = _commit_judge_events(
        wf, _JUDGE_EVENTS, per_qa_A=[1.0, 0.0], evidence=[[0], [1]],
        per_qa_reanswer=[None, 0.0],
    )
    assert by_name["i1"].reward == pytest.approx(0.0)


# ------------------------------------------------- query-side re-answer gating
# query_reanswer_gate (dual-stage evnext): a wrong query's reward is gated off the
# re-answer verdict — reanswer 1 → query reward 0 (memory exists, retrieval missed);
# reanswer 0/None → query event masked (memory absent / unmeasured → no gradient).


def _make_query_gated_workflow(**kw):
    return _make_per_event_workflow(
        _happy_engine(), commit_mode="per_event_judge", query_reanswer_gate=True, **kw
    )


def test_query_gate_correct_answer_unchanged():
    """A correct query (A=1) keeps reward 1 regardless of the re-answer signal."""
    wf = _make_query_gated_workflow()
    by_name = _commit_judge_events(
        wf, _JUDGE_EVENTS, per_qa_A=[1.0, 0.0], evidence=[[0], [1]],
        per_qa_reanswer=[None, 1.0],
    )
    assert by_name["q0"].reward == pytest.approx(1.0)  # correct → unchanged


def test_query_gate_reanswer_one_gives_zero():
    """A wrong query whose re-answer succeeded (memory exists) → query reward 0,
    NOT masked — the loop should learn from the retrieval miss."""
    wf = _make_query_gated_workflow()
    by_name = _commit_judge_events(
        wf, _JUDGE_EVENTS, per_qa_A=[1.0, 0.0], evidence=[[0], [1]],
        per_qa_reanswer=[None, 1.0],
    )
    assert "q1" in by_name                       # not masked
    assert by_name["q1"].reward == pytest.approx(0.0)


def test_query_gate_reanswer_zero_masks_event():
    """A wrong query whose re-answer ALSO failed (memory absent) → the query event
    is masked (not committed → no gradient)."""
    wf = _make_query_gated_workflow()
    by_name = _commit_judge_events(
        wf, _JUDGE_EVENTS, per_qa_A=[1.0, 0.0], evidence=[[0], [1]],
        per_qa_reanswer=[None, 0.0],
    )
    assert "q1" not in by_name                    # masked


def test_query_gate_reanswer_none_masks_event():
    """A wrong query whose re-answer was UNMEASURED (None) → masked, same as reanswer
    =0. The unmeasured sibling must not be penalised vs a reanswer=1 sibling."""
    wf = _make_query_gated_workflow()
    by_name = _commit_judge_events(
        wf, _JUDGE_EVENTS, per_qa_A=[1.0, 0.0], evidence=[[0], [1]],
        per_qa_reanswer=[None, None],
    )
    assert "q1" not in by_name                    # masked (unmeasured ≠ 0)


def test_query_gate_off_keeps_baseline_wrong_zero():
    """query_reanswer_gate OFF (default): a wrong query keeps reward 0 — the
    baseline (no re-answer gating), even if per_qa_reanswer is present."""
    wf = _make_per_event_workflow(_happy_engine(), commit_mode="per_event_judge")
    by_name = _commit_judge_events(
        wf, _JUDGE_EVENTS, per_qa_A=[1.0, 0.0], evidence=[[0], [1]],
        per_qa_reanswer=[None, 1.0],
    )
    assert "q1" in by_name                        # not masked
    assert by_name["q1"].reward == pytest.approx(0.0)


def test_per_event_judge_unmeasured_query_skipped_terminal_falls_back():
    """A=None → unmeasured ≠ 0: a non-terminal query event is NOT committed; the
    terminal event always commits (metrics source) with the episode reward."""
    wf = _make_per_event_workflow(_happy_engine(), commit_mode="per_event_judge")
    by_name = _commit_judge_events(
        wf,
        [("ingest", 0), ("query", 0), ("query", 1)],
        per_qa_A=[None, None],
        evidence=[[0], [0]],
        episode_reward=0.42,
    )
    assert set(by_name) == {"i0"}
    assert by_name["i0"].reward == pytest.approx(0.0)  # no measured routed QA


def test_per_event_judge_full_episode_without_judge():
    """End-to-end on the real (mock-mem0) env with NO judge wired: per_qa_A is
    all-None → only the terminal query commits (episode-reward fallback), the
    other query is skipped, and ingest events carry 0.0 attribution sums. Every
    committed reward non-None (R-5); steps preserved for committed events."""
    wf = _make_per_event_workflow(_happy_engine(), commit_mode="per_event_judge")
    wf.reset(task=_build_task(), uid="wf_judge_e2e:0")
    episode = _run(wf, _build_task())

    by_name = {t.name: t for t in episode.trajectories}
    assert set(by_name) == {"i0", "i1"}, sorted(by_name)
    assert by_name["i0"].reward == pytest.approx(0.0)
    assert by_name["i1"].reward == pytest.approx(0.0)
    for traj in episode.trajectories:
        assert traj.reward is not None
        for step in traj.steps:
            assert step.model_output is not None


def test_collect_metrics_traj_reward_binds_episode_scalar():
    """per-event commits: batch/traj_reward must be the EPISODE reward (terminal
    step's reward on the terminal-metadata trajectory), NOT whichever event
    trajectory the loop visited last — the pre-fix last-write-wins bug reported
    the terminal event's per-event verdict (e.g. per_qa_A=1.0) as traj_reward."""
    from uni_mem._shim import Episode as ShimEpisode, Trajectory as ShimTraj

    wf = _make_per_event_workflow(_happy_engine(), commit_mode="per_event_judge")
    terminal_step = _mo_step(0.0)
    # env-flattened episode scalars live at the terminal step's info TOP level
    # (memory_env.py:498-510) — that's the terminal-trajectory discriminator.
    terminal_step.info = {"avg_A": 0.5, "avg_f1": 0.33}
    terminal_step.reward = 0.7  # episode reward
    i0 = ShimTraj(name="i0", reward=2.0, steps=[_mo_step(0.0)])  # attribution sum
    q1 = ShimTraj(name="q1", reward=1.0, steps=[terminal_step])  # per-event verdict
    ep = ShimEpisode(id="conv_cm:0")
    ep.trajectories = [i0, q1]  # realistic commit order: terminal event last

    wf.collect_metrics(ep)
    assert ep.metrics["traj_reward"] == pytest.approx(0.7)  # not q1.reward (1.0)
    assert ep.metrics["avg_A"] == pytest.approx(0.5)  # scalar harvest unchanged


# ------------------------------------------ L1: RL-side lazy truncation probe

_PROBE_CFG = {
    "output_dir": "/tmp/trunc",
    "max_prompt_length": 1000,
    "tokenizer_path": "some/model",
    "disable_thinking": False,
    "per_step_dump_cap": 5,
}


class _FakeProbe:
    def __init__(self):
        self.calls = 0

    def check_and_dump(self, messages, **kwargs):
        self.calls += 1
        return None


@pytest.fixture()
def _clear_probe_cache():
    from uni_mem.workflow import memory_workflow as mw

    mw._PROBE_CACHE.clear()
    yield mw
    mw._PROBE_CACHE.clear()


def test_probe_lazy_build_is_process_cached(monkeypatch, _clear_probe_cache):
    mw = _clear_probe_cache
    builds, fake = [], _FakeProbe()
    monkeypatch.setattr(mw, "_build_truncation_probe", lambda cfg: (builds.append(1), fake)[1])
    assert mw._get_or_build_truncation_probe(dict(_PROBE_CFG)) is fake
    assert mw._get_or_build_truncation_probe(dict(_PROBE_CFG)) is fake
    assert len(builds) == 1  # tuple-key cache: same config builds ONCE per process


def test_probe_build_failure_caches_none(monkeypatch, _clear_probe_cache):
    mw = _clear_probe_cache
    builds = []

    def boom(cfg):
        builds.append(1)
        raise RuntimeError("no transformers here")

    monkeypatch.setattr(mw, "_build_truncation_probe", boom)
    assert mw._get_or_build_truncation_probe(dict(_PROBE_CFG)) is None
    assert mw._get_or_build_truncation_probe(dict(_PROBE_CFG)) is None
    assert len(builds) == 1  # persistent failure must not retry every step


def test_workflow_lazy_builds_probe_from_config(monkeypatch, _clear_probe_cache):
    mw = _clear_probe_cache
    fake = _FakeProbe()
    monkeypatch.setattr(mw, "_build_truncation_probe", lambda cfg: fake)
    script = [
        _mo(make_tool_call_str("memory_search", query="dog")),
        _mo(make_tool_call_str("finish_event")),
    ]
    built = build_harness("v4_3", mode="rl")
    wf = MemoryAgentWorkflow(
        rollout_engine=MockRolloutEngine(script),
        executor=None,
        system_prompt=built.agent_args["system_prompt"],
        tools_schema=built.tools_schema,
        env_args={**dict(built.env_args), "qa_sample_size": 2, "mem0_config": {"use_mock": True}},
        max_steps=6,
        truncation_probe_config=dict(_PROBE_CFG),
    )
    wf.reset(task=_build_task(), uid="wf_smoke_001:0")
    _run(wf, _build_task())
    assert fake.calls > 0, "config-threaded probe was never invoked during rollout"


def test_live_probe_wins_over_config(monkeypatch, _clear_probe_cache):
    mw = _clear_probe_cache
    live = _FakeProbe()
    monkeypatch.setattr(
        mw, "_build_truncation_probe",
        lambda cfg: (_ for _ in ()).throw(AssertionError("builder must not run when a live probe is given")),
    )
    script = [_mo(make_tool_call_str("finish_event"))]
    built = build_harness("v4_3", mode="rl")
    wf = MemoryAgentWorkflow(
        rollout_engine=MockRolloutEngine(script),
        executor=None,
        system_prompt=built.agent_args["system_prompt"],
        tools_schema=built.tools_schema,
        env_args={**dict(built.env_args), "qa_sample_size": 2, "mem0_config": {"use_mock": True}},
        max_steps=4,
        truncation_probe=live,
        truncation_probe_config=dict(_PROBE_CFG),
    )
    wf.reset(task=_build_task(), uid="wf_smoke_001:0")
    _run(wf, _build_task())
    assert live.calls > 0


# ------------------------------------------ L2: snapshot unified to raw text

def test_snapshot_assistant_is_raw_and_dump_stitching_dedups():
    """Every step snapshot's assistant tail must be the RAW completion (with
    <tool_call> intact — recoverable in dumps), and the reused trajectory_dump
    stitcher must reassemble each assistant turn exactly ONCE (no parsed+raw
    adjacent duplicates)."""
    from uni_mem.eval.trajectory_dump import _full_messages

    wf = _make_workflow(_happy_engine())
    wf.reset(task=_build_task(), uid="wf_smoke_001:0")
    episode = _run(wf, _build_task())
    traj = episode.trajectories[0]

    for i, step in enumerate(traj.steps):
        tail = step.chat_completions[-1]
        assert tail.get("role") == "assistant", f"step {i}: snapshot tail not assistant"
        assert "<tool_call>" in (tail.get("content") or ""), (
            f"step {i}: snapshot assistant is parsed (tool_call stripped), not raw"
        )

    stitched = _full_messages(traj)
    assistants = [m for m in stitched if m.get("role") == "assistant"]
    assert len(assistants) == len(traj.steps), (
        f"stitcher produced {len(assistants)} assistant turns for {len(traj.steps)} steps "
        "(parsed+raw duplication regressed)"
    )
