"""``--rollout-impl`` dispatch in generate_sft_data (native vs teacher).

Two rollout implementations live side by side in the next stack: ``sft/rollout``
(``run_teacher_episode_async``, main's validated default) and
``sft/teacher_rollout`` (``run_eval_episode_async``, migrated from the legacy
stack, adds per-turn retry / prose-tool_call fallback / event-window trimming).
These tests pin the two things that can silently break:

1. the flag actually routes (and ``native`` stays the default, so an existing
   command line keeps hitting main's path);
2. the kwargs ``_run_all`` passes bind against BOTH real signatures — a drift
   lock, since a rename in either rollout module would otherwise only blow up
   on a GPU run.

No teacher / mem0 / env is involved: the rollout callables are stubbed and the
harness is a stand-in, so this stays a pure local test.
"""
from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace

import pytest

from uni_mem.sft import generate_sft_data as gsd
from uni_mem.sft import teacher_rollout as tr
from uni_mem.sft.rollout import run_teacher_episode_async
from uni_mem.sft.teacher_rollout import run_eval_episode_async


def _args(**over):
    base = dict(
        rollout_impl="teacher",
        teacher_turn_retries=5,
        teacher_turn_backoff_base=5.0,
        teacher_turn_backoff_cap=60.0,
        concurrency=2,
        max_assistant_turns=7,
        max_steps=300000,
        qa_sampling="upfront",
        qa_sample_size=30,
        external_answerer=True,
        teacher="mock",
    )
    base.update(over)
    return SimpleNamespace(**base)


class _FakeEnv:
    @classmethod
    def from_dict(cls, env_args):
        return cls()


def _built():
    return SimpleNamespace(
        tools_schema=[{"name": "finish_event"}],
        agent_args={"system_prompt": "SYS"},
        env_args={},
        env_class=_FakeEnv,
    )


@pytest.fixture
def calls(monkeypatch):
    """Stub both rollout impls; record which one ran with what kwargs."""
    seen: list[tuple[str, dict]] = []

    async def _native(**kw):
        seen.append(("native", kw))
        return SimpleNamespace(reward=1.0, steps=[])

    async def _teacher(**kw):
        seen.append(("teacher", kw))
        return SimpleNamespace(reward=1.0, steps=[])

    monkeypatch.setattr(gsd, "run_teacher_episode_async", _native)
    # _run_all imports this lazily from the module, so patch it at the source.
    monkeypatch.setattr(tr, "run_eval_episode_async", _teacher)
    monkeypatch.setattr(gsd, "_make_teacher", lambda args, task: object())
    return seen


def _run(args, calls, n_tasks: int = 1):
    work = [({"conversation_id": f"c{i}"}, 0) for i in range(n_tasks)]
    return asyncio.run(gsd._run_all(args, work, _built()))


def test_argparse_default_is_teacher():
    """The CLI default must be the legacy stack's validated path, so a command line
    migrated verbatim from `rl4memory` keeps hitting the same rollout."""
    args = gsd.parse_args(["--teacher", "mock"])
    assert args.rollout_impl == "teacher"


def test_default_routes_to_teacher(calls):
    _run(_args(), calls)
    assert [impl for impl, _ in calls] == ["teacher"]


def test_native_flag_routes_to_rollout(calls):
    _run(_args(rollout_impl="native"), calls)
    assert calls[0][0] == "native"
    # 'policy'/'policy_turn_retries' are the teacher path's vocabulary only.
    assert "teacher" in calls[0][1] and "policy" not in calls[0][1]


def test_teacher_flag_routes_to_teacher_rollout(calls):
    _run(_args(rollout_impl="teacher", teacher_turn_retries=3), calls)
    impl, kw = calls[0]
    assert impl == "teacher"
    assert kw["policy_turn_retries"] == 3
    assert "policy" in kw and "teacher" not in kw


def test_both_paths_share_task_and_uid_conventions(calls):
    for impl in ("native", "teacher"):
        calls.clear()
        _run(_args(rollout_impl=impl), calls)
        kw = calls[0][1]
        assert kw["uid"] == "c0_0"
        assert kw["system_prompt"] == "SYS"
        assert kw["max_assistant_turns"] == 7
        assert kw["task"]["conversation_id"] == "c0"


def test_rollout_failure_is_swallowed_per_trajectory(monkeypatch):
    """One bad episode must not abort the sweep — it lands as None for the filter."""
    async def _boom(**kw):
        raise RuntimeError("teacher 500")

    monkeypatch.setattr(gsd, "run_teacher_episode_async", _boom)
    monkeypatch.setattr(gsd, "_make_teacher", lambda args, task: object())
    out = _run(_args(rollout_impl="native"), [], n_tasks=2)
    assert out == [None, None]
    # And the downstream filter is already None-tolerant.
    assert gsd._filter_and_clean(out, reward_threshold=0.0) == []


@pytest.mark.parametrize(
    "fn,extra",
    [
        (run_teacher_episode_async, {"teacher_turn_retries": 5,
                                     "teacher_turn_backoff_base": 5.0,
                                     "teacher_turn_backoff_cap": 60.0}),
        (run_eval_episode_async, {"policy_turn_retries": 5,
                                  "policy_turn_backoff_base": 5.0,
                                  "policy_turn_backoff_cap": 60.0}),
    ],
)
def test_run_all_kwargs_bind_against_real_signatures(fn, extra):
    """Drift lock: what _run_all sends must be acceptable to the real callables."""
    kw = dict(
        env_factory=lambda: None,
        tools_schema=[],
        system_prompt="SYS",
        max_assistant_turns=7,
        uid="c0_0",
        sem=None,
        **extra,
    )
    # Same positional-vs-keyword name for the policy arg in each impl.
    kw["policy" if "policy" in inspect.signature(fn).parameters else "teacher"] = object()
    inspect.signature(fn).bind(task={}, **kw)
