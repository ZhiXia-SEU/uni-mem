"""Compat shim so ``uni_mem`` imports on machines without rllm installed.

Mirror of ``rl4memory/_rllm_shim.py`` but for the **new stack** (rllm main). On
the A800 training box ``import rllm`` works → these names re-export the real
classes. On the local Mac ``import rllm`` fails → we fall back to minimal
stand-ins whose public surface matches what ``MemoryAgentWorkflow`` and the unit
tests depend on. This lets local tests drive the full workflow event loop under a
MockRolloutEngine + MockMem0 without any rllm/vllm/torch native deps.

The fallback stubs mirror rllm main (commit cd9ea0e):
- ``Workflow`` — ABC with ``run`` abstract; concrete ``commit`` /
  ``collect_trajectories`` / ``postprocess_episode`` / the four reward-and-metric
  hooks / ``reset`` / ``is_multithread_safe`` / ``run_in_executor``
  (``rllm/workflows/workflow.py:34-309``).
- ``Step`` / ``Trajectory`` / ``Episode`` — Pydantic-free dataclass equivalents
  matching ``rllm/types.py:100-381`` field-for-field on the subset we touch,
  including ``Step.model_output`` + ``Step.from_model_output`` +
  ``model_post_init`` backfill and ``Trajectory.is_cumulative()``.
- ``ModelOutput`` / ``RolloutEngine`` — from
  ``rllm/engine/rollout/rollout_engine.py:16-113``.
- ``TerminationReason`` / ``TerminationEvent`` — control flow the workflow raises.

Names exported: ``Workflow``, ``TerminationReason``, ``TerminationEvent``,
``Step``, ``Trajectory``, ``Episode``, ``ModelOutput``, ``RolloutEngine``,
``Store``, and ``HAVE_RLLM``.
"""
from __future__ import annotations

try:
    from rllm.engine.rollout.rollout_engine import ModelOutput, RolloutEngine  # type: ignore
    from rllm.types import Episode, Step, Trajectory, TrajectoryGroup  # type: ignore
    from rllm.workflows.store import Store as _RllmStoreABC  # type: ignore
    from rllm.workflows.workflow import (  # type: ignore
        TerminationEvent,
        TerminationReason,
        Workflow,
    )

    HAVE_RLLM = True

    class Store(_RllmStoreABC):  # type: ignore[misc]
        """Concrete SYNC store over rllm's async ``Store`` ABC.

        Deliberate deviation: the ABC declares ``async def get/set/delete/keys``,
        but BOTH of our call sites are synchronous (``backend_ext.py`` writes
        global_step inside ``generate_episodes`` without await;
        ``memory_workflow._current_global_step`` is a sync helper). Instantiating
        rllm's async ``InMemoryStore`` makes both calls return never-awaited
        coroutines → the global_step plumb becomes a SILENT no-op (resample key
        pinned to 0; landed on-box 2026-07-19, migration-validation step 6 —
        docs/archive/a800_migration_validation_2026-07.md §6). rllm core never
        invokes store methods itself — it only threads the instance
        (workflow.py:62, unified_workflow_engine.py:113) — so sync overrides are
        safe today; if upstream ever starts awaiting them, ``await <plain value>``
        raises TypeError loudly rather than silently dropping writes.
        """

        _MISSING = object()

        def __init__(self) -> None:
            self._d: dict = {}

        def get(self, key, default=None):
            return self._d.get(key, default)

        def set(self, key, value) -> None:
            self._d[key] = value

        def delete(self, key) -> bool:
            return self._d.pop(key, self._MISSING) is not self._MISSING

        def keys(self) -> list:
            return list(self._d)
except ImportError:
    HAVE_RLLM = False

    import asyncio
    from abc import ABC, abstractmethod
    from collections import defaultdict
    from copy import deepcopy
    from dataclasses import dataclass, field
    from enum import Enum
    from functools import partial
    from typing import Any

    # ------------------------------------------------------------------ types

    @dataclass
    class ModelOutput:
        """Stub of ``rllm.engine.rollout.rollout_engine.ModelOutput`` (:16-31).

        Only the fields the transform / Step backfill read are kept. ``prompt_ids``
        / ``completion_ids`` / ``logprobs`` are the training payload the real
        rollout captures token-in-token-out; tests synthesize them.
        """

        text: str | None = None
        content: str | None = None
        reasoning: str | None = None
        tool_calls: list | None = None
        prompt_ids: list[int] | None = None
        completion_ids: list[int] | None = None
        multi_modal_inputs: dict | None = None
        logprobs: list[float] | None = None
        prompt_logprobs: list[float] | None = None
        routing_matrices: list[str] | None = None
        prompt_length: int = 0
        completion_length: int = 0
        finish_reason: str | None = None
        weight_version: int | None = None
        metrics: dict | None = None

    class TerminationReason(Enum):
        MAX_PROMPT_LENGTH_EXCEEDED = "max_prompt_length_exceeded"
        MAX_RESPONSE_LENGTH_EXCEEDED = "max_response_length_exceeded"
        ENV_DONE = "env_done"
        MAX_TURNS_EXCEEDED = "max_turns_exceeded"
        TIMEOUT = "timeout"
        UNKNOWN = "unknown"
        ERROR = "error"

    class TerminationEvent(Exception):
        def __init__(self, reason: TerminationReason = TerminationReason.UNKNOWN):
            super().__init__(f"Terminated: {reason}")
            self.reason = reason

    @dataclass
    class Step:
        """Stub of ``rllm.types.Step`` (:100-238).

        The real Step is a Pydantic BaseModel; we use a dataclass but replicate the
        two behaviors the pipeline depends on:
        - ``model_output`` presence gates whether the transform keeps the step
          (``transform.py:293-296`` drops steps whose ``model_output`` /
          ``model_output.prompt_ids`` is None) — the R-4 failure mode.
        - ``model_post_init`` backfills ``prompt_ids`` / ``response_ids`` /
          ``logprobs`` from ``model_output`` so tests can assert the training
          payload landed. Run here from ``__post_init__``.
        """

        input: Any | None = None
        output: Any | None = None
        action: Any | None = None
        reward: float = 0.0
        done: bool = False
        metadata: dict | None = None
        prompt_ids: list = field(default_factory=list)
        response_ids: list = field(default_factory=list)
        logprobs: list = field(default_factory=list)
        chat_completions: list = field(default_factory=list)
        observation: Any = None
        thought: str = ""
        model_response: str = ""
        model_output: Any = None
        mc_return: float = 0.0
        advantage: Any = None
        weight_version: int | None = None

        def __post_init__(self):
            self.chat_completions = deepcopy(self.chat_completions)
            mo = self.model_output
            if mo is None:
                return
            if len(self.prompt_ids) == 0 and getattr(mo, "prompt_ids", None) is not None:
                self.prompt_ids = mo.prompt_ids
            if len(self.response_ids) == 0 and getattr(mo, "completion_ids", None) is not None:
                self.response_ids = mo.completion_ids
            if len(self.logprobs) == 0 and getattr(mo, "logprobs", None) is not None:
                self.logprobs = mo.logprobs
            if self.weight_version is None:
                self.weight_version = getattr(mo, "weight_version", None)
            if len(self.logprobs) > 0:
                assert len(self.response_ids) == len(self.logprobs), (
                    f"length mismatch response_ids/logprobs: "
                    f"{len(self.response_ids)} vs {len(self.logprobs)}"
                )

        @property
        def info(self) -> dict:
            if self.metadata is None:
                self.metadata = {}
            return self.metadata

        @info.setter
        def info(self, value: dict) -> None:
            self.metadata = value

        @classmethod
        def from_model_output(cls, model_output, messages=None, action=None) -> "Step":
            """Mirror ``rllm.types.Step.from_model_output`` (:225-238).

            Builds a training Step whose ``model_output`` is set (so the transform
            keeps it) and whose ``chat_completions`` is ``messages + [assistant]``.
            """
            return cls(
                prompt_ids=list(model_output.prompt_ids or []),
                response_ids=list(model_output.completion_ids or []),
                logprobs=list(model_output.logprobs or []),
                chat_completions=(messages or [])
                + [
                    {
                        "role": "assistant",
                        "content": model_output.content,
                        "reasoning": model_output.reasoning,
                    }
                ],
                thought=model_output.reasoning or "",
                action=action,
                model_response=model_output.content or "",
                model_output=model_output,
                weight_version=getattr(model_output, "weight_version", None),
            )

    _DEFAULT_TRAJ_NAME = "default_traj_name"

    @dataclass
    class Trajectory:
        """Stub of ``rllm.types.Trajectory`` (:241-314).

        ``reward`` defaults to **None** (not 0.0) — the real class does too, and the
        broadcast-mode advantage step asserts ``reward is not None`` (R-5), so tests
        must exercise that the workflow always sets it.
        """

        uid: str = ""
        name: str = _DEFAULT_TRAJ_NAME
        task: Any = None
        steps: list = field(default_factory=list)
        reward: float | None = None
        input: dict | None = None
        output: Any = None
        signals: dict = field(default_factory=dict)
        metadata: dict | None = None

        @property
        def info(self) -> dict:
            if self.metadata is None:
                self.metadata = {}
            return self.metadata

        @info.setter
        def info(self, value: dict) -> None:
            self.metadata = value

        def is_cumulative(self) -> bool:
            """Mirror ``rllm.types.Trajectory.is_cumulative`` (:301-314).

            True iff each step's chat_completions is a prefix-superset of the
            previous. Per-event trimming breaks this → one training row per event
            (``transform.py:375-398``).
            """
            prev = None
            for step in self.steps:
                if prev is not None:
                    prev_cc = prev.chat_completions
                    curr_cc = step.chat_completions
                    if not (len(curr_cc) >= len(prev_cc) and curr_cc[: len(prev_cc)] == prev_cc):
                        return False
                prev = step
            return True

    @dataclass
    class Episode:
        """Stub of ``rllm.types.Episode`` (:317-381)."""

        id: str = ""
        task: Any = None
        termination_reason: Any = None
        is_correct: bool = False
        session_id: str | None = None
        trajectories: list = field(default_factory=list)
        artifacts: dict = field(default_factory=dict)
        metrics: dict = field(default_factory=dict)
        metadata: dict = field(default_factory=dict)

        @property
        def task_id(self) -> str:
            return self.id.split(":")[0]

        @property
        def rollout_idx(self) -> str:
            return self.id.split(":")[1]

        @property
        def info(self) -> dict:
            return self.metadata

        @info.setter
        def info(self, value: dict) -> None:
            self.metadata = value

    @dataclass
    class TrajectoryGroup:
        """Stub of ``rllm.types.TrajectoryGroup`` (:384-409).

        The advantage unit: all trajectories in a group have their rewards compared
        (GRPO). ``group_id`` is ``"{task_id}:{name}"``; ``group_role`` is the name
        part (used to route per-role estimators). The grouping hook produces these.
        """

        trajectories: list = field(default_factory=list)
        group_id: str = ""
        metadata: list = field(default_factory=list)
        weight_version: int = 0

        @property
        def group_role(self) -> str:
            return self.group_id.split(":")[1] if ":" in self.group_id[:-1] else "all_groups"

        @property
        def task_id(self) -> str:
            return self.group_id.split(":")[0]

    class Store:
        """Minimal stand-in for the sync concrete ``Store`` above (cross-episode
        KV). Same surface — get/set/delete/keys — so tests exercise the exact
        call pattern the box runs.
        """

        _MISSING = object()

        def __init__(self):
            self._d: dict = {}

        def get(self, key, default=None):
            return self._d.get(key, default)

        def set(self, key, value):
            self._d[key] = value

        def delete(self, key) -> bool:
            return self._d.pop(key, self._MISSING) is not self._MISSING

        def keys(self) -> list:
            return list(self._d)

    class RolloutEngine:
        """Stub of ``rllm.engine.rollout.rollout_engine.RolloutEngine`` (:75-113).

        Tests subclass this (or duck-type it) with a scripted ``get_model_response``.
        """

        chat_parser = None
        tokenizer = None
        is_validation: bool = False

        def __init__(self, *args, **kwargs):
            self.weight_version = 0

        async def get_model_response(self, messages, **kwargs) -> "ModelOutput":
            raise NotImplementedError

        @property
        def supports_token_in_token_out(self) -> bool:
            return False

    class Workflow(ABC):
        """Stub of ``rllm.workflows.workflow.Workflow`` (:34-309).

        Concrete methods replicate the real base so the None-return contract
        (run() returns None → framework runs ``postprocess_episode`` → the four
        hooks) is exercised locally exactly as on the box.
        """

        def __init__(
            self,
            rollout_engine=None,
            executor=None,
            timeout=1e6,
            gamma=0.0,
            reward_bonus_coeff=0.0,
            store: "Store | None" = None,
            **kwargs,
        ):
            self.rollout_engine = rollout_engine
            self.executor = executor
            self.timeout = int(timeout)
            self.gamma = gamma
            self.reward_bonus_coeff = reward_bonus_coeff
            self.store = store
            self._completed_trajectories: list = []
            self.uid: str | None = None
            self.task: dict | None = None

        @abstractmethod
        async def run(self, task: dict, uid: str, **kwargs):  # -> Episode | None
            ...

        async def run_with_termination_handling(self, task: dict, uid: str, **kwargs) -> "Episode":
            """Mirror ``workflow.py:80-105``: run(), then postprocess on
            None-return / TerminationEvent / timeout / error."""
            timeout = kwargs.pop("timeout", self.timeout)
            try:
                coro = self.run(task, uid, **kwargs)
                output = await asyncio.wait_for(coro, timeout=timeout)
                if output is not None and isinstance(output, Episode):
                    return output
                return self.postprocess_episode(self.collect_trajectories(), TerminationReason.UNKNOWN)
            except asyncio.TimeoutError:
                return self.postprocess_episode(self.collect_trajectories(), TerminationReason.TIMEOUT)
            except TerminationEvent as e:
                return self.postprocess_episode(self.collect_trajectories(), e.reason)
            except Exception as e:  # noqa: BLE001
                import traceback

                error_details = {
                    "error_message": str(e),
                    "error_type": type(e).__name__,
                    "traceback": traceback.format_exc(),
                }
                return self.postprocess_episode(
                    self.collect_trajectories(), TerminationReason.ERROR, error=error_details
                )

        def commit(self, name=None, agent=None, trajectory=None, reset=False) -> None:
            assert agent is not None or trajectory is not None
            assert agent is None or trajectory is None
            traj = agent.trajectory if agent is not None else trajectory
            if name:
                traj.name = name
            if traj.steps:
                self._completed_trajectories.append(deepcopy(traj))
            if agent is not None and reset:
                agent.reset()

        def collect_trajectories(self) -> "Episode":
            episode = Episode()
            episode.trajectories.extend(self._completed_trajectories)
            return episode

        def compute_trajectory_reward(self, trajectory) -> None:
            trajectory.reward = sum(d.reward for d in trajectory.steps)

        def adjust_step_rewards(self, trajectory) -> None:
            if self.reward_bonus_coeff > 0.0:
                raw = [s.reward for s in trajectory.steps]
                for i in range(1, len(trajectory.steps)):
                    trajectory.steps[i].reward += self.reward_bonus_coeff * (raw[i] - raw[i - 1])
            if self.gamma > 0.0:
                G = 0.0
                for step in reversed(trajectory.steps):
                    G = step.reward + self.gamma * G
                    step.reward = G

        def assign_episode_correctness(self, episode) -> None:
            total = 0.0
            for traj in episode.trajectories:
                total += traj.reward or 0
            episode.is_correct = total > 0

        def collect_metrics(self, episode) -> None:
            metrics = defaultdict(list)
            for traj in episode.trajectories:
                metrics[traj.name].append(traj.reward or 0.0)
            episode.metrics = {f"{k}_acc": float(sum(v) / len(v)) for k, v in metrics.items()}

        def postprocess_episode(self, episode, termination_reason=None, error=None) -> "Episode":
            episode.id = self.uid
            episode.task = self.task
            for trajectory in episode.trajectories:
                if trajectory.steps and not trajectory.steps[-1].chat_completions:
                    trajectory.steps.pop()
                self.compute_trajectory_reward(trajectory)
                if len(trajectory.steps) > 1:
                    self.adjust_step_rewards(trajectory)
            self.assign_episode_correctness(episode)
            self.collect_metrics(episode)
            if error is not None:
                episode.info["error"] = error
            episode.termination_reason = termination_reason or TerminationReason.UNKNOWN
            return episode

        def reset(self, task=None, uid=None) -> None:
            self.uid = uid
            self.task = task
            self._completed_trajectories = []

        def is_multithread_safe(self) -> bool:
            return True

        async def run_in_executor(self, fn, *args, **kwargs):
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(self.executor, partial(fn, *args, **kwargs))


__all__ = [
    "HAVE_RLLM",
    "Workflow",
    "TerminationReason",
    "TerminationEvent",
    "Step",
    "Trajectory",
    "TrajectoryGroup",
    "Episode",
    "ModelOutput",
    "RolloutEngine",
    "Store",
]
