"""Compat shim so rl4memory code is importable on machines without rllm installed.

On the A800 training box `import rllm` works → these names re-export the real
classes. On the local Mac `import rllm` fails → we fall back to minimal stand-ins
whose public surface matches what our subclasses depend on. This lets the local
smoke tests (tests/test_smoke_episode.py) drive the full env/tool/agent stack
under MockLLM + MockMem0 without any rllm/vllm/mem0 native deps.

On the NEW stack the real branch resolves to rllm-main (Tool/BaseEnv/RewardOutput/
Action survive there with a compatible surface — hand-checked 2026-07-18 against
reference_packages/rllm-main; add an A800 probe if that vendored copy moves).
The fallback stubs mirror rllm 0.3.0-pre's API surface:
- Tool is a concrete (non-ABC) base class; json is a plain @property; forward
  has a default implementation.
- BaseEnv is still ABC with abstract reset / step / from_dict; exposes an `idx`
  property/setter.

Names exported:
- Tool, ToolOutput (rllm.tools.tool_base)
- BaseEnv (rllm.environments.base.base_env)
- RewardOutput (rllm.rewards.reward_types)
- Action, Step, Trajectory (rllm.agents.agent)
"""
from __future__ import annotations

try:
    from rllm.tools.tool_base import Tool, ToolOutput  # type: ignore
    from rllm.environments.base.base_env import BaseEnv  # type: ignore
    from rllm.rewards.reward_types import RewardOutput  # type: ignore
    from rllm.agents.agent import Action, Step, Trajectory  # type: ignore

    HAVE_RLLM = True
except ImportError:
    HAVE_RLLM = False

    from abc import ABC, abstractmethod
    from dataclasses import dataclass, field
    from typing import Any

    @dataclass#工具调用统一返回壳子
    class ToolOutput:
        name: str
        output: str | list | dict | None = None
        error: str | None = None
        metadata: dict | None = None

    class Tool:
        """Stub matching rllm.tools.tool_base.Tool surface used by our subclasses.

        rllm 0.3.0-pre's Tool is NOT abstract: subclasses override `json`
        (@property) and `forward`, but the base provides concrete defaults. We
        mirror that here so `issubclass(MyTool, Tool)` and duck-typed tool
        registries behave identically in both environments.
        """

        def __init__(
            self,
            name: str | None = None,
            description: str | None = None,
            function=None,
        ):
            self.name = name
            self.description = description
            self.function = function
            if function is not None:
                # Stub doesn't need function-introspection support; kept for signature parity.
                self._json = {}
                if name is not None:
                    self._json = {
                        "type": "function",
                        "function": {"name": name, "description": description or "", "parameters": {}},
                    }
            else:
                assert name is not None, "Name is required for Tool class."
                assert description is not None, "Description is required for Tool class."
                self._json = self.json  # subclass @property
                assert self._json is not None, "Json representation of the tool is required."

        @property
        def json(self) -> dict[str, Any]:
            return self._json

        def forward(self, *args, **kwargs) -> ToolOutput:
            """Default implementation mirroring rllm 0.3.0-pre.

            Subclasses override this. If a plain `function` was provided,
            invoke it and wrap the result.
            """
            if self.function is not None:
                try:
                    output = self.function(*args, **kwargs)
                    return ToolOutput(name=self.name or "unknown", output=output)
                except Exception as e:
                    return ToolOutput(name=self.name or "unknown", error=f"{type(e).__name__} - {str(e)}")
            raise NotImplementedError("Tool must implement forward() method or provide a function")

        async def async_forward(self, *args, **kwargs) -> ToolOutput:
            return self.forward(*args, **kwargs)

        def __call__(self, *args, use_async: bool = False, **kwargs) -> ToolOutput:
            if use_async:
                return self.async_forward(*args, **kwargs)  # type: ignore[return-value]
            return self.forward(*args, **kwargs)

    class BaseEnv(ABC):
        """Stub matching rllm.environments.base.base_env.BaseEnv surface.

        rllm 0.3.0-pre adds an `idx` property/setter used by the rollout
        orchestrator to tag envs with their batch position. Mirror it so our
        tests don't diverge from real behavior.
        """

        @property
        def idx(self) -> Any:
            return getattr(self, "_idx", None)

        @idx.setter
        def idx(self, value: Any) -> None:
            self._idx = value

        @abstractmethod
        def reset(self):  # returns (obs, info)
            ...

        @abstractmethod
        def step(self, action):  # returns (obs, reward, done, info)
            ...

        def close(self):
            pass

        @staticmethod
        @abstractmethod
        def from_dict(info: dict) -> "BaseEnv":
            ...

        @staticmethod
        def is_multithread_safe() -> bool:
            return True

    @dataclass(slots=True, kw_only=True)
    class RewardOutput:
        reward: float
        metadata: dict = field(default_factory=dict)
        is_correct: bool | None = None

    @dataclass
    class Action:
        action: Any = None

    @dataclass
    class Step:
        """Stub of rllm.agents.agent.Step.

        Mirrors real rllm 0.3.0-pre semantics: `metadata` is the real field,
        `info` is a read/write @property aliasing it (see
        reference_packages/rllm-0.3.0-pre/rllm/agents/agent.py:47-55). The real
        Step is a Pydantic BaseModel with extra="ignore", so an `info=` kwarg at
        construction is silently DROPPED there. We deliberately do NOT accept
        `info=` here either — construct with `metadata=` (or assign `.info`
        after) — so this stub fails the same way the box does, surfacing the
        drift locally instead of on the A800. Only chat_completions is read
        downstream (AgentSFTTrainer.process_trajectories at
        rllm/trainer/agent_sft_trainer.py:93).
        """

        chat_completions: list[dict] = field(default_factory=list)
        reward: float = 0.0
        done: bool = False
        metadata: dict | None = None

        @property
        def info(self) -> dict:
            if self.metadata is None:
                self.metadata = {}
            return self.metadata

        @info.setter
        def info(self, value: dict) -> None:
            self.metadata = value

    @dataclass
    class Trajectory:
        """Stub of rllm.agents.agent.Trajectory.

        Same metadata/info aliasing as Step above — construct with `metadata=`,
        not `info=` (the real Pydantic Trajectory drops unknown `info=`).
        """

        uid: str = ""
        steps: list[Step] = field(default_factory=list)
        reward: float = 0.0
        metadata: dict | None = None
        # Real rllm Trajectory carries the source task dict (the row from
        # execute_tasks). report.build_eval_records reads traj.task["qa_pairs"]
        # for positional QA alignment, so the shim mirrors it (default {} keeps
        # existing metadata-only construction sites working unchanged).
        task: dict = field(default_factory=dict)

        @property
        def info(self) -> dict:
            if self.metadata is None:
                self.metadata = {}
            return self.metadata

        @info.setter
        def info(self, value: dict) -> None:
            self.metadata = value
