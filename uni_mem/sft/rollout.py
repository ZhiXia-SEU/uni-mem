"""Drive a single teacher-led episode through MemoryEnv.

The output is a ``Trajectory`` whose last ``Step.chat_completions`` is the full
SFT message history; assistant turns already contain Qwen-format
``<tool_call>{...}</tool_call>`` text inside ``content`` (see format_convert.py
for why this matters: AgentSFTTrainer.process_trajectories reduces messages to
role+content only).

Library only; CLI orchestration lives in generate_sft_data.py.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, Sequence

from .._rllm_shim import Step, Trajectory
from ..environments.memory_env import MemoryEnv
from ..prompts.agentic_memory_agent import AGENTIC_MEMORY_SYSTEM_PROMPT
from ..tools.memory_tools import get_tools_schema
from ..utils.mock_llm import parse_qwen_tool_calls
from ..utils.retryable import call_with_retry
from .format_convert import (
    assistant_message_for_sft,
)
from .teacher_client import TeacherClient

logger = logging.getLogger(__name__)

# Re-exported for the existing ``from uni_mem.sft.rollout import get_tools_schema``
# call sites; canonical location is ``uni_mem.tools.memory_tools``.
__all__ = [
    "get_tools_schema",
    "render_obs_for_teacher",
    "run_teacher_episode",
    "run_teacher_episode_async",
]

def render_obs_for_teacher(obs: dict | None) -> str:
    """Convert env step observation back into a string the teacher can read.

    On a memory-tool turn the env returns ``{"tool_outputs": {"0:create_memory": {...}}}``;
    on a phase switch / qa advance it returns ``{"question": "..."}``. Both cases
    are flattened to a single string. JSON-encode dict outputs so the teacher
    sees structured ids it can reference in subsequent calls.
    """
    if not obs:
        return ""
    if "question" in obs:
        return str(obs["question"])
    if "tool_outputs" in obs:
        outs = obs["tool_outputs"] or {}
        chunks: list[str] = []
        for key, val in outs.items():
            if isinstance(val, (dict, list)):
                payload = json.dumps(val, ensure_ascii=False, default=str)
            else:
                payload = str(val)
            chunks.append(f"[{key}] {payload}")
        return "Tool results:\n" + "\n".join(chunks)
    # Fallback: dump anything else as JSON.
    try:
        return json.dumps(obs, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        return str(obs)


def run_teacher_episode(
    task: dict[str, Any],
    teacher: TeacherClient,
    env: MemoryEnv,
    tools_schema: Sequence[dict] | None = None,
    system_prompt: str = AGENTIC_MEMORY_SYSTEM_PROMPT,
    max_assistant_turns: int | None = None,
    uid: str | None = None,
    teacher_turn_retries: int = 5,
    teacher_turn_backoff_base: float = 5.0,
    teacher_turn_backoff_cap: float = 60.0,
) -> Trajectory:
    """Drive one episode end-to-end, return a ``Trajectory`` ready for SFT parquet.

    The returned trajectory's single step carries:
      * ``chat_completions``: full message history with Qwen-formatted assistant turns
      * ``reward``: terminal reward from ``env._finish``
      * ``done``: True
      * ``info``: env's terminal info dict (already includes scalar metadata at top level)

    Resilience: ``teacher.chat`` is a pure read BEFORE any ``env.step``, so replaying
    the turn is idempotent. A TRANSIENT failure (connection reset / 429 / 5xx that
    survived the client's fast retries) is retried at the turn level with longer
    backoff (``teacher_turn_retries`` extra attempts) so a relay outage doesn't
    abort a long teacher rollout; a PERMANENT 4xx or an exhausted budget records the
    error and finishes via ``env._finish(reason="teacher_error")``.
    """
    if tools_schema is None:
        tools_schema = get_tools_schema(env.tool_map)

    obs, _reset_info = env.reset(task)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": str(obs.get("question", ""))},
    ]

    final_reward = 0.0
    final_info: dict = {}
    turn = 0
    cap = int(max_assistant_turns) if max_assistant_turns is not None else env.max_steps + 5

    try:
        while turn < cap:
            turn += 1
            try:
                # Fast in-call retries live in teacher.chat; this outer layer rides
                # out a sustained outage (transient only, permanent 4xx re-raises).
                resp = call_with_retry(
                    lambda: teacher.chat(messages, list(tools_schema)),
                    retries=teacher_turn_retries,
                    backoff_base=teacher_turn_backoff_base,
                    backoff_cap=teacher_turn_backoff_cap,
                    logger=logger,
                    label=f"conv={task.get('conversation_id','?')} turn={turn}",
                )
            except Exception as e:  # noqa: BLE001
                # Permanent error or transient budget exhausted. Log at the episode
                # level so a relay drop is visible in the run log (not only buried in
                # the stored trajectory), then terminate through the env abort path.
                logger.warning(
                    "conv=%s: episode aborted after teacher error at turn %d/%d: %s: %s",
                    task.get("conversation_id", "?"), turn, cap, type(e).__name__, e,
                )
                messages.append(
                    {"role": "assistant", "content": f"(teacher error: {type(e).__name__}: {e})"}
                )
                _, final_reward, _, final_info = env._finish(reason="teacher_error")  # noqa: SLF001
                break

            assistant_msg = assistant_message_for_sft(resp.content, resp.tool_calls)
            messages.append(assistant_msg)

            # Two paths to pick actions for the env:
            #  (a) we have structured tool_calls from the provider; use them directly
            #      via Qwen text re-render then parse, so the *exact same string* the
            #      policy will see during SFT is what drives env.step.
            #  (b) provider returned plain text only; parse_qwen_tool_calls emits
            #      a raw-text fallback and MemoryEnv applies phase-local recovery.
            actions = parse_qwen_tool_calls(assistant_msg["content"])
            obs, reward, done, info = env.step(actions)
            if done:
                final_reward = float(reward)
                final_info = info or {}
                break

            # Env feedback role, matching the eval teacher rollout / Qwen wire
            # format: an event prompt ({"question"}) is a new user turn; in-event
            # tool output ({"tool_outputs"}) is a role:tool message (rendered by
            # the Qwen chat template as <tool_response>). Keeping the two rollouts
            # byte-identical here means SFT parquet == eval == train/inference.
            if isinstance(obs, dict) and "question" in obs:
                messages.append({"role": "user", "content": render_obs_for_teacher(obs)})
            else:
                messages.append({"role": "tool", "content": render_obs_for_teacher(obs)})
        else:
            # Loop exhausted without termination.
            _, final_reward, _, final_info = env._finish(reason="turn_cap")  # noqa: SLF001
    finally:
        # Belt-and-suspenders: if env hit an internal error before _finish ran, force
        # the per-run_id cleanup. close() is idempotent (memory_env.py:134-141).
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass

    step = Step(
        chat_completions=messages,
        reward=final_reward,
        done=True,
        metadata=dict(final_info),
    )
    traj = Trajectory(
        uid=uid or str(uuid.uuid4()),
        steps=[step],
        reward=final_reward,
        metadata={
            "task_id": task.get("conversation_id", ""),
            "data_source": task.get("data_source", ""),
            "num_assistant_turns": turn,
            **{k: v for k, v in (final_info or {}).items() if isinstance(v, (int, float, bool, str))},
        },
    )
    return traj


# ------------------------------------------------------------------ async wrapper


async def run_teacher_episode_async(
    task: dict[str, Any],
    teacher: TeacherClient,
    env_factory,
    tools_schema: Sequence[dict] | None = None,
    system_prompt: str = AGENTIC_MEMORY_SYSTEM_PROMPT,
    max_assistant_turns: int | None = None,
    uid: str | None = None,
    sem: asyncio.Semaphore | None = None,
    teacher_turn_retries: int = 5,
    teacher_turn_backoff_base: float = 5.0,
    teacher_turn_backoff_cap: float = 60.0,
) -> Trajectory:
    """Async wrapper that runs the (synchronous) episode in a thread.

    ``env_factory`` is a zero-arg callable returning a fresh MemoryEnv (one per
    rollout; env state is non-reentrant). Caller is responsible for ensuring
    Mem0Factory.configure / use_mock has been invoked beforehand. The
    ``teacher_turn_*`` knobs are forwarded to ``run_teacher_episode`` (transient
    outage turn retry).
    """

    async def _go() -> Trajectory:
        env = env_factory()
        return await asyncio.to_thread(
            run_teacher_episode,
            task,
            teacher,
            env,
            tools_schema,
            system_prompt,
            max_assistant_turns,
            uid,
            teacher_turn_retries=teacher_turn_retries,
            teacher_turn_backoff_base=teacher_turn_backoff_base,
            teacher_turn_backoff_cap=teacher_turn_backoff_cap,
        )

    if sem is None:
        return await _go()
    async with sem:
        return await _go()
