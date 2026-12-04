"""Drive an eval episode through AgenticMemoryEnv using an OpenAI-compatible
chat API as the policy — no rllm engine, no local tokenizer.

This is the eval counterpart of ``sft/rollout.py`` (external-answerer eval:
``build_harness(mode="eval")`` with an ``ExternalAnswerer`` in the env; the
policy only retrieves + ``finish_event``, the frozen answerer synthesizes each
answer inside the env's query event).

Why this exists (CLAUDE.md §4 / eval design): the rllm ``AgentExecutionEngine``
in ``run_eval`` tokenizes + applies the chat template LOCALLY, which forces
``--tokenizer-path`` to match the served model — mandatory for RL, pure overhead
for accuracy-only eval. Here the server tokenizes; the client only exchanges
``messages`` + OpenAI-native ``tools``. So the SAME code drives an external relay
API (e.g. gpt-5.4) and a locally-served OpenAI-compatible endpoint (vLLM) with
zero tokenizer wiring.

Dual message histories (scheme C)
=================================
A single history cannot satisfy both consumers at once, because we lack rllm's
chat_template render layer that translates structured tool_calls into Qwen text.
So the loop maintains TWO synchronized histories:

* ``api_messages`` — sent to the policy endpoint. OpenAI-native protocol:
  assistant turns carry STRUCTURED ``tool_calls`` (with ``id``) and every tool
  call is answered by a ``role:tool`` message whose ``tool_call_id`` matches.
  This is what a strict endpoint (gpt-4.1 / gpt-5) validates — a missing
  ``tool_call_id`` is a hard 400. USED ONLY to talk to the model; never stored.

* ``record_messages`` — stored in the Trajectory (-> parquet) AND used to drive
  the env. Qwen wire format: assistant turns are FLAT ``<tool_call>{...}</tool_call>``
  text (no id), tool results are ``role:tool`` text. This equals what a Qwen
  policy generates/receives, so the data is train/inference consistent and NOT
  OOD when used for SFT. The env is driven by parsing THIS flat text (never the
  raw structured resp), so reward matches exactly what a Qwen policy would decode.

The ``tool_call_id`` requirement is a SERVICE-layer protocol check (OpenAI-strict
endpoints enforce it; local vLLM is lax), not a model property — Qwen has no id
concept and pairs tool results by position. Keeping ids only in ``api_messages``
means they never reach the training data. The finish_event ack (below) likewise
lives only in ``api_messages`` and is dropped by the very next trim, so it never
enters the trained distribution.

Library only; CLI orchestration lives in ``run_eval_teacher.py``.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from typing import Any, Sequence

from .._rllm_shim import Step, Trajectory
from ..environments.agentic_memory_env import AgenticMemoryEnv
from .format_convert import (
    NormalizedToolCall,
    openai_tool_calls_to_qwen_text,
)
from .rollout import render_obs_for_teacher
from .teacher_client import TeacherClient, TeacherResponse
from ..utils.mock_llm import parse_qwen_tool_calls
from ..utils.retryable import call_with_retry

logger = logging.getLogger(__name__)

__all__ = [
    "normalized_tool_calls",
    "record_assistant_message",
    "api_assistant_message",
    "api_tool_messages",
    "trim_to_recent_events",
    "run_eval_episode",
    "run_eval_episode_async",
]

# Event-window size, mirroring MemoryAgent._CURRENT_EVENT_ROUNDS (memory_agent.py:26).
# The env exposes ONE external event at a time; earlier events must NOT accumulate
# in the REQUEST sent to the policy (they are reachable via memory tools). Without
# trimming, a LoCoMo conversation's hundreds of events accumulate until one request
# exceeds the relay body limit (observed: Huawei proxy rejects >1MB). k=1 keeps
# system + the current event. Applied ONLY to api_messages (the sent history);
# record_messages keeps the full episode for the stored trajectory. Event
# boundaries are the env's {"question"} observations, NOT the message role.
_CURRENT_EVENT_ROUNDS = 1

# Placeholder content for the synthetic tool response that answers a finish_event
# (or any tool call the env consumed by advancing the event instead of returning a
# tool_output). Only ever appears in api_messages; the trim on the same iteration
# drops it with the finished event, so it never reaches the model's decision
# context and NEVER enters record_messages / parquet (asserted in tests).
_FINISH_ACK = "event advanced"


def _obs_is_event_boundary(obs: dict | None) -> bool:
    """True when obs is a new EVENT prompt (env advanced), False for tool feedback.

    The env returns ``{"question": ...}`` at an event boundary (reset, next ingest
    chunk, query start/advance) and ``{"tool_outputs": {...}}`` for in-event tool
    feedback. This is the event delimiter used for BOTH histories' trimming.
    """
    return bool(obs) and "question" in obs


def _split_tool_outputs(obs: dict | None) -> dict[int, str]:
    """Map an env tool-output obs to ``{tool_call_index: rendered_text}``.

    The env keys each output ``"{i}:{name}"`` where ``i`` is the position of the
    tool call within the assistant turn (agentic_memory_env.py:1009/1033). We
    recover that index so each structured tool_call in api_messages can be
    answered by its own ``role:tool`` message (OpenAI requires one answer per id).
    """
    if not obs or "tool_outputs" not in obs:
        return {}
    out: dict[int, str] = {}
    for key, val in (obs.get("tool_outputs") or {}).items():
        idx_str = str(key).split(":", 1)[0]
        try:
            idx = int(idx_str)
        except ValueError:
            continue
        if isinstance(val, (dict, list)):
            payload = json.dumps(val, ensure_ascii=False, default=str)
        else:
            payload = str(val)
        out[idx] = payload
    return out


# Sentinel emitted by parse_qwen_tool_calls when content has no parseable
# <tool_call> (a raw-text fallback the env treats as an invalid action).
_RAW_TEXT_NAME = "__raw_text__"

# Matches a whole <tool_call>...</tool_call> block (DOTALL for multi-line JSON),
# used to scrub relay-echoed calls out of the record assistant's reasoning text.
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


def _strip_tool_namespace(name: str | None) -> str:
    """Normalize a tool name to its bare form.

    A relay that routes through the Responses API can namespace function tools as
    ``functions.<name>`` (e.g. ``functions.finish_event``). The env only knows
    bare names, and OpenAI rejects a re-sent name containing ``.`` (must match
    ``^[a-zA-Z0-9_-]+$``). Take the last dotted segment so both the env action and
    the api round-trip use the bare name regardless of how the endpoint labeled it.
    """
    return str(name or "").rsplit(".", 1)[-1]


def _dedupe_calls(calls: list[NormalizedToolCall]) -> list[NormalizedToolCall]:
    """Drop exact (name, arguments) duplicates, preserving first-seen order.

    Collapses a call echoed in both the structured field and content (case B), or
    a relay that emits the same call twice. Without this, a duplicated
    ``create_memory`` would write the SAME memory twice into the episode store,
    and a duplicated ``finish_event`` trips the env's "must be called alone" guard.
    """
    seen: set[str] = set()
    out: list[NormalizedToolCall] = []
    for tc in calls:
        key = f"{tc.name}\x00{json.dumps(tc.arguments or {}, sort_keys=True, ensure_ascii=False)}"
        if key in seen:
            continue
        seen.add(key)
        out.append(tc)
    return out


def _strip_tool_call_blocks(text: str) -> str:
    """Remove every <tool_call>...</tool_call> block from a string.

    Used on ``resp.content`` so a relay that echoes the call into content (case
    B/C) can't leave a stray/duplicate <tool_call> in the recorded assistant turn
    — only the model's natural-language reasoning survives.
    """
    return _TOOL_CALL_BLOCK_RE.sub("", text or "")


def normalized_tool_calls(resp: TeacherResponse) -> list[NormalizedToolCall]:
    """Clean tool calls with ids, MERGED from both transports and deduped.

    A relay that shuttles chat.completions <-> the Responses API returns tool
    calls in three observed shapes, and NO single field is a reliable source:
      A. finish_reason='tool_calls', content=None, structured tool_calls present.
      B. finish_reason='tool_calls', content ALSO echoes <tool_call> prose (same
         calls) — the structured list is authoritative but content duplicates it.
      C. finish_reason='stop', tool_calls EMPTY, the call lives ONLY in content as
         <tool_call> prose (often with a ``functions.`` namespace prefix).

    So we take calls from BOTH ``resp.tool_calls`` AND ``resp.content``, strip the
    ``functions.`` namespace prefix a Responses-API relay may leak, then dedupe by
    (name, arguments). Merge+dedupe makes "read both" safe: A yields only the
    structured set, C yields only the content set, B collapses the duplicate to
    one. Missing case C would drop the whole event's action; double-counting B
    would write a memory twice — dedupe prevents both.
    """
    merged: list[NormalizedToolCall] = []

    # Source 1: structured tool_calls (has ids on native endpoints).
    for tc in resp.tool_calls or []:
        name = _strip_tool_namespace(tc.name)
        if not name or name == _RAW_TEXT_NAME:
            continue
        merged.append(
            NormalizedToolCall(
                name=name,
                arguments=dict(tc.arguments or {}),
                id=tc.id,
            )
        )

    # Source 2: <tool_call> prose in content (the ONLY source in case C).
    for p in parse_qwen_tool_calls(resp.content or ""):
        fn = p.get("function") or {}
        name = _strip_tool_namespace(fn.get("name") or p.get("name"))
        if not name or name == _RAW_TEXT_NAME:
            continue
        args = fn.get("arguments", p.get("arguments", {}))
        merged.append(
            NormalizedToolCall(name=name, arguments=args if isinstance(args, dict) else {})
        )

    # Dedupe by (name, arguments) — collapses case B and any relay double-emit.
    deduped = _dedupe_calls(merged)

    # Ensure every call has an id for OpenAI-strict pairing (native ids kept).
    out: list[NormalizedToolCall] = []
    for j, tc in enumerate(deduped):
        cid = tc.id or f"call_{j}"
        out.append(NormalizedToolCall(name=tc.name, arguments=dict(tc.arguments or {}), id=cid))
    return out


def record_assistant_message(resp: TeacherResponse, calls: list[NormalizedToolCall]) -> dict:
    """Assistant message for the RECORD/parquet history: flat Qwen text, no id.

    ``calls`` is the already-cleaned/deduped set from ``normalized_tool_calls``.
    We render EXACTLY those to ``<tool_call>{...}</tool_call>`` text, and strip any
    ``<tool_call>`` blocks out of ``resp.content`` first so a relay that echoes the
    call into content (case B/C) can't double it. Only the model's natural-language
    reasoning (if any) survives from content. Result: no duplicate calls, no
    ``functions.`` prefix, exactly what a Qwen policy emits and is trained on.
    """
    reasoning = _strip_tool_call_blocks(resp.content or "").strip()
    if calls:
        qwen = openai_tool_calls_to_qwen_text(calls)
        content = f"{reasoning}\n{qwen}" if reasoning else qwen
    else:
        content = reasoning
    return {"role": "assistant", "content": content}


def api_assistant_message(resp: TeacherResponse, calls: list[NormalizedToolCall]) -> dict:
    """Assistant message for the API history: STRUCTURED tool_calls with ids.

    OpenAI-native shape so a strict endpoint accepts the following ``role:tool``
    answers. When ``calls`` is empty, a plain-text assistant message is sent.
    """
    if not calls:
        return {"role": "assistant", "content": (resp.content or "").strip()}
    return {
        "role": "assistant",
        "content": resp.content or None,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments or {}, ensure_ascii=False),
                },
            }
            for tc in calls
        ],
    }


def api_tool_messages(
    calls: list[NormalizedToolCall], outputs_by_index: dict[int, str]
) -> list[dict]:
    """One ``role:tool`` answer per structured tool_call, for the API history.

    OpenAI requires EVERY assistant tool_call to be answered before the next
    request or it 400s. A call with a real env output (by position) is answered
    with it; a call the env consumed by advancing the event (e.g. finish_event,
    which returns the next event prompt rather than a tool_output) is answered
    with a synthetic ack. Acks exist ONLY here — never in record_messages.
    """
    msgs: list[dict] = []
    for i, tc in enumerate(calls):
        content = outputs_by_index.get(i, _FINISH_ACK)
        msgs.append({"role": "tool", "tool_call_id": tc.id, "content": content})
    return msgs


def _record_tool_or_user_message(obs: dict | None) -> dict:
    """Env feedback for the RECORD history.

    ``{"tool_outputs"}`` -> role:tool text (stays inside the event round);
    ``{"question"}`` -> role:user event prompt (starts a new round). Uses the SFT
    renderer for byte-identical content to sft/rollout.
    """
    if _obs_is_event_boundary(obs):
        return {"role": "user", "content": render_obs_for_teacher(obs)}
    return {"role": "tool", "content": render_obs_for_teacher(obs)}


def trim_to_recent_events(messages: list[dict], k: int) -> list[dict]:
    """Keep messages[0] (system) + the last ``k`` EVENTS. Pure; returns a new list.

    An event boundary is a ``role=="user"`` message (event prompts are the only
    user turns in both histories; tool feedback and acks are role:tool). Whole
    events are dropped, never split, so tool_call/response pairing inside an event
    stays intact — required by OpenAI (unanswered id) and by Qwen chat templates.
    Same rule as MemoryAgent._trim_messages_to_recent_rounds (memory_agent.py:
    111-132); applied identically to both histories.
    """
    if len(messages) <= 1:
        return list(messages)
    system_msg = messages[0]
    if k <= 0:
        return [system_msg]
    rest = messages[1:]
    user_starts = [i for i, m in enumerate(rest) if m.get("role") == "user"]
    if len(user_starts) <= k:
        return list(messages)
    cutoff = user_starts[-k]
    return [system_msg] + rest[cutoff:]


def run_eval_episode(
    task: dict[str, Any],
    policy: TeacherClient,
    env: AgenticMemoryEnv,
    *,
    tools_schema: Sequence[dict],
    system_prompt: str,
    max_assistant_turns: int,
    uid: str | None = None,
    policy_turn_retries: int = 5,
    policy_turn_backoff_base: float = 5.0,
    policy_turn_backoff_cap: float = 60.0,
) -> Trajectory:
    """Drive one eval episode end-to-end, return an rllm-compatible ``Trajectory``.

    Maintains two synchronized histories (see module docstring): ``api_messages``
    (structured, sent to the policy) and ``record_messages`` (flat Qwen text,
    stored + used to drive the env). The terminal step's ``metadata`` is the env's
    ``_finish`` info dict (``per_qa_f1`` / ``extracted_answers`` / ...), read by
    ``report.build_eval_records`` — same report/judge path as run_eval.

    Resilience: ``policy.chat`` is a pure read BEFORE any ``env.step``, so replaying
    a turn on the SAME ``api_messages`` is idempotent (no double-write, no history
    corruption). A TRANSIENT chat failure (connection reset / 429 / 5xx that
    survived the client's own fast retries) is therefore retried at the turn level
    with longer backoff — ``policy_turn_retries`` extra attempts — so a multi-minute
    relay outage doesn't abort an expensive multi-hour episode. Only a PERMANENT
    error (malformed 4xx) or an exhausted budget records ``(policy error: ...)`` and
    finishes the episode via ``env._finish(reason="policy_error")``.
    """
    obs, _reset_info = env.reset(task)
    # Reset obs is always an event prompt ({"question": ...}) -> user turn. The
    # system + first event prompt are identical across both histories.
    first_user = {"role": "user", "content": render_obs_for_teacher(obs)}
    api_messages: list[dict] = [{"role": "system", "content": system_prompt}, dict(first_user)]
    record_messages: list[dict] = [{"role": "system", "content": system_prompt}, dict(first_user)]

    final_reward = 0.0
    final_info: dict = {}
    turn = 0

    try:
        while turn < max_assistant_turns:
            turn += 1
            try:
                # Inner: the client's own fast retries (short backoff). Outer
                # (call_with_retry): longer backoff for a sustained outage; only
                # transient errors are retried, permanent 4xx re-raises immediately.
                resp = call_with_retry(
                    lambda: policy.chat(api_messages, list(tools_schema)),
                    retries=policy_turn_retries,
                    backoff_base=policy_turn_backoff_base,
                    backoff_cap=policy_turn_backoff_cap,
                    logger=logger,
                    label=f"conv={task.get('conversation_id','?')} turn={turn}",
                )
            except Exception as e:  # noqa: BLE001
                # Permanent error, or transient budget exhausted. Log at the episode
                # level (previously this only landed in the stored trajectory, so a
                # relay drop was invisible in the run log) then abort cleanly.
                logger.warning(
                    "conv=%s: episode aborted after policy error at turn %d/%d: %s: %s",
                    task.get("conversation_id", "?"), turn, max_assistant_turns,
                    type(e).__name__, e,
                )
                # Record the failure as a final assistant turn (record history is
                # the stored one) so the trajectory stays well-formed, then abort.
                record_messages.append(
                    {"role": "assistant", "content": f"(policy error: {type(e).__name__}: {e})"}
                )
                _, final_reward, _, final_info = env._finish(reason="policy_error")  # noqa: SLF001
                break

            calls = normalized_tool_calls(resp)

            # Assistant turn in BOTH histories (structured for api, flat for record).
            api_messages.append(api_assistant_message(resp, calls))
            rec_assistant = record_assistant_message(resp, calls)
            record_messages.append(rec_assistant)

            # Drive the env from the RECORD flat text (never the raw structured
            # resp) so reward matches exactly what a Qwen policy would decode.
            actions = parse_qwen_tool_calls(rec_assistant["content"])
            obs, reward, done, info = env.step(actions)

            # Answer EVERY api tool_call before the next request (OpenAI-strict):
            # real outputs by index, else a synthetic ack. Done even on `done` so
            # the api history stays valid (harmless; not sent again after break).
            outputs_by_index = _split_tool_outputs(obs)
            api_messages.extend(api_tool_messages(calls, outputs_by_index))

            if done:
                final_reward = float(reward)
                final_info = info or {}
                break

            # Env feedback for the record history: tool text (in-event) or user
            # event prompt (boundary). On an event boundary the api side ALSO needs
            # the new user prompt (its tool answers were just appended above).
            if _obs_is_event_boundary(obs):
                api_messages.append({"role": "user", "content": render_obs_for_teacher(obs)})
            record_messages.append(_record_tool_or_user_message(obs))

            # Trim ONLY the api history (bounds per-request body size and drops the
            # just-finished event's acks). record_messages is NEVER trimmed: it is
            # the STORED trajectory and must keep the FULL episode (all events), like
            # sft/rollout. The env is driven per-turn from rec_assistant["content"]
            # (this turn only), so leaving record untrimmed does not affect stepping.
            api_messages = trim_to_recent_events(api_messages, _CURRENT_EVENT_ROUNDS)
        else:
            _, final_reward, _, final_info = env._finish(reason="turn_cap")  # noqa: SLF001
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass

    # The STORED trajectory carries the record (Qwen-format) history — train/
    # inference consistent, no ids, no acks. api_messages is discarded.
    step = Step(
        chat_completions=record_messages,
        reward=final_reward,
        done=True,
        metadata=dict(final_info),
    )
    return Trajectory(
        uid=uid or str(uuid.uuid4()),
        steps=[step],
        reward=final_reward,
        task=task,
        metadata={
            "task_id": task.get("conversation_id", ""),
            "data_source": task.get("data_source", ""),
            "num_assistant_turns": turn,
            **{
                k: v
                for k, v in (final_info or {}).items()
                if isinstance(v, (int, float, bool, str))
            },
        },
    )


async def run_eval_episode_async(
    task: dict[str, Any],
    policy: TeacherClient,
    env_factory,
    *,
    tools_schema: Sequence[dict],
    system_prompt: str,
    max_assistant_turns: int,
    uid: str | None = None,
    sem: asyncio.Semaphore | None = None,
    policy_turn_retries: int = 5,
    policy_turn_backoff_base: float = 5.0,
    policy_turn_backoff_cap: float = 60.0,
) -> Trajectory:
    """Async wrapper: run the synchronous episode in a worker thread.

    ``env_factory`` is a zero-arg callable returning a fresh env (env state is
    non-reentrant; one per rollout). Caller must have configured Mem0Factory
    beforehand. ``sem`` bounds concurrency (``--parallel``). The ``policy_turn_*``
    knobs are forwarded to ``run_eval_episode`` (transient-outage turn retry).
    """

    async def _go() -> Trajectory:
        env = env_factory()
        return await asyncio.to_thread(
            run_eval_episode,
            task,
            policy,
            env,
            tools_schema=tools_schema,
            system_prompt=system_prompt,
            max_assistant_turns=max_assistant_turns,
            uid=uid,
            policy_turn_retries=policy_turn_retries,
            policy_turn_backoff_base=policy_turn_backoff_base,
            policy_turn_backoff_cap=policy_turn_backoff_cap,
        )

    if sem is None:
        return await _go()
    async with sem:
        return await _go()
