"""``MemoryAgentWorkflow`` — RL4Memory's agent as an rllm-main ``Workflow``.

This replaces the old ``MemoryAgent(ToolAgent)`` + ``AgentExecutionEngine`` path,
which is gone on rllm main. The workflow owns the rollout loop: it drives the
reused ``AgenticMemoryEnv`` directly (``reset`` / ``step``), calls the rollout
engine per model turn, and builds ``Step`` objects that carry ``model_output``
(the R-4 contract — steps without it are silently dropped by
``transform.py:293-296``).

Design pins (see ``migration_to_rllm_main.md`` and ``p0_p1_impl_plan.md``):

- **run() returns None + self.commit(...)** → the framework runs
  ``postprocess_episode`` (``workflow.py:96``), which calls our
  ``compute_trajectory_reward`` / ``assign_episode_correctness`` /
  ``collect_metrics`` overrides. We DON'T return an Episode (that would bypass the
  hooks). Every terminal path guarantees ``trajectory.reward is not None`` (R-5) —
  broadcast-mode advantage asserts it (``advantage.py``).

- **R-4**: every committed Step is ``Step.from_model_output(output, messages=...)``
  so ``model_output`` (with real ``prompt_ids``) survives the transform.

- **text, not content**: the action parser and the running message window consume
  ``ModelOutput.text`` (raw decoded completion). ``content`` is post-parse: the
  engine-side ``QwenChatTemplateParser.parse_completion`` strips ``<tool_call>``
  blocks out of it (``chat_template_parser.py:564-568``) and empties it entirely
  on an unclosed ``<think>`` — consuming ``content`` silently degrades every
  action to the ``__raw_text__`` fallback on the real engine (found 2026-07-16;
  local fake engines must mirror the stripping, see ``tests/test_memory_workflow``).

- **R-5**: QA sub-sampling determinism. Before ``env.reset`` we stamp the SAME
  field names the old ``resample_patch`` used (``_rl_resample_key`` = global_step,
  ``_rl_validate`` = val flag) onto the task dict, so ``MemoryEnv._sample_qa``
  (``memory_env.py:235,246-250``) draws an identical QA subset across the n GRPO
  siblings of one prompt (same conversation_id + same step) and a fresh subset
  each step. global_step is read from the cross-episode ``Store`` (the backend
  writes it there per batch — the P1d backend plumb; until that exists it falls
  back to 0, which is harmless for single-step local tests).

- **R-9**: prompt-length overflow. ``VerlEngine`` raises
  ``TerminationEvent(MAX_PROMPT_LENGTH_EXCEEDED)`` from inside
  ``get_model_response`` (``verl_engine.py:74-75``); we let it propagate so the
  framework postprocesses the partial trajectory (truncation semantics), matching
  the old stack's "the offending event blows the budget → truncate" behavior.

- **R-14**: the env is a live object held as ``self.env`` (thread-safe per
  ``run_in_executor`` pool). mem0 cleanup is the workflow's own ``finally``
  responsibility; the env also self-cleans in ``_finish`` /
  ``_on_episode_end`` (``memory_env.py:492,513``), so this is belt-and-suspenders
  for the abandoned-before-finish path.

Row-form note (R-6): this is the **message-level** variant (default). Per-event
context trimming makes each event's prompt NOT a token-prefix of the previous →
the transform breaks the row at each event boundary → approximately one training
row per LLM call within today's ``pack_events=false`` semantics. The token-driven
exact-EventRow variant is a Phase-1 escape hatch, not built here.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from .._shim import (
    Step,
    TerminationEvent,
    TerminationReason,
    Trajectory,
    Workflow,
)
from .parsing import parse_tool_calls
from .trimming import CURRENT_EVENT_ROUNDS, trim_messages_to_recent_rounds

# Arm the engine-side Qwen parser fix at import time (R-3): this module is
# imported inside the VerlTaskRunner Ray actor (it is the workflow_class), which
# is the only process where the KeyError can be reached. No-op when rllm absent.
from ..trainer import parser_fix as _parser_fix

_parser_fix.apply()

# Register custom advantage estimators at import time too (M5, gap-audit): the
# estimator registry is queried inside the SAME TaskRunner actor
# (advantage.py:219 via unified_trainer.py:534), and a module-level registry does
# not cross processes — the entry's driver-side call alone would be invisible
# here. Same placement rationale as parser_fix above. No-op when rllm absent.
from ..trainer import estimators as _estimators

_estimators.register_estimators()

logger = logging.getLogger(__name__)

# Store/task-field protocol constants live in the side-effect-free ``keys`` leaf
# module (backend_ext imports them WITHOUT pulling this module's parser_fix /
# estimator-registration side effects); re-exported here so existing
# ``from ...memory_workflow import STORE_GLOBAL_STEP_KEY`` imports keep working.
from .keys import (  # noqa: E402 — deliberately after the side-effect block
    RESAMPLE_KEY_FIELD,
    STORE_GLOBAL_STEP_KEY,
    VALIDATE_FIELD,
    VALIDATE_STEP_FIELD,
)

# Judge/QA + reward-composition scalars + agentic behavior counters surfaced to
# batch/* (and re-emitted as val/{source}/* at validation). The env already
# flattens every int/float onto the terminal step's info
# (agentic_memory_env._new_agentic_stats / reward metadata → memory_env._finish),
# so this is a pure whitelist — adding a key here is the last hop to SwanLab.
# All keys are monitoring-only (never spec_hash). Aggregation is np.mean over
# the episodes that REPORT the key (unified_trainer batch/{key}), so keys that
# can be undefined must be omitted at the source, not emitted as 0
# (precedent: agentic_final_memory_count).
#
# Original counter set was byte-identical to the old judge_metrics_patch
# (judge_metrics_patch.py:66,76-96); extended 2026-07-19 (SwanLab gap-audit):
# avg_A_strict (the actual reward anchor under use_judge_outcome — watch it
# diverge from avg_A for the "answer few, answer early, truncate" hack),
# QA coverage denominators, abstain/empty prediction counts, reward-component
# split, reward-crash flag, and the invalid-action / stall-guard / tool-error /
# empty-search counters.
JUDGE_METRIC_KEYS = (
    "avg_f1",
    "avg_A",
    "avg_A_strict",
    "avg_em",
    "num_judged",
    "num_answered",
    "num_questions",
    "num_scored",
    "num_excluded",
    "num_pred_unknown",
    "num_pred_empty",
)
REWARD_METRIC_KEYS = (
    "format_bonus",
    "heuristic_bonus",
    "reward_error_flag",
)
AGENTIC_METRIC_KEYS = (
    "agentic_ingest_write_tool_calls",
    "agentic_ingest_create_memory_tool_calls",
    "agentic_ingest_update_memory_tool_calls",
    "agentic_ingest_delete_memory_tool_calls",
    "agentic_ingest_retrieval_tool_calls",
    "agentic_query_retrieval_tool_calls",
    "agentic_query_answer_tool_calls",
    "agentic_ingest_write_without_observed_retrieval_turns",
    "agentic_query_answer_without_observed_retrieval_turns",
    "agentic_search_budget_blocked_calls",
    "agentic_event_disallowed_tool_calls",
    "agentic_final_memory_count",
    "agentic_ingest_events_with_observed_retrieval",
    "agentic_query_events_with_observed_retrieval",
    "agentic_finish_bundled_turns",
    # Dropped 2026-07-27 (dead-metric audit): agentic_read_recent_dialogue_calls
    # (tool absent from every version's policy set — include_read_recent_dialogue
    # defaults False) and agentic_event_output_budget_trips (v2_2 ships
    # max_event_output_tokens=0 → guard short-circuits). Both counters still
    # exist in _new_agentic_stats; re-add the key here if the mechanism is
    # ever re-enabled.
    "agentic_invalid_action_steps",
    "agentic_forced_advance_invalid",
    "agentic_forced_advance_duplicate_search",
    "agentic_event_timeouts",
    "agentic_tool_error_calls",
    "agentic_tool_backend_errors",
    "agentic_empty_search_calls",
    "agentic_search_hits_total",
    # Rollout latency segmentation (policy_gen / answerer / judge / search):
    # per-episode wall-clock ms sums + call counts. Pre-seeded to 0 in
    # _new_agentic_stats, so always defined — 0 is a real "no calls of this
    # kind" reading, not an undefined-key placeholder.
    "rl4mem_latency_policy_gen_sum_ms",
    "rl4mem_latency_policy_gen_n",
    "rl4mem_latency_answerer_sum_ms",
    "rl4mem_latency_answerer_n",
    "rl4mem_latency_judge_sum_ms",
    "rl4mem_latency_judge_n",
    "rl4mem_latency_search_sum_ms",
    "rl4mem_latency_search_n",
    "rl4mem_latency_mem0_write_sum_ms",
    "rl4mem_latency_mem0_write_n",
    "rl4mem_latency_search_embed_sum_ms",
    "rl4mem_latency_search_embed_n",
    "rl4mem_latency_mem0w_embed_sum_ms",
    "rl4mem_latency_mem0w_embed_n",
    "rl4mem_latency_mem0w_store_sum_ms",
    "rl4mem_latency_mem0w_store_n",
    "rl4mem_latency_mem0w_entity_sum_ms",
    "rl4mem_latency_mem0w_entity_n",
    "rl4mem_latency_episode_wall_sum_ms",
    "rl4mem_latency_episode_wall_n",
)
# Per-step credit-attribution counters.  These are emitted only when one of the
# attribution switches is enabled (see ``collect_metrics``); keeping them in the
# whitelist makes the terminal scalar path reach batch/*/SwanLab.
CREDIT_STEP_METRIC_KEYS = (
    "credit_step_n_questions",
    "credit_step_n_answer_correct",
    "credit_step_n_answer_wrong",
    "credit_step_n_reanswer_correct",
    "credit_step_n_answer_unmeasured",
    "credit_step_n_query_masked_r0",
    "credit_step_n_query_masked_none",
    "credit_step_phase_ingest",
    "credit_step_phase_query",
)
EPISODE_METRIC_KEYS = JUDGE_METRIC_KEYS + REWARD_METRIC_KEYS + AGENTIC_METRIC_KEYS + CREDIT_STEP_METRIC_KEYS

# Sentinel returned by _query_reanswer_gated_reward to signal "mask this query
# event" (drop it from the group, no gradient), distinct from a real reward value
# or None ("use the judge verdict verbatim"). Identity-compared, so it never
# collides with a float.
_QUERY_MASK = object()

# ---- RL-side truncation-probe lazy build (gap-audit L1) ---------------------
# A live TruncationProbe holds a tokenizer + chat parser and cannot be pickled
# to a Ray rollout actor, so the RL entry threads a SCALAR config and each
# worker process builds the probe once, on first use (port of the old
# MemoryAgent._get_or_build_truncation_probe, memory_agent.py:39-84 — copied,
# not imported: that module arms legacy monkeypatches at import).
_PROBE_CACHE: dict[tuple, Any] = {}
_PROBE_CACHE_LOCK = threading.Lock()


def _build_truncation_probe(config: dict) -> Any:
    """Actually construct a TruncationProbe from scalar config (imports
    transformers/rllm — box-only; split out so local tests can monkeypatch it)."""
    from transformers import AutoTokenizer  # type: ignore

    from rllm.parser import ChatTemplateParser  # type: ignore

    from uni_mem.eval.truncation_probe import TruncationProbe

    tokenizer = AutoTokenizer.from_pretrained(config["tokenizer_path"])
    return TruncationProbe(
        output_dir=config["output_dir"],
        max_prompt_length=int(config["max_prompt_length"]),
        tokenizer=tokenizer,
        chat_parser=ChatTemplateParser.get_parser(
            tokenizer, disable_thinking=bool(config.get("disable_thinking", False))
        ),
        per_step_dump_cap=int(config.get("per_step_dump_cap", 20)),
    )


def _get_or_build_truncation_probe(config: dict | None) -> Any:
    """Process-level cached probe build. A failed build caches None too — a
    persistent failure (bad tokenizer path etc.) must not retry every step."""
    if not config:
        return None
    key = (
        str(config.get("output_dir")),
        int(config.get("max_prompt_length", 0)),
        str(config.get("tokenizer_path")),
        bool(config.get("disable_thinking", False)),
        int(config.get("per_step_dump_cap", 20)),
    )
    with _PROBE_CACHE_LOCK:
        if key in _PROBE_CACHE:
            return _PROBE_CACHE[key]
    try:
        probe = _build_truncation_probe(config)
    except Exception:  # noqa: BLE001 — diagnostics must never break rollout
        logger.warning("truncation probe build failed; disabling for this process", exc_info=True)
        probe = None
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE.setdefault(key, probe)
        return _PROBE_CACHE[key]

_QWEN_TOOL_PROMPT_TEMPLATE = """

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools_schema}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""


def build_system_message(system_prompt: str, tools_schema: list[dict]) -> dict:
    """Compose the system message the old ``ToolAgent`` produced:
    ``system_prompt + get_tool_prompt(json.dumps(tools_json, indent=2))``.

    Mirrors ``QwenToolParser.get_tool_prompt`` (``rllm/parser/tool_parser.py:252``)
    byte-for-byte so the rendered prompt matches the frozen harness. Built here
    (rllm-free) rather than via ``MultiTool`` so it works in local tests.
    """
    tools_block = _QWEN_TOOL_PROMPT_TEMPLATE.format(
        tools_schema=json.dumps(tools_schema, indent=2)
    ).rstrip()
    return {"role": "system", "content": system_prompt + tools_block}


def observation_to_messages(obs: Any) -> list[dict]:
    """Turn an env observation into chat messages.

    Same mapping as ``ToolAgent._format_observation_as_messages``
    (``reference_packages/rllm-0.3.0-pre/rllm/agents/tool_agent.py:63-84``):
    ``{"question": ...}`` → one user message; ``{"tool_outputs": {...}}`` → one
    tool message per output; bare str/other → user message.
    """
    messages: list[dict] = []
    if isinstance(obs, dict):
        if "question" in obs:
            messages.append({"role": "user", "content": obs["question"]})
        elif "tool_outputs" in obs:
            for tool_call_id, tool_output_str in obs["tool_outputs"].items():
                messages.append(
                    {"role": "tool", "content": tool_output_str, "tool_call_id": tool_call_id}
                )
    elif isinstance(obs, str):
        messages.append({"role": "user", "content": obs})
    elif obs:
        messages.append({"role": "user", "content": str(obs)})
    return messages


class MemoryAgentWorkflow(Workflow):
    """rllm ``Workflow`` driving ``AgenticMemoryEnv`` with per-event trimming.

    Construction: the entry passes ``build_harness(mode="rl")`` outputs as
    ``workflow_args`` (``system_prompt`` / ``tools_schema`` / ``env_args``), which
    the pool splats into every instance (``unified_workflow_engine.py:110-115``).
    The env is built once per instance and ``reset(task)``-ed per episode (chunking
    happens in ``reset``, ``agentic_memory_env.py:509-514``), matching the pool
    model.
    """

    def __init__(
        self,
        *,
        system_prompt: str,
        tools_schema: list[dict],
        env_args: dict,
        env_class: Any = None,
        max_steps: int = 128,
        base_qa_seed: int | None = None,
        gen_kwargs: dict | None = None,
        truncation_probe: Any = None,
        truncation_probe_config: dict | None = None,
        max_consecutive_length: int = 3,
        commit_mode: str = "episode",
        reanswer_localize: bool = False,
        query_reanswer_gate: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._system_prompt = system_prompt
        self._tools_schema = tools_schema
        self._system_message = build_system_message(system_prompt, tools_schema)
        self._max_steps = int(max_steps)
        # R-6: per-event trimming window. NOT a constructor knob on purpose —
        # k=1 is what the "every event breaks a row" packing regime relies on;
        # widening it would silently shift the row-break regime (the M7
        # merge-ratio monitor's failure mode). Change CURRENT_EVENT_ROUNDS
        # deliberately or not at all.
        self._event_rounds = int(CURRENT_EVENT_ROUNDS)
        self._base_qa_seed = base_qa_seed
        self._gen_kwargs = dict(gen_kwargs or {})
        # H4 (old-stack alignment): a SINGLE length-cut model turn does not kill
        # the episode — the truncated text still goes through env.step (a failed
        # parse walks the env's invalid-action guards, exactly the old
        # AgentExecutionEngine behavior). Only this many CONSECUTIVE length cuts
        # terminate with MAX_RESPONSE_LENGTH_EXCEEDED (runaway-generation brake).
        self._max_consecutive_length = max(1, int(max_consecutive_length))
        # M11 (E3 producer): how the episode is committed for training.
        # "episode"   → ONE trajectory named "episode" (broadcast tier, default).
        # "per_event" → one NAMED trajectory per env event ("i0"/"q3", the credit
        #   event keys) carrying that event's reward — the task_id:name grouping
        #   then forms per-event GRPO groups across siblings with no hook change.
        # "per_event_judge" → per_event with judge-verdict attribution rewards
        #   (query=per_qa_A, ingest=Σ routed per_qa_A via evidence chunks; see
        #   _judge_event_rewards). Requires use_judge_outcome (entry guards it).
        if commit_mode not in ("episode", "per_event", "per_event_judge"):
            raise ValueError(
                f"commit_mode={commit_mode!r} not in ('episode', 'per_event', 'per_event_judge')"
            )
        self._commit_mode = commit_mode
        # Answer-wrong localization (OFF by default). When on AND commit_mode is
        # per_event_judge, an A=0 QA whose re-answer over the evidence-indexed
        # memory set got it right (+1.0) attributes the QUIET credit to the ingest
        # chunk(s) owning its evidence: the write side was fine, the retrieval side
        # missed it. Mirrors the env knob of the same name; the env computes the
        # re-answer verdict (per_qa_reanswer), this consumes it.
        self._reanswer_localize = bool(reanswer_localize)
        # Query-side re-answer gating (OFF by default, dual-stage evnext). When ON,
        # the query branch of _judge_event_rewards gates a wrong-answer QA's reward
        # off the re-answer verdict: 1 → query reward 0 (memory exists, retrieval
        # missed); 0/None → query event masked (memory absent / unmeasured). Shares
        # the re-answer signal with _reanswer_localize but consumes it on the query
        # side. Either flag ON lets the env compute the re-answer verdict.
        self._query_reanswer_gate = bool(query_reanswer_gate)
        # Per-episode count of routed wrong-answer QAs whose re-answer went
        # unmeasured (infra failure / no gold), so the caller can surface how often
        # the localization signal was unavailable rather than silently 0. Reset on
        # each episode; only set when the switch is on AND a QA was dropped.
        self._last_reanswer_unmeasured = 0
        # Opt-in live PROMPT_TRUNCATION probe (eval passes a live TruncationProbe;
        # training passes None → every probe call below is a no-op). Mirrors the old
        # MemoryAgent's eval-only probe (memory_agent.py:128,170-181): it measures the
        # prompt one turn BEFORE the engine would reject it, so the offending event's
        # messages are dumped the instant the budget is blown, not after the run. Eval
        # drives the workflow in-process (not a Ray actor), so a live probe holding a
        # tokenizer + chat parser needs no pickling.
        # L1 (gap-audit): the RL path instead threads a SCALAR
        # ``truncation_probe_config`` (live probes don't pickle to Ray actors);
        # the probe is lazily built per worker process on first use, with a
        # process-level cache. Live probe wins when both are given.
        self._probe = truncation_probe
        self._probe_config = dict(truncation_probe_config) if truncation_probe_config else None
        self._probe_resolved = truncation_probe is not None

        # Build the (reused) env once; reset(task) re-chunks per episode. Import
        # lazily so importing this module stays rllm/torch-free for local tests
        # that inject a fake env_class.
        if env_class is None:
            from uni_mem.environments.agentic_memory_env import AgenticMemoryEnv

            env_class = AgenticMemoryEnv
        self._env_class = env_class
        # Placeholder task so from_dict can construct; real task arrives at reset.
        seed_args = {**env_args, "conversation": [], "qa_pairs": [], "conversation_id": "_pool_init"}
        self.env = env_class.from_dict(seed_args)
        # Per-episode trajectory (rebuilt in reset).
        self._traj = Trajectory()
        self._terminal_meta_fallback: dict = {}
        self._terminal_reward_fallback: float | None = None

    # ------------------------------------------------------------------ reset

    def reset(self, task: dict | None = None, uid: str | None = None) -> None:
        # Deliberately does NOT call super().reset(): rllm-main's base reset
        # attr-discovers BaseEnv attributes and calls ``env.reset(task=task)``
        # SYNCHRONOUSLY on the caller's thread with the raw (unstamped) task
        # (workflow.py:280-286) — blocking mem0/qdrant HTTP on the engine's
        # event loop AND duplicating the one true env reset that run() performs
        # (stamped task, off-loaded via run_in_executor — H5). Found by
        # test_env_calls_run_on_a_real_executor on the A800 (2026-07-18): the
        # local shim's base reset never touched the env, so the double reset
        # only existed on the real stack. We latch exactly what the base would
        # latch (uid / task / completed list; this workflow has no BaseAgent
        # attrs) and keep run() as the single env.reset point.
        self.uid = uid
        self.task = task
        self._completed_trajectories = []
        self._last_reanswer_unmeasured = 0
        self._terminal_meta_fallback = {}
        self._terminal_reward_fallback = None
        # Name is stamped at commit time — commit(name=...) overwrites
        # trajectory.name either way, so it is the single naming point.
        self._traj = Trajectory()

    # -------------------------------------------------------------------- run

    async def run(self, task: dict, uid: str, **kwargs) -> None:
        """Drive one episode; commit the trajectory; return None → framework
        postprocesses (reward/correctness/metrics hooks fire)."""
        stamped = self._stamp_qa_fields(dict(task), kwargs)
        # Re-latch the STAMPED copy: postprocess_episode publishes
        # ``episode.task = self.task`` (rllm workflow.py:228), and downstream
        # consumers key off the stamps — the H8 grouping gate reads
        # VALIDATE_FIELD off episode.task to tell a validation batch (n_val=1
        # per task BY PROTOCOL) apart from real task_id fragmentation. The
        # reset-time latch holds the raw un-stamped dict, so without this line
        # the stamp never reaches the episode (landed on-box 2026-07-19:
        # val_before_train crashed the rollout.n gate even after the gate
        # learned to honor the stamp). Runs before the first await → every
        # episode, including error-terminated ones, carries it.
        self.task = stamped
        run_id_for_cleanup: str | None = None
        try:
            # H5: env.reset/env.step do blocking HTTP (mem0 writes, embedding,
            # answerer synthesis) — run them in the executor thread pool so one
            # rollout's env work doesn't stall the other n_parallel_tasks-1
            # rollouts sharing this event loop (the old engine off-loaded env.step
            # the same way, rllm-0.3.0-pre agent_execution_engine.py:270).
            obs, info = await self.run_in_executor(self.env.reset, task=stamped)
            run_id_for_cleanup = info.get("run_id") if isinstance(info, dict) else None
            conversation_id = stamped.get("conversation_id")
            # Latest env info (reset info, then each step's info) — feeds the
            # truncation probe's event_type/event/phase/global_step fields.
            latest_info: dict = info if isinstance(info, dict) else {}
            messages = [self._system_message] + observation_to_messages(obs)
            consecutive_length_cuts = 0

            for _ in range(self._max_steps):
                # Live PROMPT_TRUNCATION probe (eval-only; None → no-op). Measure
                # THIS prompt one turn before the engine's own max_prompt_length
                # check would reject it, mirroring MemoryAgent.update_from_env.
                self._probe_prompt(messages, run_id_for_cleanup, conversation_id, latest_info)
                # One model turn. get_model_response may raise
                # TerminationEvent(MAX_PROMPT_LENGTH_EXCEEDED) (R-9) — let it
                # propagate to run_with_termination_handling.
                _gen_start = time.monotonic()
                output = await self.rollout_engine.get_model_response(
                    messages, application_id=uid, **self._gen_kwargs
                )
                _gen_elapsed = time.monotonic() - _gen_start
                # Fold the policy-gen latency into the env's per-step budget —
                # step() flushes it into the episode _agentic_stats. Guarded: the
                # env may be absent (failed reset) and never raises.
                _lat_env = getattr(self, "env", None)
                if _lat_env is not None and hasattr(_lat_env, "_note_latency"):
                    try:
                        _lat_env._note_latency("policy_gen", _gen_elapsed)
                    except Exception:
                        pass
                # R-4: Step must carry model_output (with prompt_ids) or the
                # transform drops it. from_model_output guarantees that and appends
                # the assistant message to chat_completions.
                step = Step.from_model_output(output, messages=list(messages))
                self._traj.steps.append(step)

                # Consume the RAW completion (`text`), never the parsed `content`:
                # on the real VerlEngine, QwenChatTemplateParser.parse_completion
                # strips <tool_call> blocks out of `content` into `tool_calls`
                # (chat_template_parser.py:564-568) and empties `content` entirely
                # on an unclosed <think> — parsing `content` would send every
                # action to the __raw_text__ fallback (zero writes, reward ~0).
                # `text` is the verbatim decoded completion (verl_engine.py:139),
                # the same surface the old stack parsed and refilled
                # (rllm-0.3.0-pre agent_execution_engine.py:249, tool_agent.py:125).
                completion_text = output.text if output.text is not None else (output.content or "")

                # Append the assistant turn to the running window before parsing so
                # the next prompt reflects what the model just said.
                messages.append({"role": "assistant", "content": completion_text})
                # L2 (gap-audit): unify the step SNAPSHOT with the window —
                # from_model_output wrote the PARSED content (<tool_call> stripped,
                # empty on unclosed <think>) as the snapshot's assistant tail, while
                # the next step's snapshot carries this same turn as RAW text from
                # the window. trajectory_dump fingerprints content by exact string
                # equality, so parsed≠raw degraded its overlap stitching into
                # parsed+raw duplicates and made the terminal turn's <tool_call>
                # unrecoverable. Training is unaffected: the unified transform reads
                # only model_output.prompt_ids/completion_ids, never chat_completions.
                snap = step.chat_completions
                if snap and snap[-1].get("role") == "assistant":
                    snap[-1]["content"] = completion_text

                action = parse_tool_calls(completion_text)
                next_obs, reward, done, step_info = await self.run_in_executor(
                    self.env.step, action
                )

                # Attach env feedback to the step just taken (R-5: keep reward on
                # the step so trajectory reward is always resolvable/non-None).
                step.reward = float(reward)
                step.done = bool(done)
                step.info = dict(step_info) if isinstance(step_info, dict) else {}
                if isinstance(step_info, dict):
                    latest_info = step_info
                    if step_info.get("run_id"):
                        run_id_for_cleanup = step_info["run_id"]

                if done:
                    raise TerminationEvent(TerminationReason.ENV_DONE)

                # H4 (old-stack alignment): a single length-cut turn continues —
                # its truncated text already went through env.step above (parse
                # failure walks the env's invalid-action guards, as on the old
                # stack). Only CONSECUTIVE cuts terminate: a length-cut loop
                # (base-model runaway / tool-call escape chain) burns
                # budget without progress, so brake after N in a row.
                if getattr(output, "finish_reason", None) == "length":
                    consecutive_length_cuts += 1
                    if consecutive_length_cuts >= self._max_consecutive_length:
                        raise TerminationEvent(TerminationReason.MAX_RESPONSE_LENGTH_EXCEEDED)
                else:
                    consecutive_length_cuts = 0

                # Advance the window with the env's next observation, then TRIM to
                # the current event round (R-6): drops earlier event text so the
                # next prompt is not a token-prefix of the previous → transform
                # breaks the row at the event boundary.
                messages = messages + observation_to_messages(next_obs)
                messages = trim_messages_to_recent_rounds(messages, self._event_rounds)

            # Ran out of steps without env-done: truncation.
            raise TerminationEvent(TerminationReason.MAX_TURNS_EXCEEDED)

        finally:
            # Commit the (possibly partial) trajectory for training. The framework
            # then runs postprocess_episode on the collected trajectories.
            if self._traj.steps:
                if self._commit_mode in ("per_event", "per_event_judge"):
                    self._commit_per_event()
                else:
                    self.commit(trajectory=self._traj, name="episode")
            # Belt-and-suspenders mem0 cleanup (env self-cleans in _finish; this
            # covers the abandoned-before-finish path). Never raise from cleanup.
            self._safe_cleanup(run_id_for_cleanup)

    # ------------------------------------------------- per-event commit (M11/E3)

    def _commit_per_event(self) -> None:
        """Commit one NAMED trajectory per env event (E3 per-event GRPO tier).

        Steps are contiguous per event; split the episode's step list on the env's
        ``event_type``/``event_index`` step tags (``agentic_memory_env.py:679-680``)
        into ``make_event_key`` names ("i0"/"q3"). Each event trajectory carries
        its OWN reward (set here, so ``compute_trajectory_reward`` must not
        clobber it). Reward per mode:

        * ``per_event``: query → the terminal metadata's ``per_qa_f1[index]``
          (0.0 when unanswered/missing), ingest → the episode reward as a
          placeholder — byte-mirroring ``PerEventGRPO._event_reward``
          (``strategies.py:79-87``) so grouping-level GRPO reproduces that
          strategy's math.
        * ``per_event_judge``: judge-verdict attribution (query=per_qa_A,
          ingest=Σ routed per_qa_A) — see ``_judge_event_rewards``. Events with
          no entry in the returned map are NOT committed (unmeasured ≠ 0).
        """
        from uni_mem.rl.credit.context import make_event_key

        steps = self._traj.steps
        terminal = steps[-1]
        meta = terminal.info.get("metadata") if isinstance(terminal.info, dict) else None
        meta = dict(meta or {})
        episode_reward = float(terminal.reward if terminal.reward is not None else 0.0)

        segments: dict[str, list] = {}
        for step in steps:
            info = step.info if isinstance(step.info, dict) else {}
            key = make_event_key(
                str(info.get("event_type", "ingest")), int(info.get("event_index", 0) or 0)
            )
            # keyed (not contiguity-based) accumulation: events are monotonic in
            # this env, but a recurring key must never yield two same-named
            # trajectories in one episode (grouping counts per task_id:name).
            segments.setdefault(key, []).append(step)

        if self._commit_mode == "per_event_judge":
            rewards = self._judge_event_rewards(segments, meta, episode_reward)
        else:
            per_qa_f1 = list(meta.get("per_qa_f1", []) or [])
            rewards = {}
            for key in segments:
                if key.startswith("q"):
                    index = int(key[1:])
                    rewards[key] = float(per_qa_f1[index]) if index < len(per_qa_f1) else 0.0
                else:
                    rewards[key] = episode_reward

        for key, seg_steps in segments.items():
            if key not in rewards:  # per_event_judge: unmeasured → not committed
                continue
            self.commit(trajectory=Trajectory(reward=rewards[key], steps=seg_steps), name=key)

    def _judge_event_rewards(
        self, segments: dict[str, list], meta: dict, episode_reward: float
    ) -> dict[str, float]:
        """Event rewards for the ``per_event_judge`` commit tier (E3 attribution).

        * query ``q{i}`` → ``per_qa_A[i]`` (graded judge verdict, 1.0/0.0).
          ``A=None`` (excluded category / unreached / judge fail-soft) → NO map
          entry → the event is not committed: "unmeasured ≠ 0", the same
          discipline as ``uni_mem.rl.credit`` (a per-sibling None just
          shrinks that event's GRPO group; a data-side None — e.g. cat=5 —
          removes the group entirely, identically across siblings).
        * ingest ``i{c}`` → sum of ``per_qa_A[q]`` over the QAs whose
          ``per_qa_evidence_chunks[q]`` owns chunk ``c`` (None-A QAs excluded).
          No routable measured QA → 0.0, still committed: evidence is
          data-derived so those groups are reward-constant across siblings and
          the grouping-hook drop (``drop_no_signal_groups``) deletes them
          wholesale. Sum, not mean: the routed-QA set is data-side (identical
          across siblings), so under std-normalized GRPO the two give identical
          advantages — sum is the declared convention.
        * the event owning the episode's TERMINAL step always commits —
          ``collect_metrics`` / ``assign_episode_correctness`` read the env's
          flattened terminal metadata off that trajectory (``memory_env.py:
          498-510``). If it is a query with unmeasured A, it falls back to the
          episode reward (an episode-scalar anchor on the last event — the
          ``per_event_conditional`` last-event pattern).
        """
        per_qa_A = list(meta.get("per_qa_A", []) or [])
        evidence = list(meta.get("per_qa_evidence_chunks", []) or [])
        per_qa_reanswer = list(meta.get("per_qa_reanswer", []) or [])

        def qa_a(i: int):
            v = per_qa_A[i] if 0 <= i < len(per_qa_A) else None
            return None if v is None else float(v)

        def owning(i: int) -> set:
            out: set = set()
            ev = evidence[i] if 0 <= i < len(evidence) else None
            for c in ev or []:
                try:
                    out.add(int(c))
                except (TypeError, ValueError):
                    continue
            return out

        # Answer-wrong localization correction: for an A=0 QA whose re-answer over
        # the evidence-indexed memory set got it right (reanswer=1.0), the write
        # side was not at fault — it is the retrieval side that missed. So that QA
        # contributes +1.0 to its owning ingest chunk(s) instead of 0.0, reversing
        # the "wrong answer ⇒ write fault" default. Only folded in when the switch
        # is ON; otherwise reanswer is ignored and the baseline A-only sum stands.
        #
        # Unmeasured discipline (infra failure / no gold / switch OFF): a wrong-
        # answer QA whose reanswer is None is EXCLUDED from the routed set — it
        # neither adds a write-fault (0) nor a bonus (1), so it is not wrongly
        # penalised against siblings that did measure. It is NOT dropped from the
        # group (the group still commits); we just count it so metrics can see how
        # many QAs went unmeasured.
        def reanswer_bonus(i: int) -> float | None:
            # None => unmeasured => exclude the QA from the routed contribution.
            if not self._reanswer_localize:
                return 0.0  # switch OFF: baseline A-only sum, no correction applied
            if (a := qa_a(i)) is None:
                return None  # unmeasured verdict → excluded upstream anyway
            if a != 0.0:
                return 0.0  # correct answer: no localization correction
            rv = per_qa_reanswer[i] if 0 <= i < len(per_qa_reanswer) else None
            if rv is None:
                return None  # unmeasured → exclude (not a write-fault, not a bonus)
            return 1.0 if rv == 1.0 else 0.0

        # Terminal event = the one owning the episode's last step. segments is
        # insertion-ordered and events are monotonic, but derive it from the
        # step object itself so a tagging hiccup can't misroute the fallback.
        terminal_step = self._traj.steps[-1]
        # Preserve terminal metadata even if the terminal event is later masked.
        # The query event must not receive an optimizer trajectory in that case,
        # but episode-level metrics still need a stable carrier.
        terminal_info = terminal_step.info if isinstance(terminal_step.info, dict) else {}
        self._terminal_meta_fallback = dict(terminal_info)
        self._terminal_reward_fallback = float(
            terminal_step.reward if terminal_step.reward is not None else 0.0
        )
        rewards: dict[str, float] = {}
        n_reanswer_unmeasured = 0
        masked_ingest: set[int] = set()
        if self._reanswer_localize:
            for i, _a in enumerate(per_qa_A):
                if qa_a(i) == 0.0:
                    rv = per_qa_reanswer[i] if i < len(per_qa_reanswer) else None
                    if rv is None:
                        masked_ingest.update(owning(i))
        query_gate_on = self._query_gate_enabled()
        for key in segments:
            if key.startswith("q"):
                idx = int(key[1:])
                a = qa_a(idx)
                if a is not None:
                    if query_gate_on:
                        gate = self._query_reanswer_gated_reward(idx, a, per_qa_reanswer)
                        if gate is _QUERY_MASK:
                            # Mask this query event: re-answer 0 (memory absent) or
                            # None (unmeasured) → the query policy cannot learn this
                            # QA, so it is dropped from the group (no gradient).
                            continue
                        rewards[key] = a if gate is None else gate
                    else:
                        # Baseline: correct→1, wrong→0 (no re-answer gating).
                        rewards[key] = a
                # else: unmeasured → no entry → not committed
            else:
                chunk = int(key[1:])
                if chunk in masked_ingest:
                    continue
                routed = []
                for i in range(len(per_qa_A)):
                    if not (chunk in owning(i)):
                        continue
                    a = qa_a(i)
                    if a is None:
                        continue
                    b = reanswer_bonus(i)
                    if b is None:
                        # Unmeasured re-answer on a routed QA: exclude from the
                        # contribution and count it, so the sibling is not silently
                        # penalised as a write-fault it never got measured for.
                        n_reanswer_unmeasured += 1
                        continue
                    routed.append(a + b)
                rewards[key] = float(sum(routed))
        if n_reanswer_unmeasured:
            self._last_reanswer_unmeasured = n_reanswer_unmeasured
        return rewards

    def _query_gate_enabled(self) -> bool:
        """Whether re-answer verdicts gate query-event rewards in this workflow."""
        return bool(self._reanswer_localize or self._query_reanswer_gate)

    # Query-side re-answer gating: how a wrong-answer QA's query reward is resolved.
    # Sentinel so the caller can distinguish "mask this event" (no entry) from a
    # real reward value.
    def _query_reanswer_gated_reward(self, idx: int, a: float, per_qa_reanswer: list):
        """Resolve the query-event reward for QA ``idx`` under re-answer gating.

        Only reached when a judge verdict exists (``a`` is not None) AND either the
        ingest-side (``reanswer_localize``) or the query-side (``query_reanswer_gate``)
        gate is ON. For a CORRECT answer (a == 1.0) the reward is unchanged (1.0 —
        callers treat ``None`` from this as "no change, use a"). For a WRONG answer
        (a == 0.0) the re-answer verdict decides:

        * re-answer 1.0 → the memory exists in the store but the agent's retrieval
          missed it. The query loop is at fault and should still learn from this, so
          the query reward is 0.0 (kept in the group; GRPO turns it into a relative
          negative vs siblings that retrieved correctly).
        * re-answer 0.0 / None → the memory is absent from the store (write fault)
          or could not be measured (infra/gold issue). Either way the query policy
          cannot learn this QA, so it returns ``_QUERY_MASK`` to drop the event.

        Returns a float (override reward), ``None`` (use ``a`` verbatim), or
        ``_QUERY_MASK`` (drop the event).
        """
        if a != 0.0:
            return None  # correct answer → unchanged
        rv = per_qa_reanswer[idx] if 0 <= idx < len(per_qa_reanswer) else None
        if rv == 1.0:
            return 0.0
        return _QUERY_MASK

    # --------------------------------------------------------------- helpers

    def _stamp_qa_fields(self, task: dict, run_kwargs: dict) -> dict:
        """Stamp the R-5 resample fields onto the task before env.reset.

        Validation rollouts (``run_kwargs['is_validation']`` or the engine's
        ``rollout_engine.is_validation``) → ``_rl_validate=True`` (full QA pool, no
        sub-sample). Training → ``_rl_resample_key = global_step`` so siblings of
        one prompt share a subset (seeded by conversation_id + key in the env).
        """
        is_val = bool(run_kwargs.get("is_validation")) or bool(
            getattr(self.rollout_engine, "is_validation", False)
        )
        step = self._current_global_step()
        if is_val:
            task[VALIDATE_FIELD] = True
            task[VALIDATE_STEP_FIELD] = int(step)
        else:
            task[RESAMPLE_KEY_FIELD] = int(step)
        return task

    def _current_global_step(self) -> int:
        """Read the trainer's global_step from the cross-episode Store (backend
        plumb, P1d). Falls back to 0 when no store / key (local tests, pre-plumb)."""
        if self.store is not None:
            try:
                val = self.store.get(STORE_GLOBAL_STEP_KEY, 0)
                return int(val) if val is not None else 0
            except Exception:  # noqa: BLE001 — store hiccup must not break rollout
                return 0
        return 0

    def _safe_cleanup(self, run_id: str | None) -> None:
        if not run_id:
            return
        try:
            from uni_mem.tools.mem0_factory import Mem0Factory

            Mem0Factory.cleanup(run_id)
        except Exception:  # noqa: BLE001 — cleanup must never break the rollout
            logger.debug("mem0 cleanup skipped for run_id=%s", run_id, exc_info=True)

    def _probe_prompt(
        self, messages: list[dict], run_id: str | None, conversation_id: str | None, info: dict
    ) -> None:
        """Feed the current prompt window to the live truncation probe (no-op when
        no probe is wired, i.e. every training rollout). Byte-for-byte the call the
        old ``MemoryAgent.update_from_env`` made (``memory_agent.py:170-181``): same
        keyword contract, same event metadata pulled from the latest env info, so the
        reused ``TruncationProbe`` records identical summary/full-dump artifacts. The
        probe self-guards failures; we still shield the rollout from any surprise."""
        if not self._probe_resolved:
            # L1: RL path — build once per instance from the scalar config
            # (process-level cache dedups across the pooled workflow instances).
            self._probe = _get_or_build_truncation_probe(self._probe_config)
            self._probe_resolved = True
        if self._probe is None:
            return
        try:
            self._probe.check_and_dump(
                messages,
                run_id=run_id,
                conversation_id=conversation_id,
                event_type=info.get("event_type") if isinstance(info, dict) else None,
                event=info.get("event") if isinstance(info, dict) else None,
                step_count=len(self._traj.steps),
                event_step_count=info.get("event_step_count") if isinstance(info, dict) else None,
                phase=info.get("phase", "train") if isinstance(info, dict) else "train",
                global_step=info.get("global_step", -1) if isinstance(info, dict) else -1,
            )
        except Exception:  # noqa: BLE001 — probe must never perturb the rollout
            logger.debug("truncation probe failed", exc_info=True)

    # ---------------------------------------------------- reward/metric hooks

    def compute_trajectory_reward(self, trajectory) -> None:
        """Terminal-outcome reward (NOT the default step-sum).

        Episode mode commits the trajectory reward-less; here we take the last
        step's reward (the env's ``_finish`` puts the episode reward there,
        ``memory_env.py:476-511``) and guarantee non-None (broadcast-mode
        advantage asserts non-None, R-5). Per-event commits (M11) arrive with
        their event reward ALREADY set — never clobber a non-None reward.
        An empty trajectory (no steps) gets 0.0.
        """
        if trajectory.reward is not None:
            return
        if not trajectory.steps:
            trajectory.reward = 0.0
            return
        terminal = trajectory.steps[-1]
        trajectory.reward = float(terminal.reward if terminal.reward is not None else 0.0)

    def assign_episode_correctness(self, episode) -> None:
        """Correctness = judged-correct / answered, NOT reward>0 (F1 is ~always
        positive, which would make every episode 'correct' and trip rejection
        sampling's solve-all filter, R-5)."""
        answered = 0
        avg_a = 0.0
        for traj in episode.trajectories:
            meta = self._terminal_meta(traj)
            answered = max(answered, int(meta.get("num_answered", 0) or 0))
            avg_a = max(avg_a, float(meta.get("avg_A", 0.0) or 0.0))
        fallback = getattr(self, "_terminal_meta_fallback", {})
        if isinstance(fallback, dict):
            answered = max(answered, int(fallback.get("num_answered", 0) or 0))
            avg_a = max(avg_a, float(fallback.get("avg_A", 0.0) or 0.0))
        episode.is_correct = (avg_a > 0.5) or (answered > 0)

    def collect_metrics(self, episode) -> None:
        """Surface J-score/F1 + agentic memory-op diagnostics to ``batch/*``
        (replaces ``judge_metrics_patch``, R-12 + M1). Reads the terminal step's
        flattened scalars (``memory_env.py:509``)."""
        metrics: dict[str, float] = {}
        for traj in episode.trajectories:
            meta = self._terminal_meta(traj)
            has_episode_meta = False
            for key in EPISODE_METRIC_KEYS:
                if key in meta and isinstance(meta[key], (int, float)):
                    metrics[key] = float(meta[key])
                    has_episode_meta = True
            # Credit-step counters are derived from the index-aligned per-QA
            # verdict arrays.  The env normally flattens these onto terminal
            # ``info`` before rollout serialization; deriving here as a fallback
            # also keeps direct workflow/unit-test episodes faithful.  Emit only
            # when attribution is explicitly enabled, preserving baseline
            # metric shape with both switches OFF.
            if self._reanswer_localize or self._query_reanswer_gate:
                credit = self._credit_step_metrics(meta)
                if self._query_reanswer_gate:
                    credit.update(self._credit_step_mask_metrics(meta))
                for key, value in credit.items():
                    metrics[key] = float(value)
                    has_episode_meta = True
            # traj_reward = the EPISODE reward scalar, bound to the trajectory
            # owning the env's flattened terminal metadata and read from its
            # terminal STEP (the same anchor _commit_per_event reads). Under
            # per_event* commits every event trajectory carries its OWN reward,
            # so the old per-traj ``traj.reward`` write was last-write-wins —
            # batch/traj_reward silently became "last event's reward" instead
            # of the episode reward. Episode-tier value is unchanged (single
            # trajectory whose terminal step carries the episode reward).
            if has_episode_meta and traj.steps[-1].reward is not None:
                metrics["traj_reward"] = float(traj.steps[-1].reward)
        # A masked terminal query has no committed trajectory, so recover the
        # episode-level metrics from the workflow-side carrier captured at commit.
        fallback = getattr(self, "_terminal_meta_fallback", {})
        if isinstance(fallback, dict):
            for key in EPISODE_METRIC_KEYS:
                if key not in metrics and isinstance(fallback.get(key), (int, float)):
                    metrics[key] = float(fallback[key])
            if "traj_reward" not in metrics:
                anchor = getattr(self, "_terminal_reward_fallback", None)
                if anchor is not None and fallback:
                    metrics["traj_reward"] = float(anchor)
        episode.metrics = metrics

    @staticmethod
    def _credit_step_metrics(meta: dict) -> dict[str, float]:
        """Return per-step QA attribution counters from terminal metadata.

        ``per_qa_A`` and ``per_qa_reanswer`` are full-length, index-aligned
        arrays (``None`` means unmeasured).  A question is counted once in the
        denominator even when its verdict is ``None``; correctness/error counts
        include only explicit 1/0 verdicts, and re-answer-correct is restricted
        to originally wrong (A=0) questions subsequently fixed (R=1).
        """
        # Rollout terminal info keeps reward metadata nested under ``metadata``;
        # direct workflow tests may place the arrays at the top level.  Accept
        # both shapes without mutating the original info dict.
        nested = meta.get("metadata") if isinstance(meta.get("metadata"), dict) else {}
        a_values = meta.get("per_qa_A")
        if not isinstance(a_values, (list, tuple)) or not a_values:
            a_values = nested.get("per_qa_A")
        if not isinstance(a_values, (list, tuple)) or not a_values:
            a_values = meta.get("per_qa_A_fixed")
        if not isinstance(a_values, (list, tuple)) or not a_values:
            a_values = nested.get("per_qa_A_fixed")
        if not isinstance(a_values, (list, tuple)):
            return {}
        r_values = meta.get("per_qa_reanswer")
        if not isinstance(r_values, (list, tuple)):
            r_values = nested.get("per_qa_reanswer")
        if not isinstance(r_values, (list, tuple)):
            r_values = meta.get("per_qa_reanswer_fixed")
        if not isinstance(r_values, (list, tuple)):
            r_values = nested.get("per_qa_reanswer_fixed")
        if not isinstance(r_values, (list, tuple)):
            r_values = []
        n_questions = len(a_values)
        n_correct = sum(1 for a in a_values if a is not None and float(a) == 1.0)
        n_wrong = sum(1 for a in a_values if a is not None and float(a) == 0.0)
        n_unmeasured = sum(1 for a in a_values if a is None)
        n_reanswer_correct = sum(
            1
            for i, a in enumerate(a_values)
            if a is not None
            and float(a) == 0.0
            and i < len(r_values)
            and r_values[i] is not None
            and float(r_values[i]) == 1.0
        )
        return {
            "credit_step_n_questions": float(n_questions),
            "credit_step_n_answer_correct": float(n_correct),
            "credit_step_n_answer_wrong": float(n_wrong),
            "credit_step_n_reanswer_correct": float(n_reanswer_correct),
            "credit_step_n_answer_unmeasured": float(n_unmeasured),
        }

    @staticmethod
    def _credit_step_mask_metrics(meta: dict) -> dict[str, float]:
        """Count query-gate masks, separating measured R=0 from R=None."""
        nested = meta.get("metadata") if isinstance(meta.get("metadata"), dict) else {}
        a_values = meta.get("per_qa_A")
        if not isinstance(a_values, (list, tuple)) or not a_values:
            a_values = nested.get("per_qa_A")
        r_values = meta.get("per_qa_reanswer")
        if not isinstance(r_values, (list, tuple)):
            r_values = nested.get("per_qa_reanswer")
        if not isinstance(a_values, (list, tuple)):
            return {}
        if not isinstance(r_values, (list, tuple)):
            r_values = []
        masked_r0 = 0
        masked_none = 0
        for i, a in enumerate(a_values):
            if a is None or float(a) != 0.0:
                continue
            r = r_values[i] if i < len(r_values) else None
            if r is None:
                masked_none += 1
            elif float(r) == 0.0:
                masked_r0 += 1
        return {
            "credit_step_n_query_masked_r0": float(masked_r0),
            "credit_step_n_query_masked_none": float(masked_none),
        }

    @staticmethod
    def _terminal_meta(trajectory) -> dict:
        """The terminal step's info dict (env flattens scalar reward metadata onto
        it, ``memory_env.py:498-510``). Empty dict when absent."""
        if not trajectory.steps:
            return {}
        info = getattr(trajectory.steps[-1], "info", None)
        return info if isinstance(info, dict) else {}
