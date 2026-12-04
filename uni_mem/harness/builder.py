"""``build_harness(version, *, mode)`` — the single source that projects a
versioned :class:`HarnessSpec` into the concrete ``agent_args`` / ``env_args`` /
``tools_schema`` that eval / sft / rl consume.

``mode ∈ {eval, sft, rl}`` only PROJECTS; it never decides harness content.
``include_answer_query`` and ``fewshot`` are consumption-scenario derived, not
spec fields. The mode-projection table (plan §2.4):

| field                 | eval            | sft          | rl                         |
| include_answer_query  | answerer is None| always True  | answerer is None           |
| reward bonus_weight   | 0 (no fmt bonus)| spec default | spec default ← yaml override|
| fewshot               | optional        | none         | none                       |
| system prompt         | base            | base         | base                       |

This is the ONE place ``agentic_search_limit`` is realized, then threaded into
BOTH the memory_search schema default and ``env_args`` so they can never drift.
"""
from __future__ import annotations

import functools
from typing import Any

from ..environments.agentic_memory_env import AgenticMemoryEnv
from ..prompts.agentic_memory_agent import AGENTIC_FEWSHOT_EXAMPLES
from ..rewards.memory_reward import memory_reward_fn
from ..tools.memory_tools import TOOL_MAP, get_tools_schema, search_render_probe
from .registry import get_spec
from .spec import BuiltHarness, HarnessSpec

_VALID_MODES = frozenset({"eval", "sft", "rl"})

# Scalar env knobs threaded individually into env_args (preserves RL sweep's
# ability to override a single knob from yaml). Keys mirror spec.env_params.
_ENV_SCALAR_KEYS = (
    "memory_id_alias",
    "recent_dialogue_mode",
    "recent_dialogue_k",
    "ingestion_chunk_size",
    "agentic_search_limit",
    "agentic_query_search_limit",
    "agentic_search_max_limit",
    "strict_agentic_protocol",
    "max_event_steps",
    "max_consecutive_invalid_actions",
    "max_consecutive_duplicate_search",
    "max_event_output_tokens",
    "search_render",
    "conv_truncate_tokens",
)

# Newer, OPTIONAL env knobs — absent from pre-v2_2 versions' params.py. Threaded
# into env_args only when the spec (or an override) provides them, and hashed /
# baked only when set to a non-legacy value, so every pre-existing version's
# manifest stays byte-identical. The env supplies the legacy defaults
# ("floor" limit semantics, unlimited searches) when the key is absent.
_OPTIONAL_ENV_SCALAR_KEYS = (
    "search_limit_mode",
    "max_searches_per_event",
    # Validation-QA cap (RL-only knob; absent from every version's spec, so it
    # threads ONLY when runtime_overrides carry it — golden stays byte-identical).
    "val_qa_sample_size",
)

# Subset of env knobs that feed the SFT teacher env. The teacher path doesn't
# set the anti-crash guards / alias here.
_SFT_ENV_SCALAR_KEYS = (
    "ingestion_chunk_size",
    "max_event_steps",
    "agentic_search_limit",
    "agentic_query_search_limit",
    "agentic_search_max_limit",
    "strict_agentic_protocol",
    "recent_dialogue_mode",
    "recent_dialogue_k",
    "memory_id_alias",
    "search_render",
    "conv_truncate_tokens",
)


def _include_answer_query(mode: str, answerer: Any | None) -> bool:
    if mode == "sft":
        return True  # teacher always self-answers
    return answerer is None


def _resolve_system_prompt(spec: HarnessSpec, mode: str, fewshot, include_answer_query: bool) -> str:
    # External-answerer projection: when answer_query is excluded from the tool
    # set, prefer the answerer-stripped prompt so the policy is never told about
    # a tool it cannot call (fixes weak-policy off-schema answer_query calls at
    # T>0). Falls back to base when the version defines no external variant.
    if not include_answer_query and spec.system_prompt_external is not None:
        sp = spec.system_prompt_external
    else:
        sp = spec.system_prompt  # base (self-answer / SFT teacher)
    if mode == "eval" and fewshot:
        sp = sp + "\n\n" + AGENTIC_FEWSHOT_EXAMPLES  # eval-only; never SFT/RL, not hashed
    return sp


def _resolve_event_prompts(spec: HarnessSpec, include_answer_query: bool):
    """Pick the event-prompt bundle for the realized answerer projection.

    External-answerer (``include_answer_query=False``) gets the answerer-stripped
    bundle when the version defines one (its query template no longer tells the
    policy to ``answer_query``); otherwise the base bundle. Same projection
    discipline as the system prompt — NOT hashed (hash always digests base).
    """
    if not include_answer_query and spec.event_prompts_external is not None:
        return spec.event_prompts_external
    return spec.event_prompts


def _build_reward_fn(spec: HarnessSpec, mode: str, reward_overrides: dict | None):
    """Return the reward callable for the mode.

    SFT teacher uses the BARE ``memory_reward_fn`` (defaults). eval/rl use a
    partial; eval forces
    ``bonus_weight=0`` (no format bonus) and omits the heuristic weights.

    ``reward_overrides`` apply to both rl (yaml ``rllm.reward``) and eval (the
    entry threads ``--exclude-categories`` so the per-QA F1 list in records.json
    matches the legacy CLI-driven reward partial). ``bonus_weight`` is forced to
    0 for eval AFTER overrides so an override can't re-enable the format bonus.
    """
    if mode == "sft":
        return memory_reward_fn

    rd = dict(spec.reward_defaults)
    if mode in ("rl", "eval") and reward_overrides:
        rd.update(reward_overrides)
    if mode == "eval":
        rd["bonus_weight"] = 0.0  # forced last so an override can't undo it
    exclude = tuple(rd["exclude_categories"])

    if mode == "eval":
        # eval partial omits write/skip weights (run_eval.py).
        return functools.partial(
            memory_reward_fn,
            bonus_weight=rd["bonus_weight"],
            max_pred_len=rd["max_pred_len"],
            exclude_categories=exclude,
        )
    return functools.partial(
        memory_reward_fn,
        bonus_weight=rd["bonus_weight"],
        max_pred_len=rd["max_pred_len"],
        exclude_categories=exclude,
        write_bonus_weight=rd["write_bonus_weight"],
        skip_penalty_weight=rd["skip_penalty_weight"],
        # use_judge_outcome rides reward_overrides (yaml rllm.reward). Only baked
        # into the partial when truthy so the default (F1) build stays byte-for-byte
        # identical — golden / spec_hash see no new keyword when the flip is OFF.
        **({"use_judge_outcome": True} if rd.get("use_judge_outcome") else {}),
        # write_cost_weight (per-write cost, counter to capture-everything spam)
        # rides reward_overrides too. Added to the partial ONLY when non-zero so an
        # OFF build (the default, and every version's golden) is byte-identical —
        # the reward fn's own default 0.0 covers the omitted case.
        **({"write_cost_weight": rd["write_cost_weight"]} if rd.get("write_cost_weight") else {}),
    )


def _apply_mode_runtime(mode: str, realized: dict) -> dict:
    """Mode-policy overrides on env scalars that aren't spec/yaml owned."""
    if mode == "eval":
        # eval forces full QA coverage; category exclusion happens at report time.
        realized["qa_sample_size"] = 10**9
        realized["exclude_categories"] = []
    return realized


def build_harness(
    version: str,
    *,
    mode: str,
    answerer: Any | None = None,
    reward_judge: Any | None = None,
    w_probe: Any | None = None,
    reward_overrides: dict | None = None,
    fewshot=None,
    runtime_overrides: dict | None = None,
) -> BuiltHarness:
    if mode not in _VALID_MODES:
        raise ValueError(f"mode={mode!r} not in {sorted(_VALID_MODES)}")
    spec = get_spec(version)

    # --- realize scalar knobs: spec defaults < caller/yaml overrides < mode policy
    realized: dict[str, Any] = dict(spec.env_params)
    if runtime_overrides:
        realized.update(runtime_overrides)
    realized = _apply_mode_runtime(mode, realized)

    search_limit = int(realized["agentic_search_limit"])
    rrd = realized["recent_dialogue_mode"] == "tool"
    include_answer_query = _include_answer_query(mode, answerer)

    # --- agent_args: 3-key contract (entry adds eval's truncation_probe in A2)
    policy_tool_map = spec.policy_tools_factory(
        memory_search_default_limit=search_limit,
        include_answer_query=include_answer_query,
        include_read_recent_dialogue=rrd,
    )
    system_prompt = _resolve_system_prompt(spec, mode, fewshot, include_answer_query)
    # Event-prompt bundle for the realized answerer projection (external variant
    # drops answer_query from the query template); base when self-answer / no
    # variant. Injected into env_args below so the env renders the right query.
    event_prompts_proj = _resolve_event_prompts(spec, include_answer_query)
    agent_args = {
        "system_prompt": system_prompt,
        "parser_name": "qwen",
        "tool_map": policy_tool_map,
    }

    reward_fn = _build_reward_fn(spec, mode, reward_overrides)
    tools_schema = get_tools_schema(policy_tool_map)

    # --- env_args
    if mode == "sft":
        # Teacher rollout env: bare reward_fn, no external_answerer, the
        # teacher-subset of knobs, full TOOL_MAP backend.
        env_args: dict[str, Any] = {
            "tool_map": TOOL_MAP,
            "reward_fn": reward_fn,
            "event_prompts": event_prompts_proj,
        }
        for k in _SFT_ENV_SCALAR_KEYS:
            env_args[k] = realized[k]
        for k in _OPTIONAL_ENV_SCALAR_KEYS:
            if k in realized:
                env_args[k] = realized[k]
        if "max_steps" in realized:
            env_args["max_steps"] = realized["max_steps"]
        if "qa_sample_size" in realized:
            env_args["qa_sample_size"] = realized["qa_sample_size"]
        if "qa_sample_seed" in realized:
            env_args["qa_sample_seed"] = realized["qa_sample_seed"]
    else:
        env_args = {
            "tool_map": TOOL_MAP,
            "reward_fn": reward_fn,
            "external_answerer": answerer,
            "event_prompts": event_prompts_proj,
        }
        # Reward-side graded judge (Phase A). Injected only when present so the
        # default (no-judge) env_args stay byte-identical to golden — mechanism
        # layer, not part of the versioned spec surface.
        if reward_judge is not None:
            env_args["reward_judge"] = reward_judge
        # Strict-W write-fidelity probe (Phase D). Injected only when present so the
        # default (no-probe) env_args stay byte-identical to golden — diagnostic
        # mechanism, not part of the versioned spec surface (not in spec_hash).
        if w_probe is not None:
            env_args["w_probe"] = w_probe
        for k in _ENV_SCALAR_KEYS:
            env_args[k] = realized[k]
        for k in _OPTIONAL_ENV_SCALAR_KEYS:
            if k in realized:
                env_args[k] = realized[k]
        if "max_steps" in realized:
            env_args["max_steps"] = realized["max_steps"]
        if "qa_sample_size" in realized:
            env_args["qa_sample_size"] = realized["qa_sample_size"]
        if "qa_sample_seed" in realized:
            env_args["qa_sample_seed"] = realized["qa_sample_seed"]
        # exclude_categories reaches the env as a list (entry passes a list);
        # the reward partial keeps the tuple form.
        if mode == "eval":
            env_args["exclude_categories"] = list(realized["exclude_categories"])
        else:
            exclude = spec.reward_defaults["exclude_categories"]
            if reward_overrides and "exclude_categories" in reward_overrides:
                exclude = reward_overrides["exclude_categories"]
            env_args["exclude_categories"] = list(exclude)

    # --- manifest inputs
    # Hash tool schema over the CANONICAL (include_answer_query=True) set so the
    # digest is stable across answerer choice; still captures search_limit and
    # read_recent_dialogue drift.
    canonical_tool_map = spec.policy_tools_factory(
        memory_search_default_limit=search_limit,
        include_answer_query=True,
        include_read_recent_dialogue=rrd,
    )
    hash_fields = {
        "system_prompt": spec.system_prompt,  # raw, fewshot-free
        "event_prompts": {
            "ingest_off": spec.event_prompts.ingest_off,
            "ingest_window": spec.event_prompts.ingest_window,
            "ingest_tool": spec.event_prompts.ingest_tool,
            "query": spec.event_prompts.query,
        },
        "tools_schema": get_tools_schema(canonical_tool_map),
        "include_read_recent_dialogue": rrd,
        "memory_id_alias": realized["memory_id_alias"],
        "ingestion_chunk_size": realized["ingestion_chunk_size"],
        "agentic_search_limit": search_limit,
        "agentic_query_search_limit": int(realized["agentic_query_search_limit"]),
        "recent_dialogue_k": int(realized["recent_dialogue_k"]),
        "recent_dialogue_mode": realized["recent_dialogue_mode"],
        # Mechanism-behavior selectors that bake into parquet (A-layer):
        # search_render names the renderer; search_render_probe byte-anchors its
        # actual output so editing the impl without renaming still moves the hash.
        "search_render": realized["search_render"],
        "search_render_probe": search_render_probe(realized["search_render"]),
        "conv_truncate_tokens": realized["conv_truncate_tokens"],
    }
    # search_limit_mode changes what the policy's ``limit`` argument DOES
    # (rollout distribution), so it is hashed — but only when present AND
    # non-legacy, keeping every pre-existing version's spec_hash byte-stable.
    if realized.get("search_limit_mode", "floor") != "floor":
        hash_fields["search_limit_mode"] = realized["search_limit_mode"]
    bake_params = {
        "mode": mode,
        "include_answer_query": include_answer_query,
        "reward_defaults": dict(spec.reward_defaults),
        "reward_overrides": dict(reward_overrides) if reward_overrides else {},
        "strict_agentic_protocol": realized["strict_agentic_protocol"],
        "max_event_steps": realized["max_event_steps"],
        "max_consecutive_invalid_actions": realized["max_consecutive_invalid_actions"],
        "max_consecutive_duplicate_search": realized["max_consecutive_duplicate_search"],
        "max_event_output_tokens": realized["max_event_output_tokens"],
    }
    # Runtime guard, same class as max_event_steps (bake, not hashed); included
    # only when the spec/override provides it so older goldens stay unchanged.
    if "max_searches_per_event" in realized:
        bake_params["max_searches_per_event"] = realized["max_searches_per_event"]

    return BuiltHarness(
        version=version,
        agent_args=agent_args,
        env_args=env_args,
        tools_schema=tools_schema,
        env_class=AgenticMemoryEnv,
        _hash_fields=hash_fields,
        _bake_params=bake_params,
    )
