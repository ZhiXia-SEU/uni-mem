"""New GRPO entry for the unified rllm-main path (replaces the old
``rl4memory/rl/train_memory_agent.py``).

Full rewrite (the old entry's guards are mostly moot on the unified path — see
below). It reuses the harness and manifest machinery by import and constructs the
unified ``AgentTrainer`` with our ``MemoryAgentWorkflow`` + custom launcher
(``MemoryVerlBackend``) + grouping hook + a cross-episode ``Store`` (the R-5
global_step channel).

What SURVIVED from the old entry and what did NOT:

- **DROPPED** ``rllm.stepwise_advantage.enable`` / ``pack_events`` /
  ``RL4MEM_EVENT_CREDIT`` / ``sleep_patch`` arming guards — all were about the
  legacy trainer's Step-mode + monkeypatch machinery, none of which exists on the
  unified path. The unified transform breaks rows by token-prefix continuity
  natively (message-level workflow), and sleep/wake is built in
  (``verl_backend.py:422-423``).

- **ADAPTED** the live-object anti-overwrite guard. On the LEGACY path verl merged
  yaml ``rllm.env.env_args`` onto the Python env_args dict, silently clobbering
  live instances. The UNIFIED path does NOT merge yaml onto ``workflow_args``
  (``unified_trainer.py:149`` uses the Python dict as-is), so the footgun is gone —
  but we still assert yaml carries no ``rllm.workflow.workflow_args`` so a stray
  yaml value can't be silently ignored (it would never reach the workflow).

- **KEPT** the manifest ``spec_hash`` verification: if the resumed checkpoint has a
  ``harness.json`` whose spec_hash != the version we build, abort (found-but-
  mismatched raises; missing warns+skips). Byte-identical to the old entry via the
  reused ``uni_mem.harness.manifest``.

- **KEPT (2026-07-17 gap-audit fixes,见 docs/archive/framework_migration_study/
  next_stack_gap_audit_2026-07-17.md)**: the runtime_overrides line
  (``_runtime_overrides_from_yaml`` — B1/H1: env knobs + derived per-event output
  budget; without it the env falls back to max_steps=50/qa_sample_size=8),
  the USE_JUDGE_OUTCOME strict-parse + anchor-log + judge-linkage guards (M3),
  the full answerer/judge kwarg threading incl. ``memory_time_field="updated_at"``
  (H2/M2), and the mem0 overrides dotted-key flattening (H3).

The pure helpers below are import-free of rllm and unit-tested locally;
``run_training`` / ``main`` import rllm and run on the A800 only.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_HARNESS_VERSION = "v4_3"

# Keys the entry consumes from ``rllm.env.env_args``. The unified path never
# merges yaml env_args onto the Python env dict, so any key we don't explicitly
# read here would be a DEAD key (silently ignored). ``_runtime_overrides_from_yaml``
# raises on unknown keys to keep the block honest.
ENV_ARGS_KNOWN_KEYS = frozenset(
    {
        "max_steps",
        "qa_sample_size",
        "qa_sample_seed",
        "ingestion_chunk_size",
        "max_event_steps",
        "agentic_search_limit",
        "agentic_query_search_limit",
        "agentic_search_max_limit",
        "strict_agentic_protocol",
        "recent_dialogue_mode",
        "recent_dialogue_k",
        "memory_id_alias",
        "search_limit_mode",
        "max_searches_per_event",
        "val_qa_sample_size",
        # consumed by _reward_overrides_from_yaml (mem0-aligned default [5])
        "exclude_categories",
    }
)


class YamlWorkflowArgsError(RuntimeError):
    """Raised when yaml sets ``rllm.workflow.workflow_args`` (must come from Python)."""


class YamlEnvArgsError(RuntimeError):
    """Raised when ``rllm.env.env_args`` carries a key the entry does not consume
    (it would be silently dead on the unified path) or a key that must live at a
    sibling ``rllm.env.*`` location instead."""


def guard_no_yaml_workflow_args(config) -> None:
    """Assert yaml does NOT carry ``rllm.workflow.workflow_args``.

    All workflow construction args (system_prompt, tools_schema, env_args with the
    live reward_fn / answerer / event_prompts instances) are assembled in Python by
    ``build_harness`` and passed through ``AgentTrainer(workflow_args=...)``. The
    unified trainer uses that Python dict as-is, so a yaml value here would be
    silently ignored — surface it as an error instead of losing it quietly.
    """
    from omegaconf import OmegaConf

    wf_args = OmegaConf.select(config, "rllm.workflow.workflow_args", default=None)
    if wf_args:
        raise YamlWorkflowArgsError(
            "`rllm.workflow.workflow_args` must not be set in yaml — the workflow's "
            "construction args (system_prompt, tools_schema, env_args with live "
            "reward_fn/answerer/event_prompts) are assembled in Python by "
            "build_harness and passed via AgentTrainer(workflow_args=...). A yaml "
            "value would be ignored by the unified trainer. Remove it."
        )


def _parse_strict_bool(raw: Any, *, key: str) -> bool:
    """Strict bool parse for reward-critical flags — never coerce.

    Hydra CLI leaves ``=1`` as int and unknown spellings as str, and
    ``bool("false")`` is True; the builder's bare truthy check (``builder.py:151``)
    would treat ``'off'``/``'banana'`` as ON. The 2026-07-09 run spent 37h on F1
    while the operator believed judge reward was armed — any unrecognizable value
    must die at startup (mirrors the old entry ``train_memory_agent.py:341-357``).
    """
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str) and raw.strip().lower() in ("true", "false", "1", "0"):
        return raw.strip().lower() in ("true", "1")
    raise ValueError(
        f"{key}={raw!r} is not a recognizable bool "
        "(accepted: true/false/1/0 as bool, int or str)."
    )


VALID_COMMIT_MODES = ("episode", "per_event", "per_event_judge")


def guard_commit_mode(commit_mode: str, *, use_judge_outcome: bool) -> str:
    """M11 commit-tier startup guard (fail-loud before any GPU work).

    * unknown mode → die here with the valid list (the workflow constructor
      would also raise, but only inside the Ray worker pool — later and uglier);
    * ``per_event_judge`` without ``use_judge_outcome`` → die: its event rewards
      read ``per_qa_A``, which stays all-None when the judge outcome anchor is
      off — every query event would silently skip commit and the run would
      train on ingest-only constant groups (i.e. nothing, if the drop tier is
      on). Same failure class as the 37h USE_JUDGE_OUTCOME miss — refuse to
      start instead.
    """
    if commit_mode not in VALID_COMMIT_MODES:
        raise ValueError(
            f"rllm.credit.commit_mode={commit_mode!r} not in {VALID_COMMIT_MODES}"
        )
    if commit_mode == "per_event_judge" and not use_judge_outcome:
        raise ValueError(
            "rllm.credit.commit_mode=per_event_judge requires "
            "rllm.reward.use_judge_outcome=true: event rewards read per_qa_A "
            "(graded judge verdicts), which is all-None without the judge outcome "
            "anchor — no query event would ever commit. Launch with "
            "USE_JUDGE_OUTCOME=1 (lib_grpo_next.sh) or set the yaml key."
        )
    return commit_mode


def _check_superseded_render(built, reanswer_include_superseded: bool) -> None:
    """Refuse superseded-version recall under the ``full`` search renderer.

    The overwritten versions ride the memory's own payload metadata. The default
    ``compact`` renderer shows the model only ``id | updated | score | memory``,
    so they stay invisible to the policy — the whole design depends on that. The
    ``full`` renderer is ``json.dumps(payload)``, which WOULD splice every kept
    version into the model's prompt, silently changing the rollout distribution
    without moving ``spec_hash`` (this knob is not a hashed field).

    v2_2 (the RL anchor) is ``compact``, so this never fires today; it exists so a
    future version that switches renderers can't enable the pair by accident.
    """
    if not reanswer_include_superseded:
        return
    render = (built.env_args or {}).get("search_render")
    if render == "full":
        raise ValueError(
            "rllm.credit.reanswer_include_superseded is incompatible with "
            f"search_render={render!r} (harness version {built.version!r}): the "
            "'full' renderer JSON-dumps the whole payload, so the overwritten "
            "memory versions would leak into the model prompt and change the "
            "rollout distribution. Use a 'compact'-renderer harness version, or "
            "leave the switch off."
        )


def _runtime_overrides_from_yaml(config) -> dict:
    """Assemble ``build_harness(runtime_overrides=...)`` from yaml (B1+H1).

    Ports the old entry's runtime line (``train_memory_agent.py:396-438``): the
    unified path has NO yaml→env_args merge, so every env knob must thread through
    ``runtime_overrides`` or the env falls back to spec/env defaults (max_steps=50,
    qa_sample_size=8 — episode truncated at step 50, reward collapses).

    * scalar knobs read from ``rllm.env.env_args`` (unknown keys raise — they
      would be silently dead otherwise);
    * ``search_limit_mode`` / ``max_searches_per_event`` thread ONLY when yaml
      sets them (spec-as-default; hashed fields must not move via a baseline
      default);
    * ``max_event_output_tokens`` (H1) is a THREE-STATE knob at the sibling
      ``rllm.env.max_event_output_tokens`` (-1 derive / 0 off / positive verbatim);
      the DERIVED value goes into runtime_overrides. Placing it inside env_args
      raises (the env treats the raw -1 as OFF, disabling the guard).
    """
    from omegaconf import OmegaConf

    from uni_mem.utils.event_budget import derive_event_output_budget

    env_block = OmegaConf.select(config, "rllm.env.env_args", default={}) or {}
    if "max_event_output_tokens" in env_block:
        raise YamlEnvArgsError(
            "`rllm.env.env_args.max_event_output_tokens` must not be set in yaml — "
            "the env treats a raw -1 as OFF (disabling the per-event output gate). "
            "Set the three-state sibling `rllm.env.max_event_output_tokens` instead "
            "(-1 derive from max_prompt_length, 0 off, positive verbatim)."
        )
    unknown = sorted(set(env_block.keys()) - ENV_ARGS_KNOWN_KEYS)
    if unknown:
        raise YamlEnvArgsError(
            f"`rllm.env.env_args` carries keys the unified entry does not consume: "
            f"{unknown}. The unified path never merges yaml onto env_args, so these "
            "would be silently DEAD (env falls back to the harness spec default). "
            "Either wire them through _runtime_overrides_from_yaml or remove them."
        )

    runtime_overrides: dict[str, Any] = {
        "max_steps": int(env_block["max_steps"]),
        "qa_sample_size": int(env_block["qa_sample_size"]),
        "qa_sample_seed": int(env_block.get("qa_sample_seed", 42)),
        # RL passes the raw yaml value (null → None), no <=0 mapping (unlike eval CLI)
        "ingestion_chunk_size": env_block.get("ingestion_chunk_size", None),
        "max_event_steps": int(env_block.get("max_event_steps", 12)),
        "agentic_search_limit": int(env_block.get("agentic_search_limit", 10)),
        "agentic_query_search_limit": int(env_block.get("agentic_query_search_limit", 20)),
        "agentic_search_max_limit": int(env_block.get("agentic_search_max_limit", 200)),
        "strict_agentic_protocol": bool(env_block.get("strict_agentic_protocol", True)),
        "recent_dialogue_mode": str(env_block.get("recent_dialogue_mode", "off")).lower(),
        "recent_dialogue_k": int(env_block.get("recent_dialogue_k", 8)),
        "memory_id_alias": bool(env_block.get("memory_id_alias", True)),
    }
    # Newer optional knobs (v2_2+): thread ONLY when the yaml sets them so the
    # harness version's spec default holds otherwise.
    if "search_limit_mode" in env_block:
        runtime_overrides["search_limit_mode"] = str(env_block["search_limit_mode"]).lower()
    if "max_searches_per_event" in env_block:
        runtime_overrides["max_searches_per_event"] = int(env_block["max_searches_per_event"])
    if "val_qa_sample_size" in env_block:
        runtime_overrides["val_qa_sample_size"] = int(env_block["val_qa_sample_size"])

    # H1: per-event output-token gate. RL runs with enforce_max_prompt_length=True,
    # so an unbounded event hard-breaks the WHOLE trajectory (losing every later
    # QA). Derive the same budget eval uses. max_prompt_length: read the rllm.*
    # side first — the entry runs BEFORE sync_config mirrors shared keys, so the
    # verl-native `data.max_prompt_length` may still hold a stale default (R-1).
    meot_requested = int(
        OmegaConf.select(config, "rllm.env.max_event_output_tokens", default=-1)
    )
    max_prompt_len = _max_prompt_length_from_yaml(config)
    runtime_overrides["max_event_output_tokens"] = derive_event_output_budget(
        meot_requested, int(max_prompt_len)
    )
    return runtime_overrides


def verify_harness_binding(built, ckpt_path: str | None) -> str:
    """Hard-check the resumed checkpoint's harness binding (spec_hash).

    Mirrors the old entry (``train_memory_agent.py:487-504``): if a
    ``harness.json`` sits beside the checkpoint and its spec_hash != the version we
    build, abort (``HarnessMismatchError``). Missing manifest → warn + skip (pre-B
    checkpoints have none). Returns a short status string for logging/tests:
    ``"verified"`` / ``"skipped_no_manifest"`` / ``"skipped_no_ckpt"``.
    """
    from uni_mem.harness import manifest as harness_manifest

    if not ckpt_path:
        return "skipped_no_ckpt"
    ckpt_dir = Path(str(ckpt_path))
    if (ckpt_dir / harness_manifest.MANIFEST_FILENAME).exists():
        harness_manifest.verify_manifest(ckpt_dir, expected=built.manifest())
        return "verified"
    logger.warning(
        "no harness manifest beside checkpoint %s; skipping hard check", ckpt_path
    )
    return "skipped_no_manifest"


# build_workflow_args moved to the workflow layer (design review 2026-07-18):
# both drivers (this entry and eval/run_eval) consume it, and eval importing
# the training entry was a wrong-direction dependency. Re-exported here for
# backward compatibility (tests and older callers import it from the entry).
from uni_mem.workflow.build_args import build_workflow_args  # noqa: E402,F401


def _max_prompt_length_from_yaml(config) -> int:
    """R-1: the unified path's source of truth is ``rllm.data.max_prompt_length``;
    the verl-native ``data.max_prompt_length`` fallback may still hold a stale
    default. Shared by the event-budget derivation and the probe config."""
    from omegaconf import OmegaConf

    v = OmegaConf.select(config, "rllm.data.max_prompt_length", default=None)
    if v is None:
        v = OmegaConf.select(config, "data.max_prompt_length", default=32768)
    return int(v)


def run_training(config) -> None:  # pragma: no cover — box-only (needs rllm/verl)
    """Assemble and launch the unified GRPO run. Imports rllm; A800 only."""
    from omegaconf import OmegaConf

    from uni_mem.harness.builder import build_harness
    from uni_mem._shim import Store
    from uni_mem.trainer.grouping import make_grouping_hook
    from uni_mem.trainer.launcher import build_launcher
    from uni_mem.workflow.memory_workflow import MemoryAgentWorkflow

    # --- guards (survivors from the old entry, adapted to the unified path)
    guard_no_yaml_workflow_args(config)

    harness_version = str(
        OmegaConf.select(config, "rllm.env.harness_version", default=DEFAULT_HARNESS_VERSION)
    )

    # --- optional live objects (external answerer / reward judge / W-probe) from
    # sibling keys
    answerer = _maybe_build_answerer(config)
    reward_judge = _maybe_build_reward_judge(config)
    w_probe = _maybe_build_w_probe(config)

    # Strict USE_JUDGE_OUTCOME parse + anchor log + judge-linkage raise happen
    # inside (mirrors old entry:341-368 — the 37h-lesson guards).
    reward_overrides = _reward_overrides_from_yaml(config, judge_wired=reward_judge is not None)
    # B1/H1: thread the env runtime knobs (max_steps / qa_sample_size / event
    # budget / search caps ...) — WITHOUT this the env falls back to
    # max_steps=50 / qa_sample_size=8 and every episode truncates mid-ingest.
    runtime_overrides = _runtime_overrides_from_yaml(config)
    built = build_harness(
        harness_version,
        mode="rl",
        answerer=answerer,
        reward_judge=reward_judge,
        w_probe=w_probe,
        reward_overrides=reward_overrides,
        runtime_overrides=runtime_overrides,
    )

    # --- manifest spec_hash hard-check (survivor)
    ckpt_path = OmegaConf.select(config, "actor_rollout_ref.model.path", default=None)
    status = verify_harness_binding(built, ckpt_path)
    logger.info("harness binding check: %s (version=%s)", status, harness_version)

    # --- datasets
    from rllm.data import DatasetRegistry  # type: ignore

    train_name = os.environ.get("RL4MEM_TRAIN_DATASET", "locomo")
    train_ds = DatasetRegistry.load_dataset(train_name, "train")
    val_ds = DatasetRegistry.load_dataset("locomo", "test")
    if train_ds is None or val_ds is None:
        raise RuntimeError(
            f"Dataset not registered (train={train_name!r}, val='locomo'). "
            "Run `python -m uni_mem.data.prepare_locomo` first."
        )

    # --- workflow args + mem0 plumbing (worker re-runs configure_mem0 from this).
    mem0_config = _mem0_config_from_yaml(config)
    # M11: credit tier selector — "episode" (broadcast, default), "per_event"
    # (E3: one named trajectory per env event → per-event GRPO via task_id:name)
    # or "per_event_judge" (E3 attribution: query=per_qa_A, ingest=Σ routed
    # per_qa_A). guard_commit_mode fail-louds on unknown modes and on
    # per_event_judge without the judge outcome anchor.
    commit_mode = guard_commit_mode(
        str(OmegaConf.select(config, "rllm.credit.commit_mode", default="episode")),
        use_judge_outcome=bool(reward_overrides.get("use_judge_outcome")),
    )
    # Workflow loop cap = the same env max_steps threaded above (single source).
    # Answer-wrong localization (OFF by default): recompute a wrong-answer QA over
    # its evidence-indexed memory set, and credit the owning ingest chunk when the
    # re-answer succeeds (write side was fine, retrieval missed). Requires
    # commit_mode=per_event_judge + use_judge_outcome; the entry fail-louds below.
    reanswer_localize = bool(
        OmegaConf.select(config, "rllm.credit.reanswer_localize", default=False)
    )
    if reanswer_localize and commit_mode != "per_event_judge":
        raise ValueError(
            "rllm.credit.reanswer_localize requires "
            "rllm.credit.commit_mode=per_event_judge: the localization correction "
            "is folded into the per-event-judge ingest reward, which only exists "
            "under that commit tier."
        )
    if reanswer_localize and not reward_overrides.get("use_judge_outcome"):
        raise ValueError(
            "rllm.credit.reanswer_localize requires "
            "rllm.reward.use_judge_outcome=true: it re-judges a wrong-answer QA and "
            "needs the graded-judge outcome anchor (per_qa_A) to know which QAs are "
            "wrong in the first place."
        )
    # Query-side re-answer gating (OFF by default). Gates the query-event reward off
    # the re-answer verdict; shares the re-answer signal with reanswer_localize but
    # consumes it on the query side. Requires per_event_judge + the re-answer signal
    # (which needs either this flag or reanswer_localize to compute).
    query_reanswer_gate = bool(
        OmegaConf.select(config, "rllm.credit.query_reanswer_gate", default=False)
    )
    if (reanswer_localize or query_reanswer_gate) and answerer is None:
        raise ValueError(
            "credit attribution requires rllm.external_answerer to be configured"
        )
    if query_reanswer_gate and commit_mode != "per_event_judge":
        raise ValueError(
            "rllm.credit.query_reanswer_gate requires "
            "rllm.credit.commit_mode=per_event_judge: the query gating folds into the "
            "per-event-judge query reward, which only exists under that commit tier."
        )
    if query_reanswer_gate and not reward_overrides.get("use_judge_outcome"):
        raise ValueError(
            "rllm.credit.query_reanswer_gate requires "
            "rllm.reward.use_judge_outcome=true: it re-judges a wrong-answer QA and "
            "needs the graded-judge outcome anchor (per_qa_A)."
        )
    # Superseded-version recall (OFF by default). Independent of the commit tier:
    # it only changes WHICH memories the evidence-indexed recalls hand the
    # answerer, not how credit is routed.
    reanswer_include_superseded = bool(
        OmegaConf.select(config, "rllm.credit.reanswer_include_superseded", default=False)
    )
    superseded_keep_n = int(
        OmegaConf.select(config, "rllm.credit.superseded_keep_n", default=2)
    )
    _check_superseded_render(built, reanswer_include_superseded)
    workflow_args = build_workflow_args(
        built,
        mem0_config=mem0_config,
        max_steps=runtime_overrides["max_steps"],
        commit_mode=commit_mode,
        reanswer_localize=reanswer_localize,
        query_reanswer_gate=query_reanswer_gate,
        reanswer_include_superseded=reanswer_include_superseded,
        superseded_keep_n=superseded_keep_n,
        truncation_probe_config=_maybe_truncation_probe_config(config),
    )

    # --- launch on the unified path with our backend + grouping hook + store.
    store = Store()  # R-5: backend writes global_step here; workflow reads it.
    # H8/A2①: the hook carries the BLOCKING group-size gate; pinning rollout.n
    # also catches data-level task_id fragmentation (legacy size-1 degeneration).
    rollout_n = int(OmegaConf.select(config, "rllm.rollout.n", default=8))
    # E3 drop tier: delete zero-signal GRPO groups (reward-constant / size-1)
    # before the DataProto is built — training batches only, see grouping.py.
    drop_no_signal = _parse_strict_bool(
        OmegaConf.select(config, "rllm.credit.drop_no_signal_groups", default=False),
        key="rllm.credit.drop_no_signal_groups",
    )
    launcher = build_launcher(
        config,
        workflow_class=MemoryAgentWorkflow,
        workflow_args=workflow_args,
        train_dataset=train_ds,
        val_dataset=val_ds,
        store=store,
        traj_grouping_hook=make_grouping_hook(expected_n=rollout_n, drop_no_signal=drop_no_signal),
    )
    launcher.train()


def _client_kwargs_from_cfg(cfg: Any, *, max_retries: int, max_tokens: int) -> dict:
    """Shared OpenAI-compatible client kwargs for the three ``rllm.*`` service
    blocks (external_answerer / reward_judge / w_checker). ``base_url``/``api_key``:
    falsy yaml (null/"") → None so the client falls back to the OPENAI_* env pair.
    Per-service defaults differ only in ``max_retries``/``max_tokens``."""
    return {
        "model": str(cfg["model"]),
        "base_url": (cfg.get("base_url") or None),
        "api_key": (cfg.get("api_key") or None),
        "temperature": float(cfg.get("temperature", 0.0)),
        "max_retries": int(cfg.get("max_retries", max_retries)),
        "backoff_initial": float(cfg.get("backoff_initial", 1.0)),
        "backoff_max": float(cfg.get("backoff_max", 30.0)),
        "timeout": float(cfg.get("timeout", 60.0)),
        "max_tokens": int(cfg.get("max_tokens", max_tokens)),
    }


def _maybe_build_answerer(config) -> Any | None:  # pragma: no cover — box-only
    """Build the frozen ExternalAnswerer from ``rllm.external_answerer`` (H2).

    Full kwargs port of the old entry (``train_memory_agent.py:215-245``) —
    notably ``memory_time_field="updated_at"``: the RL path feeds the answerer
    memories compacted by ``_compact_memory_item`` (created_at is stripped, only
    updated_at survives), and the class default ``created_at`` has NO fallback →
    every memory's timestamp would silently fail to render, shifting the evidence
    frame of all time-anchored QAs.
    """
    from omegaconf import OmegaConf

    ans_cfg = OmegaConf.select(config, "rllm.external_answerer", default=None) or {}
    if not bool(ans_cfg.get("enabled", False)):
        return None
    from uni_mem.utils.external_answerer import ExternalAnswerer

    # Optional content-filter knobs: only pass what the yaml spells so the
    # ExternalAnswerer class defaults stay the single source of truth.
    cf_kwargs = {}
    if ans_cfg.get("content_filter_max_retries") is not None:
        cf_kwargs["content_filter_max_retries"] = int(ans_cfg["content_filter_max_retries"])
    if ans_cfg.get("content_filter_backoff") is not None:
        cf_kwargs["content_filter_backoff"] = float(ans_cfg["content_filter_backoff"])

    return ExternalAnswerer(
        strict_unknown_fallback=bool(ans_cfg.get("strict_unknown_fallback", False)),
        memory_time_field="updated_at",
        **_client_kwargs_from_cfg(ans_cfg, max_retries=5, max_tokens=256),
        **cf_kwargs,
    )


def _maybe_build_reward_judge(config) -> Any | None:  # pragma: no cover — box-only
    """Build the reward-side graded judge from ``rllm.reward_judge`` (M2).

    Full kwargs port of the old entry (``train_memory_agent.py:258-269``) so the
    yaml's ``temperature``/``mode`` keys are live, not dead (T=0 is additionally
    asserted in RewardJudge.__init__ — a sampling judge contaminates GRPO
    group-relative advantage).
    """
    from omegaconf import OmegaConf

    rj_cfg = OmegaConf.select(config, "rllm.reward_judge", default=None) or {}
    if not bool(rj_cfg.get("enabled", False)):
        return None
    from uni_mem.utils.reward_judge import RewardJudge  # type: ignore

    return RewardJudge(
        mode=str(rj_cfg.get("mode", "with_evidence")),
        **_client_kwargs_from_cfg(rj_cfg, max_retries=10, max_tokens=512),
    )


def _maybe_build_w_probe(config) -> Any | None:
    """Build the Strict-W write-fidelity probe from ``rllm.w_checker`` (M4).

    Port of the old entry (``train_memory_agent.py:281-307``). When enabled, the
    query event probes the LIVE store at finish for W(q) — does the store hold a
    memory faithfully preserving q's gold answer — and ships it down the per_qa_*
    channel (carried-but-unused until Phase E). T=0 is asserted in
    WChecker.__init__. The ``scheme`` knob is the G2 承重墙 choice ("A" high-k
    search probe vs "B" full get_all sweep). Routes through the chat endpoint
    (OPENAI_*), NEVER embedding. Default OFF: no probe wired → per_qa_W stays
    None-filled, training unchanged.
    """
    from omegaconf import OmegaConf

    w_cfg = OmegaConf.select(config, "rllm.w_checker", default=None) or {}
    if not bool(w_cfg.get("enabled", False)):
        return None
    from uni_mem.utils.w_checker import WChecker, WProbe

    w_checker = WChecker(
        mode=str(w_cfg.get("mode", "with_evidence")),
        **_client_kwargs_from_cfg(w_cfg, max_retries=10, max_tokens=512),
    )
    return WProbe(
        checker=w_checker,
        scheme=str(w_cfg.get("scheme", "A")),
        search_k=int(w_cfg.get("search_k", 100)),
        max_candidates=(
            int(w_cfg["max_candidates"]) if w_cfg.get("max_candidates") is not None else None
        ),
    )


def _maybe_truncation_probe_config(config) -> dict | None:
    """RL-side truncation forensics (L1, port of old entry:453-476).

    ``RL4MEM_DUMP_TRUNCATIONS=1`` → assemble the SCALAR probe config (a live
    probe holds a tokenizer + chat parser and can't pickle to Ray rollout
    actors); the workflow lazy-builds it once per worker process. Default OFF
    (each step's prompt gets tokenized twice while armed — diagnostics only).
    """
    from omegaconf import OmegaConf

    if os.environ.get("RL4MEM_DUMP_TRUNCATIONS", "").lower() not in ("1", "true", "yes"):
        return None
    dump_dir = os.environ.get("RL4MEM_TRUNC_DUMP_DIR") or "outputs/truncations"
    model_path = OmegaConf.select(config, "actor_rollout_ref.model.path", default=None)
    # R-1: the entry runs before sync_config mirrors shared keys — read rllm.* first.
    max_prompt_len = _max_prompt_length_from_yaml(config)
    return {
        "output_dir": dump_dir,
        "max_prompt_length": int(max_prompt_len),
        "tokenizer_path": str(model_path),
        "disable_thinking": bool(OmegaConf.select(config, "rllm.disable_thinking", default=False)),
        "per_step_dump_cap": int(os.environ.get("RL4MEM_TRUNC_DUMP_CAP", "20")),
    }


def _mem0_config_from_yaml(config) -> dict:
    """Worker-plumbing dict the env re-runs ``configure_mem0`` from in each Ray
    actor (they don't inherit the driver's Mem0Factory class state). Mirrors the
    old entry (``train_memory_agent.py:316-320``).

    ``overrides`` are FLATTENED to dotted keys (H3, port of the old
    ``_mem0_overrides_from_block``): ``configure_mem0._apply_overrides`` patches by
    dotted path, so a nested CLI spelling
    (``rllm.mem0.overrides.vector_store.config.host=x``) passed through raw would
    REPLACE the whole vector_store block with a fragment — and a replaced embedder
    block loses ``provider``, so ``_inject_embedder_env`` bails and embedding
    traffic silently falls onto the chat endpoint.
    """
    from omegaconf import OmegaConf

    mem0_block = OmegaConf.select(config, "rllm.mem0", default={}) or {}
    raw = mem0_block.get("overrides", None)
    overrides: dict = {}
    if raw:
        container = (
            OmegaConf.to_container(raw, resolve=True) if OmegaConf.is_config(raw) else dict(raw)
        )

        def _walk(node, prefix: str) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    _walk(v, f"{prefix}.{k}" if prefix else str(k))
            else:
                overrides[prefix] = node

        _walk(container, "")
    return {
        "use_mock": bool(mem0_block.get("use_mock", False)),
        "config_path": mem0_block.get("config_path", None),
        "overrides": overrides or None,
    }


def _reward_overrides_from_yaml(config, *, judge_wired: bool) -> dict:
    """Reward overrides + the USE_JUDGE_OUTCOME three guards (M3 + anchor log).

    Port of the old entry (``train_memory_agent.py:329-387``):
    * ``exclude_categories`` comes from ``rllm.env.env_args`` (mem0-aligned
      default ``[5]``; explicit null → keep all);
    * ``use_judge_outcome`` is STRICT-parsed (never bare truthy);
    * the resolved reward outcome anchor is logged at startup (operator
      verification handle: critic/score≈avg_f1 ⇒ still on F1);
    * ``use_judge_outcome=true`` without a wired judge raises at startup instead
      of degrading into per-episode silent ERRORs under raise_on_error=false.
    """
    from omegaconf import OmegaConf

    rd = OmegaConf.select(config, "rllm.reward", default=None)
    overrides: dict = dict(OmegaConf.to_container(rd, resolve=True)) if rd is not None else {}

    raw_exclude = OmegaConf.select(config, "rllm.env.env_args.exclude_categories", default=[5])
    overrides["exclude_categories"] = (
        [] if raw_exclude is None else [int(c) for c in raw_exclude]
    )

    use_judge_outcome = _parse_strict_bool(
        overrides.get("use_judge_outcome", False), key="rllm.reward.use_judge_outcome"
    )
    overrides["use_judge_outcome"] = use_judge_outcome
    logger.info(
        "reward outcome anchor: %s",
        "avg_A_strict (graded judge, denominator=n_scored)" if use_judge_outcome else "avg_f1",
    )
    if use_judge_outcome and not judge_wired:
        raise ValueError(
            "rllm.reward.use_judge_outcome=true requires rllm.reward_judge.enabled=true "
            "(no graded judge is wired, so A(q) would never be computed — under "
            "raise_on_error=false this would surface as every episode silently ERRORing)."
        )
    return overrides


def main() -> None:  # pragma: no cover — box-only
    import hydra

    @hydra.main(config_path="../configs", config_name="memory_grpo_unified", version_base=None)
    def _entry(config) -> None:
        run_training(config)

    _entry()


if __name__ == "__main__":  # pragma: no cover
    main()
