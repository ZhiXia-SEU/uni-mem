"""Phased GRPO entry — alternating ingest/query training.

Sibling of ``train_memory_agent.py``. It REUSES that entry's pure helpers by
import (answerer/judge/w-probe builders, reward/runtime/mem0 override parsers,
manifest verification, the commit-mode guard) and only diverges in:

- reading the ``rllm.phased.*`` block + ``guard_phased_config``;
- building ``PhasedMemoryAgentWorkflow`` via ``build_phased_workflow_args`` (which
  injects ``env_class=PhasedAgenticMemoryEnv`` + the phased knobs);
- always using ``build_phased_launcher`` whose two-phase ``generate_episodes``
  (re)builds the frozen shared pool before each query block, and writing the
  static ni/nq/prefix into the cross-episode ``Store`` (Ray-serialised by value
  into the backend actor — NO env-var forwarding).

Phased training is alternating-only: ``alt_ingest_steps`` ingest steps then
``alt_query_steps`` query steps. The pure ``guard_phased_config`` is unit-tested
locally; ``run_training_phased`` / ``main`` import rllm and run on the A800 only.
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


class PhasedConfigError(RuntimeError):
    """Raised when the ``rllm.phased.*`` block is inconsistent (fail-loud before GPU)."""


def guard_phased_config(
    *,
    commit_mode: str,
    use_judge_outcome: bool,
    alt_ingest_steps: int,
    alt_query_steps: int,
) -> None:
    """Fail-loud validation of the phased config (mirrors ``guard_commit_mode``).

    * phased training REQUIRES ``commit_mode=per_event_judge`` (the per-event judge
      commit is how ingest/query credit is separated) AND ``use_judge_outcome``
      (A_fixed / A_agentic are judge verdicts — without the judge they're all-None
      and nothing commits);
    * both ratio legs must be >= 1.
    """
    if commit_mode != "per_event_judge":
        raise PhasedConfigError(
            f"phased training requires rllm.credit.commit_mode=per_event_judge "
            f"(got {commit_mode!r}): per-event-judge commit is how ingest vs query "
            "credit is separated."
        )
    if not use_judge_outcome:
        raise PhasedConfigError(
            "phased training requires rllm.reward.use_judge_outcome=true: A_fixed / "
            "A_agentic are judge verdicts — all-None without the judge outcome anchor."
        )
    if int(alt_ingest_steps) < 1 or int(alt_query_steps) < 1:
        raise PhasedConfigError(
            f"alternating requires alt_ingest_steps>=1 and alt_query_steps>=1 "
            f"(got {alt_ingest_steps}:{alt_query_steps})."
        )


def _phased_cfg(config) -> dict:
    """Read the ``rllm.phased.*`` block with defaults (matches the yaml block)."""
    from omegaconf import OmegaConf

    blk = OmegaConf.select(config, "rllm.phased", default=None) or {}
    from ..trainer.pool_build_retry import pool_retry_config

    return {
        **pool_retry_config(blk),
        "report_agentic_query": bool(blk.get("report_agentic_query", False)),
        "alt_ingest_steps": int(blk.get("alt_ingest_steps", 1)),
        "alt_query_steps": int(blk.get("alt_query_steps", 1)),
        "pool_run_id_prefix": str(blk.get("pool_run_id_prefix", "pool")),
    }


def run_training_phased(config, *, env_class: Any | None = None) -> None:  # pragma: no cover — box-only (needs rllm/verl)
    """Assemble and launch a phased GRPO run. Imports rllm; A800 only."""
    from omegaconf import OmegaConf

    from uni_mem.harness.builder import build_harness
    from uni_mem._shim import Store
    from uni_mem.trainer.grouping import make_grouping_hook
    from uni_mem.tools.mem0_factory import Mem0Factory
    from uni_mem.workflow.phased_build_args import build_phased_workflow_args
    from uni_mem.workflow.phased_workflow import PhasedMemoryAgentWorkflow

    # Reuse the stock entry's helpers verbatim (import, don't copy).
    from uni_mem.entry.train_memory_agent import (
        DEFAULT_HARNESS_VERSION,
        _check_superseded_render,
        _maybe_build_answerer,
        _maybe_build_reward_judge,
        _maybe_build_w_probe,
        _maybe_truncation_probe_config,
        _mem0_config_from_yaml,
        _parse_strict_bool,
        _reward_overrides_from_yaml,
        _runtime_overrides_from_yaml,
        guard_commit_mode,
        guard_no_yaml_workflow_args,
        verify_harness_binding,
    )

    guard_no_yaml_workflow_args(config)

    phased = _phased_cfg(config)
    harness_version = str(
        OmegaConf.select(config, "rllm.env.harness_version", default=DEFAULT_HARNESS_VERSION)
    )

    answerer = _maybe_build_answerer(config)
    reward_judge = _maybe_build_reward_judge(config)
    w_probe = _maybe_build_w_probe(config)

    reward_overrides = _reward_overrides_from_yaml(config, judge_wired=reward_judge is not None)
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

    ckpt_path = OmegaConf.select(config, "actor_rollout_ref.model.path", default=None)
    status = verify_harness_binding(built, ckpt_path)
    logger.info("harness binding check: %s (version=%s)", status, harness_version)

    commit_mode = guard_commit_mode(
        str(OmegaConf.select(config, "rllm.credit.commit_mode", default="per_event_judge")),
        use_judge_outcome=bool(reward_overrides.get("use_judge_outcome")),
    )
    guard_phased_config(
        commit_mode=commit_mode,
        use_judge_outcome=bool(reward_overrides.get("use_judge_outcome")),
        alt_ingest_steps=phased["alt_ingest_steps"],
        alt_query_steps=phased["alt_query_steps"],
    )
    logger.info(
        "phased training (alternating): report_agentic_query=%s ratio=%d:%d",
        phased["report_agentic_query"],
        phased["alt_ingest_steps"], phased["alt_query_steps"],
    )

    from rllm.data import DatasetRegistry  # type: ignore

    train_name = os.environ.get("RL4MEM_TRAIN_DATASET", "locomo")
    train_ds = DatasetRegistry.load_dataset(train_name, "train")
    val_ds = DatasetRegistry.load_dataset("locomo", "test")
    if train_ds is None or val_ds is None:
        raise RuntimeError(
            f"Dataset not registered (train={train_name!r}, val='locomo'). "
            "Run `python -m uni_mem.data.prepare_locomo` first."
        )

    mem0_config = _mem0_config_from_yaml(config)
    # Answer-wrong localization (OFF by default). Same contract as the solo entry:
    # requires commit_mode=per_event_judge + use_judge_outcome (both already pinned
    # by the phased launcher, so the guard is defensive).
    reanswer_localize = bool(
        OmegaConf.select(config, "rllm.credit.reanswer_localize", default=False)
    )
    if reanswer_localize and commit_mode != "per_event_judge":
        raise ValueError(
            "rllm.credit.reanswer_localize requires "
            "rllm.credit.commit_mode=per_event_judge."
        )
    # Query-side re-answer gating (OFF by default). Dual-stage evnext sets this
    # (with reanswer_localize FALSE) to gate the query-event reward off the re-answer
    # verdict. Requires per_event_judge + use_judge_outcome (both pinned).
    query_reanswer_gate = bool(
        OmegaConf.select(config, "rllm.credit.query_reanswer_gate", default=False)
    )
    if query_reanswer_gate and commit_mode != "per_event_judge":
        raise ValueError(
            "rllm.credit.query_reanswer_gate requires "
            "rllm.credit.commit_mode=per_event_judge."
        )
    if query_reanswer_gate and not reward_overrides.get("use_judge_outcome"):
        raise ValueError(
            "rllm.credit.query_reanswer_gate requires "
            "rllm.reward.use_judge_outcome=true."
        )
    if (reanswer_localize or query_reanswer_gate or (
        env_class is not None and env_class.__name__ == "PhasedEvIndexEnv"
    )) and answerer is None:
        raise ValueError(
            "phased attribution/evidence-index scoring requires "
            "rllm.external_answerer to be configured"
        )
    # Superseded-version recall (OFF by default): keep the text an update_memory
    # overwrites and hand it to the answerer alongside the current text, so a
    # correct write that was later clobbered isn't scored as a write miss.
    reanswer_include_superseded = bool(
        OmegaConf.select(config, "rllm.credit.reanswer_include_superseded", default=False)
    )
    superseded_keep_n = int(
        OmegaConf.select(config, "rllm.credit.superseded_keep_n", default=2)
    )
    _check_superseded_render(built, reanswer_include_superseded)
    # Dual-stage evnext ingest uses evidence-index scoring; enabling reanswer_localize
    # there would DOUBLE-book the ingest reward (evidence-index + ingest re-answer
    # attribution). Fail-loud so the two paths can't mix.
    if env_class is not None and env_class.__name__ == "PhasedEvIndexEnv" and reanswer_localize:
        raise ValueError(
            "PhasedEvIndexEnv (grpo_phased_evnext) ingest already scores by evidence "
            "index — rlLm.credit.reanswer_localize must stay OFF there (it would "
            "double-count the ingest reward). Use rllm.credit.query_reanswer_gate for "
            "the query-side gating instead."
        )
    workflow_args = build_phased_workflow_args(
        built,
        mem0_config=mem0_config,
        max_steps=runtime_overrides["max_steps"],
        report_agentic_query=phased["report_agentic_query"],
        alt_ingest_steps=phased["alt_ingest_steps"],
        alt_query_steps=phased["alt_query_steps"],
        pool_run_id_prefix=phased["pool_run_id_prefix"],
        commit_mode=commit_mode,
        reanswer_localize=reanswer_localize,
        query_reanswer_gate=query_reanswer_gate,
        reanswer_include_superseded=reanswer_include_superseded,
        superseded_keep_n=superseded_keep_n,
        env_class=env_class,
        truncation_probe_config=_maybe_truncation_probe_config(config),
    )

    store = Store()
    # Publish the STATIC phased knobs into the cross-episode Store BEFORE train():
    # the Store is Ray-serialised by value into the backend TaskRunner actor (same
    # proven channel as workflow_args + the global_step plumb), so the backend reads
    # ni/nq/prefix without any RL4MEM_ env-var forwarding. This is the single source
    # of truth for the phase schedule — the workflow ctor gets the same values via
    # workflow_args, and both compute an identical phase from the shared global_step.
    from uni_mem.trainer.phased_backend_ext import (
        STORE_ALT_INGEST_STEPS_KEY,
        STORE_ALT_QUERY_STEPS_KEY,
        STORE_POOL_PREFIX_KEY,
    )

    store.set(STORE_ALT_INGEST_STEPS_KEY, int(phased["alt_ingest_steps"]))
    store.set(STORE_ALT_QUERY_STEPS_KEY, int(phased["alt_query_steps"]))
    store.set(STORE_POOL_PREFIX_KEY, str(phased["pool_run_id_prefix"]))
    from ..trainer.pool_build_retry import STORE_POOL_RETRY_CONFIG_KEY, pool_retry_config

    store.set(STORE_POOL_RETRY_CONFIG_KEY, pool_retry_config(phased))
    rollout_n = int(OmegaConf.select(config, "rllm.rollout.n", default=8))
    drop_no_signal = _parse_strict_bool(
        OmegaConf.select(config, "rllm.credit.drop_no_signal_groups", default=False),
        key="rllm.credit.drop_no_signal_groups",
    )
    grouping_hook = make_grouping_hook(expected_n=rollout_n, drop_no_signal=drop_no_signal)

    # Alternating always needs pool coordination: the frozen shared pool must be
    # (re)built before each query block → the phased backend's two-phase
    # generate_episodes. Defer cleanup process-wide so a query sibling never tears
    # the shared pool down.
    Mem0Factory.set_defer_cleanup(True)
    from uni_mem.trainer.phased_launcher import build_phased_launcher

    launcher = build_phased_launcher(
        config,
        workflow_class=PhasedMemoryAgentWorkflow,
        workflow_args=workflow_args,
        train_dataset=train_ds,
        val_dataset=val_ds,
        store=store,
        traj_grouping_hook=grouping_hook,
    )
    launcher.train()


def main() -> None:  # pragma: no cover — box-only
    import hydra

    # Reuse the frozen unified config verbatim (no separate phased yaml): a config
    # inheriting it via `defaults` is impossible — unified carries an inline
    # `hydra.searchpath`, which Hydra rejects from any non-primary config
    # (memory_grpo_unified.yaml:38-44). The phased knobs live under `rllm.phased.*`,
    # read with Python defaults in `_phased_cfg` and supplied at CLI time
    # (`+rllm.phased.alt_ingest_steps=...`) by the wrapper — so the production
    # config is neither duplicated nor polluted.
    @hydra.main(config_path="../configs", config_name="memory_grpo_unified", version_base=None)
    def _entry(config) -> None:
        run_training_phased(config)

    _entry()


if __name__ == "__main__":  # pragma: no cover
    main()
