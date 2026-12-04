"""Validate that ``sync_config`` resolves unified GRPO values as intended.

The gate composes ``memory_grpo_unified.yaml``, runs the production
``sync_config``, and checks shared rllm/verl values plus required native pins.
Run it in an environment with rllm, verl, and Hydra installed.
"""
from __future__ import annotations

import sys

# Verl-native dotted paths and expected values after sync_config.
EXPECTED: dict[str, object] = {
    # Data.
    "data.max_prompt_length": 28000,
    "data.max_response_length": 8192,
    "data.train_batch_size": 4,
    # Rollout sampling.
    "actor_rollout_ref.rollout.temperature": 0.7,
    "actor_rollout_ref.rollout.val_kwargs.temperature": 0.0,
    "actor_rollout_ref.rollout.n": 8,
    "actor_rollout_ref.rollout.val_kwargs.n": 4,
    # algorithm
    "algorithm.adv_estimator": "grpo",
    "actor_rollout_ref.actor.clip_ratio_high": 0.28,
    "actor_rollout_ref.actor.loss_agg_mode": "seq-mean-token-sum",
    # trainer
    "trainer.total_epochs": 3,
}

# Native values that must survive config resolution.
EXPECTED_NATIVE: dict[str, object] = {
    # Dynamic batching.
    "actor_rollout_ref.actor.use_dynamic_bsz": True,
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": 35000,
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 1,
    # Save HF weights for evaluation while loading normal trainer state.
    "actor_rollout_ref.actor.checkpoint.save_contents": ["model", "optimizer", "extra", "hf_model"],
    "actor_rollout_ref.actor.checkpoint.load_contents": ["model", "optimizer", "extra"],
    "trainer.device": "cuda",
    "actor_rollout_ref.nccl_timeout": 3600,
}


def _resolve(config, path: str):
    from omegaconf import OmegaConf

    return OmegaConf.select(config, path)


def check(config) -> list[str]:
    """Return sync_config mismatches for a composed config (empty means pass)."""
    from rllm.trainer.verl.utils import sync_config

    sync_config(config)
    from omegaconf import OmegaConf

    OmegaConf.resolve(config)

    failures = []
    for path, want in {**EXPECTED, **EXPECTED_NATIVE}.items():
        got = _resolve(config, path)
        # Compare numeric values across int/float representations.
        ok = (got == want) or (
            isinstance(want, (int, float))
            and isinstance(got, (int, float))
            and float(got) == float(want)
        )
        if not ok:
            failures.append(f"{path}: got {got!r}, expected {want!r}")
    return failures


def main() -> int:  # pragma: no cover — box-only (needs rllm/verl/Hydra compose)
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    import os

    cfg_dir = os.path.join(os.path.dirname(__file__), "..", "configs")
    cfg_dir = os.path.abspath(cfg_dir)

    if GlobalHydra().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        config = compose(config_name="memory_grpo_unified")

    failures = check(config)
    if failures:
        print("G2 FAIL — sync_config resolved values do not match intent:")
        for f in failures:
            print("  -", f)
        return 1
    print(
        f"G2 PASS — all {len(EXPECTED) + len(EXPECTED_NATIVE)} values "
        "(shared + native pins) resolved as intended."
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
