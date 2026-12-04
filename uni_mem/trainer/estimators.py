"""Custom advantage-estimator registration (R-3, optional per-role tier).

rllm's estimator contract (``advantage.py:25-60``) is **scalar-per-trajectory**:

    def estimator(rewards: list[np.ndarray], algorithm_config, **kwargs)
        -> tuple[advantages_by_group, returns_by_group]

``rewards`` is one 1-D array per ``TrajectoryGroup`` of a given ``group_role``;
the output must be aligned. ``kwargs`` carries ``traj_groups`` (the group objects,
for reading per-trajectory metadata). A custom estimator is routed to a role via
``traj_group_adv_estimator_map={role: name}`` on ``AgentTrainer``.

**Why the ladder mostly does NOT need a custom estimator.** The GRPO-compatible
tiers (episode_broadcast, per_event GRPO) get their per-event baseline purely from
*grouping* (``grouping.py``): one named trajectory per event → stock GRPO per
group. The ``uni_mem.rl.credit`` strategies that compute *per-row* advantages
from a whole-batch ``CreditContext`` (``assign(ctx) -> {row_index: advantage}``)
do NOT fit the scalar-per-trajectory contract and are handled by the
``VerlBackend.compute_advantages`` override in ``backend_ext.py`` instead.

So this module provides:
1. ``register_estimators()`` — idempotent registration of our custom rllm
   estimators. **Placement (M5, gap-audit)**: the registry is queried inside the
   VerlTaskRunner Ray actor (``advantage.py:219`` via ``unified_trainer.py:534``)
   and module-level registries do not cross processes — so the authoritative
   call site is ``workflow/memory_workflow.py`` at import time (the workflow
   module is always imported in that actor; same rationale as parser_fix / R-3).
   It is the ONLY call site — the entry's redundant driver-side extra call was
   removed (design review 2026-07-18).
2. ``event_reward_estimator`` — a reference custom estimator kept as a pure,
   locally-testable example of the contract: it is plain GRPO over the group's
   scalar rewards (identical to rllm's built-in), included so the registration
   path has something concrete to exercise in tests and so a real per-role
   estimator has a template. Not wired by default.
"""
from __future__ import annotations

import logging

from ..rl.credit.base import grpo_normalize

logger = logging.getLogger(__name__)

# Estimator names we own (kept as constants so the entry/config can't typo them).
EVENT_REWARD_ESTIMATOR = "rl4mem_event_reward"

_REGISTERED = False


def grpo_advantages_per_group(group_rewards, *, norm_by_std: bool = True, eps: float = 1e-6):
    """Pure GRPO advantage for one group's scalar rewards: ``(r - mean) / (std + eps)``.

    List-shaped thin wrapper over ``uni_mem.rl.credit.base.grpo_normalize``
    — the single in-repo implementation of the GRPO group math (sample std,
    ddof=1; degenerate group → all zeros), itself mirroring
    ``rllm.trainer.algorithms.rl_algo.calculate_grpo_advantages_per_group``.
    Bit-identical to the previous inline copy (same operation order); the verl
    formula cross-check in ``test_estimators_backend.py`` pins it.
    """
    normalized = grpo_normalize(
        {i: float(r) for i, r in enumerate(group_rewards)},
        norm_by_std=norm_by_std,
        eps=eps,
    )
    return [normalized[i] for i in range(len(normalized))]


def register_estimators() -> bool:
    """Register rl4memory custom advantage estimators with rllm (idempotent).

    Returns True if registration ran (or was already done), False when rllm is
    absent (local / eval) — so the entry can gate on it. Registering nothing but
    the reference estimator today; the GRPO-grouping tiers need no custom estimator.
    """
    global _REGISTERED
    if _REGISTERED:
        return True
    try:
        import numpy as np
        from rllm.trainer.algorithms.advantage import register_rllm_adv_estimator
    except Exception:  # noqa: BLE001 — rllm absent (local / eval): no-op
        return False

    @register_rllm_adv_estimator(EVENT_REWARD_ESTIMATOR)
    def _event_reward_estimator(rewards, algorithm_config, **kwargs):
        """Plain GRPO per group (reference template — identical to built-in GRPO).

        A real per-role variant would read ``kwargs['traj_groups']`` for per-event
        metadata. Kept trivial so it is provably a no-op vs GRPO until we need more.
        """
        norm = getattr(algorithm_config, "norm_adv_by_std_in_grpo", True)
        adv = [np.asarray(grpo_advantages_per_group(g, norm_by_std=norm)) for g in rewards]
        return adv, adv

    _REGISTERED = True
    logger.info("uni_mem estimators registered: %s", EVENT_REWARD_ESTIMATOR)
    return True


def is_registered() -> bool:
    try:
        from rllm.trainer.algorithms.advantage import RLLM_ADV_ESTIMATOR_REGISTRY
    except Exception:  # noqa: BLE001
        return False
    return EVENT_REWARD_ESTIMATOR in RLLM_ADV_ESTIMATOR_REGISTRY
