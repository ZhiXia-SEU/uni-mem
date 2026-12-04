"""Overlong-episode guard — drop episodes whose longest training row would blow
verl's dynamic-batch token budget, BEFORE they reach the packer's hard assert.

Why this exists
---------------
With ``use_dynamic_bsz=true`` verl packs variable-length rows into micro-batches
under a per-GPU token budget ``max_token_len = ppo_max_token_len_per_gpu ×
ulysses_sequence_parallel_size``. ``rearrange_micro_batches`` then asserts every
single row fits: ``max_token_len >= max_seq_len`` (verl
``seqlen_balancing.py``). A single row longer than the budget has no micro-batch
to live in — the packer cannot skip it, so it hard-crashes the whole step. The
row's GRPO advantage is already computed by then, and deleting one row would
desync the sibling-count check in ``grouping.validate_trajectory_groups`` (the
size-1 degeneration guard). So the ONLY self-consistent drop granularity is a
whole episode, via ``compact_filtering`` masking on ``termination_reason``.

What this does
--------------
Measure each episode's longest single training row (one row == one event, an
episode's ``trajectory.steps`` each carry a ``model_output`` with
``prompt_length``/``completion_length``). If the max exceeds the configured
budget, rewrite the episode's ``termination_reason`` to
``MAX_RESPONSE_LENGTH_EXCEEDED`` — a reason ``compact_filtering.should_mask``
already accepts (``mask_max_response_length_exceeded: true``), so the episode is
skipped at grouping and ``_expected_group_sizes`` shrinks in lockstep: no assert,
no group-structure divergence, no gradient contribution.

The budget is a fraction (< 1.0) of verl's own ``max_token_len`` so this guard
fires BEFORE the packer's assert — the assert measures the padded
``attention_mask`` width, which can be slightly larger than the summed token
lengths this guard reads, so we leave headroom (``OVERLONG_BUDGET_RATIO``).

Pure Python (``TerminationReason`` from ``.._shim`` re-exports the real rllm enum
on-box, a stub locally) — locally unit-testable without rllm/verl.
"""
from __future__ import annotations

import logging

from .._shim import TerminationReason

logger = logging.getLogger(__name__)

# Env var carrying the concrete token budget (int) the launcher derives from
# ``ppo_max_token_len_per_gpu × SP × OVERLONG_BUDGET_RATIO``. Absent / <=0 = OFF.
OVERLONG_BUDGET_ENV = "RL4MEM_OVERLONG_TOKEN_BUDGET"

# Batch-channel metric key for the per-step drop count (swanlab ``batch`` group).
OVERLONG_DROPPED_KEY = "batch/overlong_dropped"

# The mask-eligible reason we stamp. compact_filtering already masks it
# (mask_max_response_length_exceeded: true) and it is semantically honest — the
# row is over-length. Reusing it avoids touching rllm's should_mask table.
_OVERLONG_TERMINATION = TerminationReason.MAX_RESPONSE_LENGTH_EXCEEDED


def step_row_tokens(step) -> int:
    """Token length of the training row this step contributes.

    Prefer the rollout-reported ``model_output.prompt_length +
    completion_length`` (what verl actually packs); fall back to
    ``len(prompt_ids) + len(response_ids)`` when a step carries no model_output
    (e.g. a synthesized/terminal step). Returns 0 when nothing is measurable —
    a 0 can never trip an over-budget check, which is the safe default.
    """
    mo = getattr(step, "model_output", None)
    if mo is not None:
        p = getattr(mo, "prompt_length", 0) or 0
        c = getattr(mo, "completion_length", 0) or 0
        total = int(p) + int(c)
        if total > 0:
            return total
    # Fallback: token-id lists backfilled onto the step.
    p_ids = getattr(step, "prompt_ids", None) or []
    r_ids = getattr(step, "response_ids", None) or []
    return len(p_ids) + len(r_ids)


def episode_max_row_tokens(episode) -> int:
    """Longest single training row across all of an episode's trajectories.

    verl's assert fires on the MAX row, so the episode-level decision is driven
    by the max, not the sum: one over-budget event is enough to crash the step.
    """
    best = 0
    for traj in getattr(episode, "trajectories", None) or []:
        for step in getattr(traj, "steps", None) or []:
            n = step_row_tokens(step)
            if n > best:
                best = n
    return best


def episode_is_overlong(episode, budget: int) -> bool:
    """True iff the episode's longest row exceeds ``budget``. ``budget <= 0``
    disables the guard (returns False for every episode)."""
    if budget <= 0:
        return False
    return episode_max_row_tokens(episode) > budget


def mark_overlong_episodes(episodes, budget: int, *, is_validation: bool = False) -> int:
    """Stamp the mask-eligible termination reason on every overlong TRAINING
    episode; return the number stamped.

    * ``is_validation=True`` → no-op (validation batches don't train and follow a
      different sibling protocol; never touch them).
    * ``budget <= 0`` → no-op (guard off).
    * Never raises: a diagnostics/guard pass must not break generation. A
      malformed episode is counted as not-overlong and skipped.
    """
    if is_validation or budget <= 0 or not episodes:
        return 0
    dropped = 0
    for ep in episodes:
        try:
            if episode_is_overlong(ep, budget):
                ep.termination_reason = _OVERLONG_TERMINATION
                dropped += 1
        except Exception:  # noqa: BLE001 — guard must never break generation
            logger.warning("overlong guard failed to inspect an episode", exc_info=True)
    if dropped:
        logger.warning(
            "overlong guard: dropped %d episode(s) whose longest row exceeded "
            "budget=%d tokens (rewrote termination_reason=%s → compact_filtering "
            "masks them; not in GRPO update)",
            dropped,
            budget,
            _OVERLONG_TERMINATION,
        )
    return dropped
