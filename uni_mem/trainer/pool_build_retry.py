"""Pool retry configuration and the explicit all-filtered batch signal."""
from __future__ import annotations

import math

POOL_BUILD_TEMPERATURE_FIELD = "_pool_build_temperature"
STORE_POOL_RETRY_CONFIG_KEY = "rl4mem_phased_pool_retry_config"


class PoolBatchSkipped(RuntimeError):
    """No eligible query tasks remain; skip before grouping or actor updates."""


def pool_retry_config(block=None) -> dict:
    block = block or {}
    retries = block.get("pool_build_max_retries", 2)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError("pool_build_max_retries must be a nonnegative integer")
    temperatures = list(block.get("pool_build_retry_temperatures", [0.3, 0.5]))
    if len(temperatures) != retries:
        raise ValueError("pool_build_retry_temperatures must have pool_build_max_retries entries")
    if any(isinstance(t, bool) or not isinstance(t, (int, float))
           or not math.isfinite(t) or t <= 0 for t in temperatures):
        raise ValueError("pool_build_retry_temperatures must contain finite positive numbers")
    mode = str(block.get("pool_build_failure_mode", "retry_then_skip"))
    if mode not in ("retry_then_skip", "raise"):
        raise ValueError("pool_build_failure_mode must be retry_then_skip or raise")
    return {
        "pool_build_max_retries": retries,
        "pool_build_retry_temperatures": [float(t) for t in temperatures],
        "pool_build_failure_mode": mode,
    }


async def execute_pool_attempt(engine, task):
    """Use one engine attempt; the pool layer owns retries and forced cleanup.

    Called only at a quiescent batch boundary, before query tasks start. The
    upstream engine otherwise retries ERROR internally with the same temperature
    and the same partially written run_id. Restore its settings even on errors.
    """
    missing = object()
    retry_limit = getattr(engine, "retry_limit", missing)
    rollout = getattr(engine, "rollout_engine", None)
    validation = getattr(rollout, "is_validation", missing)
    try:
        if retry_limit is not missing:
            engine.retry_limit = 1
        return await engine.execute_tasks(
            [task], task_ids=[task["conversation_id"]], is_validation=True
        )
    finally:
        if retry_limit is not missing:
            engine.retry_limit = retry_limit
        if validation is not missing:
            rollout.is_validation = validation


def make_pool_skip_trainer(base):
    """Catch only the backend's explicit skip, before upstream handles episodes.

    End the batch coroutine explicitly; the outer fit loop retains ownership of
    counters, backend on_batch_end, logging and subsequent batches. This avoids
    relying on the installed rllm version's empty-episode handling.
    """
    class PoolSkipTrainer(base):
        async def _train_batch_async(self, batch, trainer_state, *args, **kwargs):
            try:
                return await super()._train_batch_async(batch, trainer_state, *args, **kwargs)
            except PoolBatchSkipped as exc:
                # A trainer state may be reused across batches. Do not leave the
                # preceding batch's episodes/groups accessible after this skip.
                trainer_state.episodes = []
                trainer_state.trajectory_groups = []
                trainer_state.backend_batch = None
                print(f"[phased] query training batch skipped: {exc}", flush=True)

    return PoolSkipTrainer
