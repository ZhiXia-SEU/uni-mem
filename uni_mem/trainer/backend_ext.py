"""``MemoryVerlBackend`` — VerlBackend subclass carrying two rl4memory seams.

Injected in place of the stock ``VerlBackend`` by ``trainer/launcher.py`` (the
launcher hardcodes ``backend_cls=VerlBackend`` at ``verl_launcher.py:85``, so a
subclass needs a custom launcher — everything else flows through ``**kwargs``).

Seam 1 — **global_step plumb (R-5)**. The QA-resampling determinism the old
``resample_patch`` provided needs each rollout to know the trainer's global_step,
but ``UnifiedWorkflowEngine.set_training_step`` stores it on the engine and does
NOT forward it into ``workflow.run`` (``unified_workflow_engine.py:85-95``). We
override ``generate_episodes`` (``verl_backend.py:399``) to copy the engine's
``current_step`` into the shared cross-episode ``Store`` under
``STORE_GLOBAL_STEP_KEY`` right before the workflows run; ``MemoryAgentWorkflow``
reads it from ``self.store`` to seed ``_rl_resample_key``. All n siblings of one
prompt then draw the same QA subset (seeded by ``conversation_id`` + step), fresh
each step — exactly the old contract, via a sanctioned store write instead of a
monkeypatch.

Seam 2 — **compute_advantages override**. Two tiers:
(a) **replay-buffer dump (H6/G3, wired)**: after ``super().compute_advantages``
finalizes rewards + GRPO advantages, dump an old-format ``CreditContext`` JSONL
buffer when ``RL4MEM_CREDIT_DUMP_DIR`` is set (``credit_dump.py``) — the G3
old-vs-new parity gate and the P6 ``offline_validate`` check consume it.
(b) **per-row credit (R-3, E3 tier; SCAFFOLD)**: the ``uni_mem.rl.credit``
strategies compute per-row advantages from a whole-batch ``CreditContext``
(``assign(ctx) -> {row_index: advantage}``), which the scalar grouping/estimator
seam cannot express — same override, writes ``batch.batch["advantages"]`` per
row. Wiring it fully is deferred with E3 (the doc's own sequencing).

NOTE: this module imports rllm/verl at construction time, so it CANNOT run on the
local Mac — only static checks + the extracted pure helpers below are exercised
locally. ``resolve_global_step`` and ``STORE_GLOBAL_STEP_KEY`` are kept import-free
and unit-tested; the class body is validated on the A800 (P4/A2).
"""
from __future__ import annotations

import logging
import os

# Single source of truth for the store key — the side-effect-free ``keys`` leaf
# module (the workflow re-exports the same constant), so writer and reader can
# never drift and this import stays free of memory_workflow's import-time
# side effects, as the docstring above promises.
from ..workflow.keys import STORE_GLOBAL_STEP_KEY, VALIDATE_FIELD

logger = logging.getLogger(__name__)


def stamp_validation_episodes(episodes, is_validation: bool):
    """Stamp ``VALIDATE_FIELD`` onto each episode's metadata when the batch is a
    validation batch. Pure / import-free; called by ``generate_episodes``.

    This is the AUTHORITATIVE validation channel for the H8 grouping gate: the
    trainer passes ``is_validation`` explicitly into ``generate_episodes``
    (unified_trainer.py:823), so stamping here cannot miss — unlike the
    workflow-side task stamp, whose delivery rides a three-hop latch chain
    (run() copy → self.task re-latch → postprocess ``episode.task``) that broke
    twice on-box (2026-07-19/20) before this channel was added. The task stamp
    is kept as a secondary channel / env-side QA-pool selector."""
    if not is_validation:
        return episodes
    for ep in episodes or []:
        try:
            meta = getattr(ep, "metadata", None)
            if isinstance(meta, dict):
                meta[VALIDATE_FIELD] = True
        except Exception:  # noqa: BLE001 — stamping must never break generation
            logger.warning("failed to stamp validation episode", exc_info=True)
    return episodes

# --- R-6 merge-regime drift monitor (M7, gap-audit) -------------------------
# batch/merge_compression_ratio = total agent steps / total emitted rows,
# written into trainer_state.metrics at stage 4 (verl_backend.py:450-459). With
# per-event trimming + Qwen3 thinking re-render, rows should NOT merge → ~1.0.
# If the model stops emitting <think>, the chat re-render becomes prefix-stable,
# rows silently merge and seq-mean loss weights drift (R-6). This is a CONTINUOUS
# monitor (checked every training step), not a one-off test.
MERGE_RATIO_MAX_ENV = "RL4MEM_MERGE_RATIO_MAX"
MERGE_RATIO_MIN_ENV = "RL4MEM_MERGE_RATIO_MIN"
MERGE_RATIO_STRICT_ENV = "RL4MEM_MERGE_RATIO_STRICT"
DEFAULT_MERGE_RATIO_MAX = 1.2
DEFAULT_MERGE_RATIO_MIN = 0.0

MERGE_RATIO_KEY = "batch/merge_compression_ratio"


class MergeRegimeDriftError(RuntimeError):
    """Raised in strict mode when the row-merge regime drifts past the bounds."""


# --- R-7 driver RSS monitor (L4, gap-audit) ----------------------------------
# This backend (and everything the unified trainer holds — episodes, DataProto
# rows padded to full width, the workflow pool) lives in ONE num_cpus=1 Ray
# TaskRunner actor. Long episodes × n_parallel_tasks make its RSS the R-7 risk
# surface; surface it per step as perf/driver_rss_gb (batch channel) and warn
# past a threshold.
DRIVER_RSS_WARN_ENV = "RL4MEM_DRIVER_RSS_WARN_GB"
DEFAULT_DRIVER_RSS_WARN_GB = 64.0
DRIVER_RSS_KEY = "perf/driver_rss_gb"


def driver_rss_gb() -> float | None:
    """Current process RSS in GiB. Linux: /proc/self/status VmRSS (current);
    fallback: getrusage peak (ru_maxrss is KB on Linux, BYTES on macOS). None
    when unmeasurable — never raises."""
    try:
        # Windows has neither /proc nor the POSIX resource module.  Prefer
        # psutil when available; it is also a reliable fallback on other hosts.
        try:
            import psutil

            return float(psutil.Process().memory_info().rss) / (1024.0**3)
        except (ImportError, OSError, AttributeError):
            pass
        try:
            with open("/proc/self/status", encoding="ascii", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return float(line.split()[1]) / (1024.0 * 1024.0)  # kB → GiB
        except OSError:
            pass
        import resource
        import sys

        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return peak / (1024.0**3)  # bytes → GiB
        return peak / (1024.0**2)  # kB → GiB
    except Exception:  # noqa: BLE001 — monitoring must never break training
        return None


def check_driver_rss(
    metrics: dict | None,
    global_step: int,
    *,
    rss_gb: float | None = None,
    warn_gb: float | None = None,
) -> str | None:
    """Record perf/driver_rss_gb into ``metrics`` (flows to the batch logging
    channel) and warn past ``RL4MEM_DRIVER_RSS_WARN_GB`` (default 64; 0 = warn
    off, metric still recorded). Returns the warning string when tripped."""
    if rss_gb is None:
        rss_gb = driver_rss_gb()
    if rss_gb is None:
        return None
    if isinstance(metrics, dict):
        metrics[DRIVER_RSS_KEY] = float(rss_gb)
    if warn_gb is None:
        warn_gb = float(os.environ.get(DRIVER_RSS_WARN_ENV, DEFAULT_DRIVER_RSS_WARN_GB))
    if warn_gb <= 0 or rss_gb <= warn_gb:
        return None
    msg = (
        f"DRIVER RSS HIGH (R-7): TaskRunner actor at {rss_gb:.1f} GiB (step "
        f"{global_step}, warn threshold {warn_gb} GiB). Episodes/DataProto rows "
        "are accumulating in the single driver actor — consider lowering "
        "n_parallel_tasks / TRAIN_BATCH or tightening transform max lengths."
    )
    logger.warning(msg)
    return msg


# --- E3 drop-tier stats (per_event*, grouping-hook counter drain) -------------
# drop_no_signal_groups (grouping.py) accumulates its per-call drop counts into
# a module-level dict; this seam drains them once per training step into
# trainer_state.metrics — the machine-readable twin of the [event-credit-drop]
# log line the a2e04b7 commit warning asks to watch alongside grad_norm (the
# dropped-step share is the token-share proxy driving the effective-lr jump).
CREDIT_DROP_GROUPS_KEY = "batch/credit_drop_groups"
CREDIT_DROP_STEP_FRAC_KEY = "batch/credit_drop_step_frac"
CREDIT_PARTIAL_GROUPS_KEY = "batch/n_partial_groups_dropped"


def check_drop_stats(
    metrics: dict | None,
    global_step: int,
    *,
    stats: dict | None = None,
) -> dict:
    """Drain the grouping hook's drop counters into ``metrics``.

    ``total_steps == 0`` means the drop tier never ran since the last drain
    (disabled, or a val-only interval) — omit the keys entirely rather than
    emit flat zeros, matching the "no signal → omit key" metric convention.
    A fully-dropped batch skips its own compute_advantages (trainer graceful
    skip), so its counts surface on the NEXT successful step's drain — the
    accumulate-then-drain contract in ``grouping.read_and_reset_drop_stats``.
    ``stats=`` is injectable for tests, mirroring ``check_driver_rss(rss_gb=)``.
    """
    if stats is None:
        from .grouping import read_and_reset_drop_stats

        stats = read_and_reset_drop_stats()
    total = int(stats.get("total_steps", 0) or 0)
    if isinstance(metrics, dict) and total > 0:
        metrics[CREDIT_DROP_GROUPS_KEY] = float(stats.get("dropped_groups", 0))
        metrics[CREDIT_DROP_STEP_FRAC_KEY] = float(stats.get("dropped_steps", 0)) / total
        if int(stats.get("partial_groups_dropped", 0) or 0) > 0:
            metrics[CREDIT_PARTIAL_GROUPS_KEY] = float(stats.get("partial_groups_dropped", 0))
    return stats


# --- QA cross-sibling signal stats (per_event*, grouping-hook counter drain) ---
# How many QAs per prompt did the n sibling rollouts actually DISAGREE on
# (reward varies across siblings → non-zero GRPO advantage), and how many were
# measured at all. The saturation dashboard for the judge-outcome reward: when
# qa_signal_groups → 0 while qa_measured_groups stays flat, siblings answer
# every QA identically and the batch carries no learning signal (the same
# regime the [event-credit-drop] warning flags). Val batches surface the same
# two numbers per-source via episode.metrics stamping in the grouping hook
# (val/{source}/qa_signal_groups) — the val loop harvests AFTER the transform,
# whereas the train batch/* harvest runs BEFORE it, hence this drain seam.
QA_SIGNAL_GROUPS_KEY = "batch/qa_signal_groups"
QA_MEASURED_GROUPS_KEY = "batch/qa_measured_groups"


def check_qa_signal_stats(
    metrics: dict | None,
    global_step: int,
    *,
    stats: dict | None = None,
) -> dict:
    """Drain the grouping hook's QA-signal counters into ``metrics`` as
    per-task MEANS (avg #QA-groups with cross-sibling disagreement / avg
    #measured QA-groups, per prompt). ``n_tasks == 0`` (episode tier or no
    training grouping ran) → omit the keys. Same accumulate-then-drain and
    ``stats=`` injectability contract as ``check_drop_stats``."""
    if stats is None:
        from .grouping import read_and_reset_qa_signal_stats

        stats = read_and_reset_qa_signal_stats()
    n_tasks = int(stats.get("n_tasks", 0) or 0)
    if isinstance(metrics, dict) and n_tasks > 0:
        metrics[QA_SIGNAL_GROUPS_KEY] = float(stats.get("signal_groups", 0)) / n_tasks
        metrics[QA_MEASURED_GROUPS_KEY] = float(stats.get("measured_groups", 0)) / n_tasks
    return stats


def check_merge_ratio(
    metrics: dict | None,
    global_step: int,
    *,
    ratio_max: float | None = None,
    ratio_min: float | None = None,
    strict: bool | None = None,
) -> str | None:
    """R-6 continuous monitor. Returns the warning string (already logged) when
    the ratio is out of bounds, None when fine or the metric is absent (the
    fully-async transform path does not compute it).

    Bounds default from env (``RL4MEM_MERGE_RATIO_MAX``/``_MIN``); strict mode
    (``RL4MEM_MERGE_RATIO_STRICT=1``) raises instead of warning — off by default
    (killing a run mid-training on a monitoring metric is a deliberate opt-in).
    Pure / import-free of rllm so it is unit-testable locally.
    """
    if not metrics or MERGE_RATIO_KEY not in metrics:
        logger.debug("merge ratio metric absent at step %s; skipping R-6 check", global_step)
        return None
    ratio = float(metrics[MERGE_RATIO_KEY])
    if ratio_max is None:
        ratio_max = float(os.environ.get(MERGE_RATIO_MAX_ENV, DEFAULT_MERGE_RATIO_MAX))
    if ratio_min is None:
        ratio_min = float(os.environ.get(MERGE_RATIO_MIN_ENV, DEFAULT_MERGE_RATIO_MIN))
    if strict is None:
        strict = os.environ.get(MERGE_RATIO_STRICT_ENV, "").strip() in ("1", "true", "True")

    if ratio_min <= ratio <= ratio_max:
        return None
    msg = (
        f"MERGE REGIME DRIFT (R-6): batch/merge_compression_ratio={ratio:.4f} at "
        f"step {global_step} outside [{ratio_min}, {ratio_max}]. Rows are "
        "merging/breaking differently than the frozen regime — likely the model "
        "changed its <think> emission and the chat re-render became prefix-"
        "stable, silently shifting seq-mean loss weights. Audit the row regime "
        "before trusting this run."
    )
    if strict:
        raise MergeRegimeDriftError(msg)
    logger.warning(msg)
    return msg


def resolve_global_step(engine, trainer_state=None) -> int:
    """Best-effort read of the current training step for the QA-resample plumb.

    Prefers the workflow engine's ``current_step`` (set by ``set_training_step``
    right before ``generate_episodes``, ``unified_trainer.py:490``); falls back to
    ``trainer_state.global_step`` and finally 0. Pure / import-free so it is
    unit-testable without rllm.
    """
    step = getattr(engine, "current_step", None)
    if step is None and trainer_state is not None:
        step = getattr(trainer_state, "global_step", None)
    try:
        return int(step) if step is not None else 0
    except (TypeError, ValueError):
        return 0


def _make_backend_class():
    """Build ``MemoryVerlBackend`` lazily so importing this module doesn't require
    rllm/verl (keeps the pure helpers above importable on the local Mac)."""
    from rllm.trainer.verl.verl_backend import VerlBackend  # type: ignore

    class MemoryVerlBackend(VerlBackend):
        """VerlBackend that plumbs global_step into the workflow Store (R-5)."""

        name = "verl_rl4mem"

        def transform_to_backend_batch(self, trainer_state, **kwargs):
            from .training_view import training_state_view

            # The grouping hook filters groups, while upstream converts episodes.
            # Project final membership before allocating token tensors; retain the
            # full rollout in trainer_state for metrics and credit diagnostics.
            view = training_state_view(trainer_state)
            if view is not trainer_state and not view.episodes:
                raise ValueError("No retained training trajectories; trainer must skip this batch")
            return super().transform_to_backend_batch(view, **kwargs)

        async def generate_episodes(self, batch, agent_workflow_engine, is_validation: bool = False, **kwargs):
            # Write the current step into the shared Store BEFORE the pooled
            # workflows run, so MemoryAgentWorkflow._current_global_step() can seed
            # QA resampling deterministically across siblings. Training only —
            # validation uses the full QA pool (the workflow stamps _rl_validate).
            store = getattr(agent_workflow_engine, "store", None)
            if store is not None and not is_validation:
                step = resolve_global_step(agent_workflow_engine)
                try:
                    store.set(STORE_GLOBAL_STEP_KEY, int(step))
                except Exception:  # noqa: BLE001 — store hiccup must not abort generation
                    logger.warning("failed to write global_step to store", exc_info=True)
            episodes = await super().generate_episodes(
                batch, agent_workflow_engine=agent_workflow_engine, is_validation=is_validation, **kwargs
            )
            # Overlong guard: drop TRAINING episodes whose longest single row
            # would exceed verl's dynamic-batch token budget, BEFORE the packer's
            # ``rearrange_micro_batches`` assert crashes the step. Rewrites their
            # termination_reason to MAX_RESPONSE_LENGTH_EXCEEDED so compact_filtering
            # masks them at grouping (expected group size shrinks in lockstep — no
            # assert, no GroupSizeDegeneration). Count is surfaced as
            # batch/overlong_dropped in compute_advantages. Never raises.
            self._last_overlong_count = 0
            try:
                from .overlong_guard import OVERLONG_BUDGET_ENV, mark_overlong_episodes

                budget = int(os.environ.get(OVERLONG_BUDGET_ENV, "0") or 0)
                self._last_overlong_count = mark_overlong_episodes(
                    episodes, budget, is_validation=is_validation
                )
            except Exception:  # noqa: BLE001 — guard must never abort generation
                logger.warning("overlong guard failed; no episodes dropped", exc_info=True)
            # Authoritative validation stamp for the H8 grouping gate (n_val=1
            # per task by protocol must not trip the rollout.n sibling check).
            return stamp_validation_episodes(episodes, is_validation)

        # --- Seam 2a (H6/G3): replay-buffer dump, gated on RL4MEM_CREDIT_DUMP_DIR.
        # Runs AFTER super() so trajectory rewards AND GRPO advantages are final —
        # the same dump point the old credit_patch locked ("before assign(ctx),
        # full ctx WITH A_ep"). Never raises (guarded inside maybe_dump).
        # Also the R-6 continuous monitor (M7): merge_compression_ratio entered
        # trainer_state.metrics at stage 4, so it is readable here every step.
        async def compute_advantages(self, trainer_state, algorithm_config, **kwargs):
            await super().compute_advantages(trainer_state, algorithm_config, **kwargs)
            step = int(getattr(trainer_state, "global_step", 0) or 0)
            check_merge_ratio(getattr(trainer_state, "metrics", None), step)
            check_driver_rss(getattr(trainer_state, "metrics", None), step)
            check_drop_stats(getattr(trainer_state, "metrics", None), step)
            check_qa_signal_stats(getattr(trainer_state, "metrics", None), step)
            # Surface the overlong-episode drop count (from generate_episodes this
            # step) into the batch/* swanlab group. 0 when the guard is off/idle.
            metrics = getattr(trainer_state, "metrics", None)
            if isinstance(metrics, dict):
                from .overlong_guard import OVERLONG_DROPPED_KEY

                metrics[OVERLONG_DROPPED_KEY] = float(getattr(self, "_last_overlong_count", 0) or 0)
            from .credit_dump import maybe_dump_credit_context

            maybe_dump_credit_context(list(trainer_state.episodes or []), step)

        # --- E3-TODO — Seam 2b: per-row credit. Override point, not yet wired.
        # compute_advantages above would additionally build a CreditContext
        # (episodes_to_credit_context) and call
        # uni_mem.rl.credit.get_credit_assigner(strategy).assign(ctx), writing
        # batch.batch["advantages"] per row. Deferred with E3.

    return MemoryVerlBackend


def get_backend_class():
    """Return the ``MemoryVerlBackend`` class (built fresh on each call — no
    cache needed: the launcher calls this exactly once, inside the Ray actor
    where rllm/verl are importable).

    Also arms the swanlab local-dashboard prefix-grouping patch here: this call
    runs in the TaskRunner actor strictly before ``UnifiedTrainer`` is
    constructed (it's an argument expression), i.e. before ``swanlab.init``
    registers the LocalCallbacker in this process — the one moment we can fix
    new-gen swanlab's hardcoded ``section_name="default"`` (see
    ``swanlab_grouping_patch``). No-op on old swanlab; never raises."""
    from .swanlab_grouping_patch import arm_swanlab_local_grouping

    arm_swanlab_local_grouping()
    return _make_backend_class()
