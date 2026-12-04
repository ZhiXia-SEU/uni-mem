"""Episode → CreditContext adapter + gated replay-buffer dump (gap-audit H6).

The G3 gate (migration doc §7 P3) and the P6/A3 cutover check both need a replay
buffer: the old stack dumped its ``CreditContext`` from inside ``credit_patch``
(``_maybe_dump_context``, gated on ``RL4MEM_CREDIT_DUMP_DIR``); the unified stack
has no credit_patch, so this module is the new producer. ``MemoryVerlBackend``
calls :func:`maybe_dump_credit_context` right after ``compute_advantages`` — the
same dump point the old stack locked ("before ``assign(ctx)``, full ctx WITH
``A_ep``", ``replay.py`` module docstring): trajectory rewards AND the GRPO
episode advantages are final, per-row credit (E3) has not run.

Everything is read from committed Episode/Trajectory/Step objects:

* ``prompt_uid``  = ``episode.task_id`` (shared by the n GRPO siblings);
* ``idx``         = ``episode.rollout_idx`` (unique within the sibling group);
* per-QA signals  = the terminal step's ``info["metadata"]`` (the same
  ``memory_reward_fn`` payload the old gather read, ``credit_patch.py:176-219``);
* ``episode_advantage`` = the terminal step's ``advantage`` (stamped by
  ``collect_reward_and_advantage_from_trajectory_groups``);
* step rows       = one per step, ``event_key`` from the step info's
  ``event_type``/``event_index`` tags (``agentic_memory_env.py:679-680``),
  ``row_index`` = ``(f"{task_id}:{rollout_idx}:{traj.name}", step_i)`` — unique
  per row (replay.py tag-encodes tuples losslessly).

Known boundary vs the old producer: ``gold_answers``/``gold_evidence``/
``num_chunks`` were read best-effort off the LIVE env (``credit_patch.py:207-217``)
which the backend cannot reach — they stay empty here. No shipped strategy reads
them (old gather's own comment: "never required by the base strategies");
``offline_validate``'s gold column will show None for buffers from this producer.

Pure Python (lazy imports of ``uni_mem.rl.credit`` only) — locally testable.
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# Same env var the old stack used (scripts and docs reference it by name).
DUMP_DIR_ENV = "RL4MEM_CREDIT_DUMP_DIR"

# metadata key → RolloutSignals field (identical mapping to the old
# _gather_signals_by_idx; note per_qa_retrieved_memories → per_qa_retrieved).
_META_TO_SIGNAL = {
    "per_qa_f1": "per_qa_f1",
    "per_qa_em": "per_qa_em",
    "per_qa_retrieved_memories": "per_qa_retrieved",
    "per_qa_evidence_chunks": "per_qa_evidence_chunks",
    "per_qa_retrieved_chunks": "per_qa_retrieved_chunks",
    "per_qa_A": "per_qa_A",
    "per_qa_W": "per_qa_W",
    "per_qa_category": "per_qa_category",
}


def _terminal_metadata(trajectory) -> dict:
    """The terminal step's ``info["metadata"]`` dict ({} when absent)."""
    if not getattr(trajectory, "steps", None):
        return {}
    info = getattr(trajectory.steps[-1], "info", None)
    if not isinstance(info, dict):
        return {}
    meta = info.get("metadata")
    return meta if isinstance(meta, dict) else {}


def episodes_to_credit_context(episodes: list) -> Any:
    """Build a ``CreditContext`` from committed episodes (one SiblingGroup per
    ``task_id``). Episodes with no non-empty trajectory are skipped, mirroring the
    grouping seam's skip rules."""
    from uni_mem.rl.credit.context import (
        CreditContext,
        RolloutSignals,
        SiblingGroup,
        StepRow,
        make_event_key,
    )

    groups: dict[str, SiblingGroup] = {}
    for episode in episodes:
        trajectories = [t for t in getattr(episode, "trajectories", []) if getattr(t, "steps", None)]
        if not trajectories:
            continue
        task_id = str(episode.task_id)
        idx = int(getattr(episode, "rollout_idx", 0) or 0)
        group = groups.setdefault(task_id, SiblingGroup(prompt_uid=task_id, rollouts={}))

        # Signals: read once off the LAST trajectory's terminal metadata (on the
        # broadcast tier there is exactly one trajectory, name="episode"; per-event
        # commits share the episode-level terminal payload on their last event).
        meta = _terminal_metadata(trajectories[-1])
        sig = RolloutSignals(idx=idx, prompt_uid=task_id)
        for meta_key, field in _META_TO_SIGNAL.items():
            setattr(sig, field, list(meta.get(meta_key, []) or []))

        terminal_step = trajectories[-1].steps[-1]
        reward = getattr(trajectories[-1], "reward", None)
        if reward is None:
            reward = getattr(terminal_step, "reward", 0.0)
        sig.episode_reward = float(reward or 0.0)
        adv = getattr(terminal_step, "advantage", None)
        sig.episode_advantage = float(adv) if adv is not None else 0.0

        for traj in trajectories:
            # row_index must be UNIQUE per batch row (strategies key their output
            # by it) — the rollout idx goes into the tag, else the n siblings'
            # step_i collide and overwrite each other.
            row_tag = f"{task_id}:{idx}:{traj.name}"
            for step_i, step in enumerate(traj.steps):
                info = step.info if isinstance(getattr(step, "info", None), dict) else {}
                event_key = make_event_key(
                    str(info.get("event_type", "ingest")), int(info.get("event_index", 0) or 0)
                )
                sig.event_keys.append(event_key)
                group.step_rows.append(
                    StepRow(
                        row_index=(row_tag, step_i),
                        idx=idx,
                        event_key=event_key,
                        step_format=int(info.get("step_format", 0) or 0),
                    )
                )
        group.rollouts[idx] = sig

    return CreditContext(groups=list(groups.values()))


def maybe_dump_credit_context(episodes: list, global_step: int) -> str | None:
    """Dump one step's CreditContext when ``RL4MEM_CREDIT_DUMP_DIR`` is set.

    Never raises (a diagnostics dump must not break a training step); returns the
    written path or None (gate off / empty batch / failure).
    """
    dump_dir = os.environ.get(DUMP_DIR_ENV, "").strip()
    if not dump_dir:
        return None
    try:
        from uni_mem.rl.credit.replay import dump_context

        ctx = episodes_to_credit_context(list(episodes or []))
        if not ctx.groups:
            return None
        os.makedirs(dump_dir, exist_ok=True)
        path = os.path.join(dump_dir, f"credit_ctx_step{int(global_step):06d}.jsonl")
        dump_context(ctx, path)
        logger.info(
            "[credit-dump] step=%d groups=%d rows=%d -> %s",
            int(global_step),
            len(ctx.groups),
            sum(len(g.step_rows) for g in ctx.groups),
            path,
        )
        return path
    except Exception:  # noqa: BLE001 — dump must never break training
        logger.warning("[credit-dump] failed (non-fatal)", exc_info=True)
        return None
