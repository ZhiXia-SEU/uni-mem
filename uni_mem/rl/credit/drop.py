"""Row-drop planner for hard-deleting zero-advantage event rows before training.

When ``rllm.credit.drop_zero_advantage_events`` is on, the OLD stack's rllm seam
(``credit_patch._patched_generate_agent_steps``) called :func:`plan_row_drop`
(on the unified stack the row-drop seam is the deferred E3 scaffold in
``uni_mem/trainer/backend_ext.py``)
right after ``_transform_agent_steps`` builds the per-step batch — i.e. BEFORE
``old_log_prob`` / ``ref`` / ``compute_advantage`` / ``update_actor``, so the
dropped rows cost no forward passes at all.

Two invariants make the drop a precise no-op on the surviving rows' gradients,
not an approximation (see ``CreditAssigner.droppable_events`` for why the events
themselves are safe):

1. **Never drop a last-step row.** rllm computes the episode-level GRPO advantage
   on the ``is_last_step==True`` rows alone (one per rollout) and then broadcasts;
   deleting one would corrupt the group mean/std and KeyError the broadcast. So a
   last-step row is force-kept even if its event is in the droppable set.

2. **Rewrite ``repeat_counts`` in lockstep.** ``generate_agent_steps`` returns
   ``meta_info["repeat_counts"]`` = rows-per-episode in episode-major (idx-sorted)
   order; the caller does ``prompt_batch.sample_level_repeat(repeat_counts).union(
   step_rows)``, a positional row-by-row alignment. Drop rows without rewriting
   this and the union shape breaks. We recompute it from the surviving rows.

Pure Python (no rllm / torch / numpy) so it is fully unit-testable on the local
Mac. The caller passes plain Python lists pulled out of the DataProto's
non_tensor_batch; this module returns integer keep-indices for ``select_idxs``
plus the rewritten counts.
"""
from __future__ import annotations

from dataclasses import dataclass

from .context import make_event_key


@dataclass
class DropStats:
    """What the plan did — surfaced in the ``[event-credit]`` stdout marker."""

    total_rows: int
    kept_rows: int
    dropped_rows: int
    dropped_last_step_saved: int  # rows that were droppable-by-event but kept (is_last guard)
    episodes: int


def plan_row_drop(
    *,
    idxs,
    uids,
    event_types,
    event_indices,
    is_last_step,
    droppable_by_uid: dict[str, set[str]],
) -> tuple[list[int], list[int], DropStats]:
    """Plan which step rows survive and rewrite the per-episode repeat counts.

    All five row arrays are row-aligned, in the batch's native order (episode-major:
    episodes sorted by idx, each episode's steps in order — the order
    ``_transform_agent_steps`` emits and ``repeat_counts`` is computed against).

    Args:
        idxs: per-row rollout/episode id (``non_tensor_batch["idxs"]``).
        uids: per-row GRPO group key (``non_tensor_batch["uid"]``), shared by siblings.
        event_types: per-row "ingest"/"query" (``non_tensor_batch["event_type"]``).
        event_indices: per-row int event index (``non_tensor_batch["event_index"]``).
        is_last_step: per-row bool (``non_tensor_batch["is_last_step"]``).
        droppable_by_uid: ``uid -> set(event_key)`` the strategy declared droppable
            for that prompt group.

    Returns:
        ``(keep_indices, new_repeat_counts, stats)``:
          * ``keep_indices`` — row indices to pass to ``DataProto.select_idxs``.
          * ``new_repeat_counts`` — rows-per-episode in episode-major order, matching
            the surviving rows. Every episode keeps >= 1 row (its last step), so no
            entry is 0 and no rollout is dropped from its GRPO group.
          * ``stats`` — :class:`DropStats`.

    Raises:
        ValueError: if the row arrays disagree in length.
    """
    n = len(idxs)
    for name, arr in (
        ("uids", uids),
        ("event_types", event_types),
        ("event_indices", event_indices),
        ("is_last_step", is_last_step),
    ):
        if len(arr) != n:
            raise ValueError(f"row array {name} length {len(arr)} != idxs length {n}")

    keep_indices: list[int] = []
    # repeat_counts is episode-major; episodes appear as contiguous runs of equal
    # idx in the native order. Track surviving-row counts per episode in first-seen
    # order so the rewritten list matches that same episode ordering.
    episode_order: list[int] = []
    kept_per_episode: dict[int, int] = {}
    saved_last_step = 0

    for row in range(n):
        idx = int(idxs[row])
        if idx not in kept_per_episode:
            episode_order.append(idx)
            kept_per_episode[idx] = 0

        last = bool(is_last_step[row])
        ek = make_event_key(str(event_types[row]), int(event_indices[row]))
        droppable = ek in droppable_by_uid.get(str(uids[row]), ())

        if droppable and not last:
            continue  # hard-drop this row
        if droppable and last:
            saved_last_step += 1  # would drop by event, but last-step guard keeps it
        keep_indices.append(row)
        kept_per_episode[idx] += 1

    new_repeat_counts = [kept_per_episode[idx] for idx in episode_order]
    stats = DropStats(
        total_rows=n,
        kept_rows=len(keep_indices),
        dropped_rows=n - len(keep_indices),
        dropped_last_step_saved=saved_last_step,
        episodes=len(episode_order),
    )
    return keep_indices, new_repeat_counts, stats
