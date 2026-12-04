"""Trajectory grouping hooks for the credit ladder (R-3, GRPO-compatible tiers).

Context — how the unified path computes advantage:
``UnifiedTrainer`` calls ``traj_grouping_hook(episodes, transform_config,
compact_filtering_config) -> list[TrajectoryGroup]`` (``unified_trainer.py:507``),
then ``collect_reward_and_advantage_from_trajectory_groups`` runs the GRPO
estimator **per group** over the scalar ``trajectory.reward`` of each member and
writes ``step.advantage`` (``advantage.py:171-232``). Groups are keyed
``f"{task_id}:{trajectory.name}"`` — the n sibling rollouts of one prompt that
share a ``(task_id, name)`` form one GRPO comparison group.

That keying is the whole mechanism for the ladder's GRPO-compatible tiers:

- **episode_broadcast** (Phase-1 null baseline; E0–E2): the workflow commits ONE
  trajectory per episode, ``name="episode"``. Grouping by ``task_id:episode`` puts
  the n siblings in one group → GRPO gives each episode a scalar advantage,
  broadcast to all its rows by the transform (obs tokens masked out). This is what
  ``MemoryAgentWorkflow`` already produces, so **the stock default hook already
  handles it** — this module's ``episode_broadcast_hook`` is a thin, explicit
  re-export so the entry can name it and so we own a local-testable copy.

- **per_event GRPO** (E3, GRPO-compatible variant): the workflow commits ONE named
  trajectory PER EVENT (``name="q3"`` / ``name="i0"``, the credit event keys), each
  carrying that event's reward. The SAME ``task_id:name`` keying then groups event
  ``q3`` across all siblings → per-event GRPO baseline, no hook change needed. The
  per-event *commit* lives in the workflow (a variant), not here.

Anything **beyond scalar-per-trajectory** — per-token writes, row drops, the
``uni_mem.rl.credit`` strategies whose ``assign()`` returns ``{row_index:
advantage}`` — cannot go through this grouping/estimator seam (the estimator
contract is scalar in/out). Those need the ``VerlBackend.compute_advantages``
override in ``backend_ext.py`` (appendix_j option 3). This module deliberately
covers only the GRPO-compatible tiers.

Both hooks reuse rllm's own ``_default_traj_grouping_hook`` when rllm is present
(so behavior can't drift from upstream); a faithful local reimplementation runs
under ``_shim`` for unit tests.
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any

from .._shim import HAVE_RLLM, TrajectoryGroup
from ..workflow.keys import VALIDATE_FIELD

logger = logging.getLogger(__name__)


def _validation_stamp_state(episodes: list) -> str:
    """'all' | 'none' | 'mixed' — do the episodes carry a validation stamp?

    Two channels, either counts (per episode):
    1. ``episode.metadata[VALIDATE_FIELD]`` — the AUTHORITATIVE channel, stamped
       by ``backend_ext.stamp_validation_episodes`` right where the trainer
       hands over ``is_validation=True`` (cannot miss);
    2. ``episode.task[VALIDATE_FIELD]`` — the workflow's task stamp (also the
       env-side QA-pool selector), kept as a secondary channel.

    Needed because at the DATA level a validation batch (each task rolled out
    ``n_val=1`` times by protocol) is indistinguishable from the legacy task_id
    fragmentation the rollout.n gate exists to catch — only an explicit stamp
    can tell them apart."""
    stamped = 0
    for episode in episodes:
        meta = getattr(episode, "metadata", None)
        task = getattr(episode, "task", None)
        if (isinstance(meta, dict) and meta.get(VALIDATE_FIELD)) or (
            isinstance(task, dict) and task.get(VALIDATE_FIELD)
        ):
            stamped += 1
    if stamped == 0:
        return "none"
    return "all" if stamped == len(episodes) else "mixed"


def _build_groups_local(episodes: list, compact_filtering_config: Any = None) -> list:
    """Faithful reimplementation of rllm's ``_build_trajectory_groups``
    (``rllm/trainer/algorithms/transform.py:105-146``) for local tests.

    Groups by ``f"{task_id}:{trajectory.name}"``; skips zero-step trajectories and
    compact-masked episodes. Uses the ``_shim`` ``TrajectoryGroup``.
    """
    trajectories_by_name: dict[str, list] = defaultdict(list)
    metadata_by_name: dict[str, list] = defaultdict(list)

    for episode in episodes:
        termination_reason = getattr(episode, "termination_reason", None)
        if (
            compact_filtering_config is not None
            and hasattr(compact_filtering_config, "should_mask")
            and termination_reason is not None
            and compact_filtering_config.should_mask(termination_reason)
        ):
            continue
        task_id = episode.task_id
        for trajectory in episode.trajectories:
            if len(trajectory.steps) == 0:
                continue
            key = f"{task_id}:{trajectory.name}"
            trajectories_by_name[key].append(trajectory)
            metadata_by_name[key].append(
                {
                    "task_id": episode.task_id,
                    "rollout_idx": episode.rollout_idx,
                    "termination_reason": episode.termination_reason,
                    "is_correct": episode.is_correct,
                }
            )

    groups = []
    for name, trajectories in trajectories_by_name.items():
        groups.append(
            TrajectoryGroup(trajectories=trajectories, group_id=name, metadata=metadata_by_name[name])
        )
    return groups


def _propagate_rewards_local(groups: list) -> None:
    """Local mirror of ``_validate_and_propagate_rewards`` broadcast branch
    (``transform.py:88-97``): all-or-none trajectory reward per group; fill a
    missing one from the last step. Guards the R-5 invariant (broadcast advantage
    asserts ``reward is not None``)."""
    for group in groups:
        num_missing = sum(traj.reward is None for traj in group.trajectories)
        assert num_missing == 0 or num_missing == len(group.trajectories), (
            "Trajectories in a group must either ALL or NONE have a trajectory-level reward"
        )
        if num_missing > 0:
            for traj in group.trajectories:
                assert len(traj.steps) > 0, "Trajectory within a group must have at least one step"
                traj.reward = traj.steps[-1].reward


class GroupSizeDegenerationError(AssertionError):
    """GRPO group sizes do not match the sibling structure of the episodes.

    The exact failure unified was chosen to avoid: legacy HEAD grouped by a
    per-rollout uuid → every GRPO group had size 1 → verl set mean=0/std=1 →
    advantage == raw reward, no in-group baseline, and training silently burned
    GPUs with no signal (migration doc §2.1). This check is the A2① gate item —
    BLOCKING and permanently retained (two rllm generations have regressed here).
    """


def _expected_group_sizes(episodes: list, compact_filtering_config: Any = None) -> dict[str, int]:
    """Recompute the expected ``task_id:name`` → member-count map straight from
    the episodes, mirroring the upstream grouping's skip rules (compact-masked
    episodes and zero-step trajectories don't group)."""
    expected: dict[str, int] = defaultdict(int)
    for episode in episodes:
        termination_reason = getattr(episode, "termination_reason", None)
        if (
            compact_filtering_config is not None
            and hasattr(compact_filtering_config, "should_mask")
            and termination_reason is not None
            and compact_filtering_config.should_mask(termination_reason)
        ):
            continue
        for trajectory in episode.trajectories:
            if len(trajectory.steps) == 0:
                continue
            expected[f"{episode.task_id}:{trajectory.name}"] += 1
    return dict(expected)


def validate_trajectory_groups(
    episodes: list,
    groups: list,
    compact_filtering_config: Any = None,
    expected_n: int | None = None,
) -> None:
    """BLOCKING group-size validation (A2①) + one-line size histogram.

    * Every returned group's size must equal the sibling count recomputed from
      the episodes themselves — any upstream keying regression (the legacy
      size-1 degeneration) diverges here and raises instead of silently training
      without a baseline.
    * ``expected_n`` (the launcher's ``rllm.rollout.n``) additionally guards the
      data level: every task must appear with exactly n sibling episodes
      (catches task_id fragmentation upstream of grouping, which the recompute
      alone cannot see).
    """
    expected = _expected_group_sizes(episodes, compact_filtering_config)

    actual: dict[str, int] = {}
    for group in groups:
        gid = getattr(group, "group_id", None)
        # group_id is f"{task_id}:{name}" (uuid4 task ids carry no colon); fall
        # back to member metadata if an upstream ever changes the id format.
        if gid is None and getattr(group, "metadata", None):
            meta0 = group.metadata[0]
            gid = f"{meta0.get('task_id')}:?"
        actual[str(gid)] = len(group.trajectories)

    if actual != expected:
        only_expected = {k: v for k, v in expected.items() if actual.get(k) != v}
        only_actual = {k: v for k, v in actual.items() if expected.get(k) != v}
        multi_sibling = {k: v for k, v in expected.items() if v > 1}
        degenerated = bool(multi_sibling) and all(v == 1 for v in actual.values())
        hint = (
            " ALL groups came out size 1 while multi-sibling tasks exist — this is "
            "the legacy per-rollout-uuid GRPO degeneration (advantage would be raw "
            "reward, no baseline)."
            if degenerated
            else ""
        )
        raise GroupSizeDegenerationError(
            f"GRPO group sizes diverge from the episodes' sibling structure.{hint} "
            f"expected-but-mismatched={only_expected} actual-but-mismatched={only_actual}"
        )

    if expected_n is not None and int(expected_n) > 1:
        stamp = _validation_stamp_state(episodes)
        if stamp == "mixed":
            raise GroupSizeDegenerationError(
                "mixed validation/training episodes in one grouping call — cannot "
                "decide whether the rollout.n sibling gate applies; upstream is "
                "feeding two batch kinds through one transform."
            )
        if stamp == "all":
            # Validation protocol rolls each task out n_val(=1) times — sibling
            # counts are NOT rollout.n here BY DESIGN. The group-structure
            # recompute above already ran; only the data-level n gate is
            # inapplicable. (Landed on-box 2026-07-20: val_before_train with
            # val_batch_size=6 × n_val=1 crashed as 6-way "task fragmentation";
            # the debug smoke never runs val, so first real run was first hit.)
            logger.info(
                "GRPO grouping: validation batch (n_val protocol) — rollout.n sibling gate skipped"
            )
        else:
            siblings_per_task: dict[str, int] = defaultdict(int)
            for episode in episodes:
                siblings_per_task[str(episode.task_id)] += 1
            bad = {t: c for t, c in siblings_per_task.items() if c != int(expected_n)}
            if bad:
                raise GroupSizeDegenerationError(
                    f"Every task must carry exactly rollout.n={expected_n} sibling "
                    f"episodes (pre-mask); got {bad}. task_id fragmentation upstream "
                    "of grouping — GRPO groups would lose their baseline. "
                    "(validation stamp state: none — if this IS a validation batch, "
                    "neither the backend metadata stamp nor the task stamp arrived; "
                    "verify the checkout includes backend_ext.stamp_validation_episodes)"
                )

    sizes: dict[int, int] = defaultdict(int)
    for count in actual.values():
        sizes[count] += 1
    logger.info(
        "GRPO grouping: %d groups, size histogram %s",
        len(actual),
        dict(sorted(sizes.items())),
    )


def episode_broadcast_hook(
    episodes: list,
    transform_config: Any = None,
    compact_filtering_config: Any = None,
    *,
    expected_n: int | None = None,
) -> list:
    """Grouping hook for the episode_broadcast tier (== rllm's default behavior).

    Delegates to rllm's own ``_default_traj_grouping_hook`` on the box so grouping
    stays byte-identical to upstream; runs the local reimplementation otherwise.
    Either way the returned groups pass ``validate_trajectory_groups`` — the
    BLOCKING A2① size gate (see ``GroupSizeDegenerationError``).

    Because ``MemoryAgentWorkflow`` names its single trajectory ``"episode"``, and
    per-event variants name one trajectory per event key, this same hook serves
    BOTH GRPO-compatible tiers — the tier is chosen by how the workflow commits,
    not by swapping the hook.
    """
    if HAVE_RLLM:
        from rllm.trainer.algorithms.transform import _default_traj_grouping_hook

        groups = _default_traj_grouping_hook(episodes, transform_config, compact_filtering_config)
    else:
        groups = _build_groups_local(episodes, compact_filtering_config)
        _propagate_rewards_local(groups)
    validate_trajectory_groups(episodes, groups, compact_filtering_config, expected_n=expected_n)
    return groups


# --------------------------------------------------- E3 drop tier (per_event*)

NO_SIGNAL_EPS = 1e-9

# Module-level drop accumulator, drained once per training step by
# ``backend_ext.check_drop_stats`` (same num_cpus=1 TaskRunner actor, so a plain
# dict is safe). ACCUMULATED, not overwritten: when a batch loses ALL its groups
# the trainer skips the step before compute_advantages runs, so that grouping
# call's counts must survive until the next successful step's drain.
_DROP_STATS = {"dropped_groups": 0, "dropped_steps": 0, "total_steps": 0,
               "partial_groups_dropped": 0}


def read_and_reset_drop_stats() -> dict:
    """Drain the drop counters accumulated since the last drain.

    All-zero when ``drop_no_signal_groups`` never ran (drop disabled) — the
    caller uses ``total_steps == 0`` to tell "drop off" from "drop on, nothing
    dropped" and omits the metric keys entirely in the former case.
    """
    global _DROP_STATS
    out = dict(_DROP_STATS)
    # Preserve the historical three-key shape when no partial group was seen;
    # expose the new diagnostic counters only when they carry signal.
    if not out.get("partial_groups_dropped"):
        out.pop("partial_groups_dropped", None)
    _DROP_STATS = {"dropped_groups": 0, "dropped_steps": 0, "total_steps": 0,
                   "partial_groups_dropped": 0}
    return out


def drop_no_signal_groups(
    groups: list, *, expected_n: int | None = None, drop_constant: bool = True
) -> list:
    """Delete GRPO groups that provably carry zero learning signal (E3 drop tier).

    Runs AFTER grouping + the H8 size gate + upstream reward propagation (both
    hook paths guarantee every trajectory reward is non-None by here), and
    BEFORE the DataProto exists — a dropped group's rows are never built, so
    old_log_prob / ref / actor forwards are saved and its tokens stay out of
    the token-mean loss denominator (they would otherwise dilute the surviving
    rows' gradient; effective-lr jumps by kept/total token share when this is
    switched on — do not reuse a no-drop arm's lr by feel).

    Two rules, each an exact no-op on the surviving groups' advantages (groups
    are independent under the grouping-tier estimator):

    * **reward-constant group** (n≥2, max−min < eps): GRPO normalizes a constant
      group to all-zero advantages — pure denominator dilution. Covers both the
      structural case (per_event_judge ingest events no QA routes to → 0.0 for
      every sibling) and the behavioral case (all siblings judged alike).
    * **size-1 group**: upstream GRPO hands a singleton mean=0/std=1, i.e.
      advantage = RAW reward (``rl_algo.py:7-8``) — a baseline-free absolute
      signal (the exact degeneration the H8 gate exists to catch at batch
      level). Per-sibling event absence (early termination, unmeasured-A skip)
      makes orphan groups legitimate here, but training on them is noise.

    Training batches only — the caller guards on the validation stamp. Never
    raises; returns the kept groups (possibly empty: the unified trainer then
    skips the step gracefully, ``unified_trainer.py:521-522``).
    """
    kept: list = []
    dropped_groups = 0
    partial_groups_dropped = 0
    dropped_steps = 0
    total_steps = 0
    for group in groups:
        trajs = group.trajectories
        n_steps = sum(len(t.steps) for t in trajs)
        total_steps += n_steps
        rewards = [0.0 if t.reward is None else float(t.reward) for t in trajs]
        gid = str(getattr(group, "group_id", "") or "")
        # A masked event may leave only a subset of its original siblings. Keep
        # GRPO comparisons whole: drop the entire event group instead of allowing
        # a singleton/partial baseline. Do not apply this to episode-tier groups.
        is_event_group = bool(re.match(r"^[^:]+:[qi]\d+$", gid))
        if expected_n is not None and expected_n > 1 and is_event_group:
            if len(rewards) < expected_n:
                dropped_groups += 1
                partial_groups_dropped += 1
                dropped_steps += n_steps
                continue
        if drop_constant and (len(rewards) < 2 or (max(rewards) - min(rewards)) < NO_SIGNAL_EPS):
            dropped_groups += 1
            dropped_steps += n_steps
            continue
        kept.append(group)
    _DROP_STATS["dropped_groups"] += dropped_groups
    _DROP_STATS["dropped_steps"] += dropped_steps
    _DROP_STATS["total_steps"] += total_steps
    _DROP_STATS["partial_groups_dropped"] += partial_groups_dropped
    logger.info(
        "[event-credit-drop] groups %d -> %d (dropped %d), steps dropped %d/%d (%.1f%%)",
        len(groups),
        len(kept),
        dropped_groups,
        dropped_steps,
        total_steps,
        100.0 * dropped_steps / total_steps if total_steps else 0.0,
    )
    if groups and not kept:
        logger.warning(
            "[event-credit-drop] ALL %d groups were zero-signal (constant rewards / "
            "singletons) — no rows survive; the trainer will skip this step. Frequent "
            "hits mean the reward is saturated or degenerate (binary judge all-same "
            "across siblings) — check avg_A spread before burning more steps.",
            len(groups),
        )
    return kept


_EVENT_ROLE_RE = re.compile(r"^[qi]\d+$")
_QUERY_ROLE_RE = re.compile(r"^q\d+$")


# ------------------- QA cross-sibling signal stats (per_event* tiers, M-batch③)

# Same accumulate-then-drain contract as _DROP_STATS: backend_ext's
# check_qa_signal_stats drains once per successful training step; a batch whose
# step gets skipped keeps its counts alive until the next drain.
_QA_SIGNAL_STATS = {"signal_groups": 0, "measured_groups": 0, "n_tasks": 0}


def read_and_reset_qa_signal_stats() -> dict:
    """Drain the QA-signal counters accumulated since the last drain.

    ``n_tasks == 0`` → no per-event query groups seen (episode tier, or drop-in
    interval with no training grouping call) — the caller omits the metric keys.
    """
    global _QA_SIGNAL_STATS
    out = dict(_QA_SIGNAL_STATS)
    _QA_SIGNAL_STATS = {"signal_groups": 0, "measured_groups": 0, "n_tasks": 0}
    return out


def qa_signal_per_task(groups: list) -> dict[str, tuple[int, int]]:
    """Per task: how many QA (query-event) groups exist, and how many carry a
    cross-sibling learning signal.

    Returns ``task_id -> (signal_q_groups, measured_q_groups)`` where
    *measured* counts every ``q{i}`` group present (≥1 sibling committed it —
    under per_event_judge an unmeasured-A query is never committed, so presence
    ≡ measured), and *signal* counts those whose sibling rewards actually
    DIFFER (size ≥ 2 and max−min ≥ NO_SIGNAL_EPS) — the QAs where GRPO gets a
    non-zero advantage, i.e. "the n rollouts disagree on this QA". Tasks with
    no query groups (episode tier) are absent. Must run on PRE-drop,
    PRE-collapse groups: the drop deletes exactly the no-signal groups this is
    meant to count, and the collapse erases the per-event role indices.
    """
    per_task: dict[str, tuple[int, int]] = {}
    for group in groups:
        gid = getattr(group, "group_id", "") or ""
        task_id, sep, role = gid.partition(":")
        if not sep or not _QUERY_ROLE_RE.match(role):
            continue
        rewards = [0.0 if t.reward is None else float(t.reward) for t in group.trajectories]
        signal = len(rewards) >= 2 and (max(rewards) - min(rewards)) >= NO_SIGNAL_EPS
        s, m = per_task.get(task_id, (0, 0))
        per_task[task_id] = (s + (1 if signal else 0), m + 1)
    return per_task


def _stamp_qa_signal_metrics(episodes: list, per_task: dict[str, tuple[int, int]]) -> None:
    """VAL channel: write the per-task QA-signal counts onto every sibling's
    ``episode.metrics``. The trainer's val loop harvests ``episode.metrics``
    AFTER the transform (``unified_trainer.py:824`` → ``:833-839``), so a
    hook-time stamp surfaces as ``val/{source}/qa_signal_groups`` — the mean
    over episodes equals the mean over tasks because every task carries the
    same n_val sibling count. (The TRAIN ``batch/*`` harvest runs at stage 1,
    BEFORE the hook — hence the counter seam for training batches instead.)"""
    for ep in episodes:
        counts = per_task.get(str(getattr(ep, "task_id", "")))
        metrics = getattr(ep, "metrics", None)
        if counts is None or not isinstance(metrics, dict):
            continue
        signal, measured = counts
        metrics["qa_signal_groups"] = float(signal)
        metrics["qa_measured_groups"] = float(measured)


def collapse_event_group_roles(groups: list) -> list:
    """Collapse per-event group_id role segments to the event CLASS in place
    (``"uuid:q3"`` → ``"uuid:q"``, ``"uuid:i17"`` → ``"uuid:i"``).

    Display-layer only. Upstream keys its reward/advantage metrics by
    ``group.group_role`` (= ``group_id.split(":")[1]``, ``advantage.py:196,
    236-248``), so per-event commit names explode SwanLab into one chart per
    event index — an episode-LOCAL coordinate that isn't comparable across
    samples and drifts every step under QA resampling. Collapsing the role
    segment makes upstream natively pool raw rewards into exactly two stable
    classes (``reward/{q,i}/*``), on BOTH the train (``verl_backend.py:727``)
    and val (``unified_trainer.py:825``) channels, since both consume this
    hook's groups.

    Guarantees / constraints:
    * Group MEMBERSHIP is untouched — the GRPO estimator normalizes per group
      OBJECT (``rl_algo.py:6-18``), so advantages are byte-identical.
    * ``trajectory.name`` stays canonical (``q3``) — credit_dump / replay /
      the event-key convention never see this rewrite.
    * MUST run after ``validate_trajectory_groups`` (the H8 gate recomputes
      expected ids from ``task_id:name`` and would see a mismatch).
    * Non-event names ("episode") don't match and pass through — the
      episode_broadcast tier is a structural no-op here.
    * With the drop tier on, train-side ``reward/q/*`` pools SURVIVOR groups
      only (constant groups are already gone); the unbiased judge rate is
      ``batch/avg_A`` (collect_metrics channel, upstream of the drop). The
      val channel never drops and stays unbiased.
    """
    for group in groups:
        gid = getattr(group, "group_id", "") or ""
        task_id, sep, role = gid.partition(":")
        if sep and _EVENT_ROLE_RE.match(role):
            group.group_id = f"{task_id}:{role[0]}"
    return groups


def make_grouping_hook(expected_n: int | None = None, *, drop_no_signal: bool = False):
    """Build the entry-wired grouping hook, optionally pinning ``rollout.n``.

    With ``expected_n`` the validation additionally asserts every task carries
    exactly n sibling episodes (pre-mask) — the data-level fragmentation check
    the recompute alone cannot catch. The entry passes ``rllm.rollout.n``.

    With ``drop_no_signal`` (``rllm.credit.drop_no_signal_groups``, per_event*
    tiers) zero-signal groups are deleted after validation — TRAINING batches
    only: a validation-stamped batch (n_val protocol) is reward-reporting, not
    gradient-bound, and must stay complete. The stamp check mirrors the H8
    gate's ("all" → val; anything else → treat as training and drop).

    Finally ``collapse_event_group_roles`` rewrites per-event group_id role
    segments ("q3"→"q") so upstream's per-role metrics stay two stable classes
    instead of one chart per event index — see that function's docstring.

    The hook also computes the QA cross-sibling signal stats on the full
    validated (pre-drop, pre-collapse) group set: training batches accumulate
    into the counter ``check_qa_signal_stats`` drains; validation batches stamp
    the counts onto ``episode.metrics`` (→ ``val/{source}/qa_signal_groups``).
    """

    def hook(episodes: list, transform_config: Any = None, compact_filtering_config: Any = None) -> list:
        groups = episode_broadcast_hook(
            episodes, transform_config, compact_filtering_config, expected_n=expected_n
        )
        is_val = _validation_stamp_state(episodes) == "all"
        # QA cross-sibling signal stats — on the FULL validated group set
        # (pre-drop: the drop deletes exactly what this counts; pre-collapse:
        # the collapse erases the q{i} role indices).
        per_task = qa_signal_per_task(groups)
        if per_task:
            if is_val:
                _stamp_qa_signal_metrics(episodes, per_task)
            else:
                _QA_SIGNAL_STATS["signal_groups"] += sum(s for s, _ in per_task.values())
                _QA_SIGNAL_STATS["measured_groups"] += sum(m for _, m in per_task.values())
                _QA_SIGNAL_STATS["n_tasks"] += len(per_task)
        if not is_val:
            # Partial event groups are always dropped to preserve the sibling
            # baseline. Constant/singleton groups remain controlled by the
            # explicit drop_no_signal_groups switch.
            groups = drop_no_signal_groups(
                groups, expected_n=expected_n, drop_constant=drop_no_signal
            )
        # Unconditional (train AND val): metric-display collapse of per-event
        # roles; no-op on episode-tier names. Must stay after the H8 gate above.
        return collapse_event_group_roles(groups)

    return hook
