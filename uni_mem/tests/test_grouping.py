"""Unit tests for the grouping hook (``trainer/grouping.py``).

Exercises the local reimplementation (rllm absent → ``_shim`` path): grouping by
``task_id:name`` for both tiers (episode_broadcast = one 'episode' traj/episode;
per_event = one traj per event key), reward propagation, and zero-step skipping.
"""
from __future__ import annotations

import pytest

from uni_mem._shim import Episode, Step, Trajectory, TrajectoryGroup


def _tc():
    """Transform config for the hook. On the box the REAL rllm hook runs and
    dereferences ``config.broadcast`` (transform.py:88) — None would crash it;
    under the shim the local reimplementation ignores the argument. Defaults are
    what the unified trainer uses (broadcast=True)."""
    try:
        from rllm.trainer.algorithms.config import TransformConfig

        return TransformConfig()
    except Exception:
        return None
from uni_mem.trainer.grouping import (
    GroupSizeDegenerationError,
    _build_groups_local,
    episode_broadcast_hook,
    make_grouping_hook,
    validate_trajectory_groups,
)


def _step(reward=0.0):
    from uni_mem._shim import ModelOutput

    mo = ModelOutput(content="x", prompt_ids=[1], completion_ids=[2], logprobs=[-0.1])
    s = Step.from_model_output(mo)
    s.reward = reward
    return s


def _episode(task_id, rollout_idx, trajs):
    ep = Episode(id=f"{task_id}:{rollout_idx}")
    ep.trajectories = trajs
    return ep


def test_episode_broadcast_groups_siblings_by_task_and_name():
    """4 siblings of one prompt, each one 'episode' trajectory → one group of 4."""
    episodes = [
        _episode("convA", i, [Trajectory(name="episode", reward=float(i), steps=[_step(i)])])
        for i in range(4)
    ]
    groups = episode_broadcast_hook(episodes, _tc(), None)
    assert len(groups) == 1
    g = groups[0]
    assert g.group_id == "convA:episode"
    assert g.task_id == "convA" and g.group_role == "episode"
    assert len(g.trajectories) == 4


def test_two_prompts_form_two_groups():
    episodes = []
    for conv in ("convA", "convB"):
        for i in range(2):
            episodes.append(
                _episode(conv, i, [Trajectory(name="episode", reward=1.0, steps=[_step(1.0)])])
            )
    groups = episode_broadcast_hook(episodes, _tc(), None)
    assert {g.group_id for g in groups} == {"convA:episode", "convB:episode"}
    assert all(len(g.trajectories) == 2 for g in groups)


def test_per_event_naming_groups_events_across_siblings():
    """Per-event tier: each sibling commits one traj per event key. Grouping by
    task_id:name puts event q0 across siblings in one group, q1 in another."""
    episodes = []
    for i in range(3):
        trajs = [
            Trajectory(name="q0", reward=float(i), steps=[_step(i)]),
            Trajectory(name="q1", reward=float(i) * 2, steps=[_step(i)]),
        ]
        episodes.append(_episode("convA", i, trajs))
    groups = episode_broadcast_hook(episodes, _tc(), None)
    by_id = {g.group_id: g for g in groups}
    assert set(by_id) == {"convA:q0", "convA:q1"}
    assert len(by_id["convA:q0"].trajectories) == 3
    assert len(by_id["convA:q1"].trajectories) == 3


def test_zero_step_trajectories_skipped():
    episodes = [
        _episode("convA", 0, [Trajectory(name="episode", reward=1.0, steps=[])]),  # dropped
        _episode("convA", 1, [Trajectory(name="episode", reward=1.0, steps=[_step(1.0)])]),
    ]
    groups = episode_broadcast_hook(episodes, _tc(), None)
    assert len(groups) == 1
    assert len(groups[0].trajectories) == 1  # the zero-step one was skipped


def test_missing_reward_propagated_from_last_step():
    """A group where trajectory.reward is None gets it filled from steps[-1].reward
    (R-5: broadcast advantage asserts non-None downstream)."""
    episodes = [
        _episode("convA", i, [Trajectory(name="episode", reward=None, steps=[_step(0.7)])])
        for i in range(2)
    ]
    groups = episode_broadcast_hook(episodes, _tc(), None)
    for traj in groups[0].trajectories:
        assert traj.reward == 0.7


def test_all_or_none_reward_assertion():
    """Mixed None/non-None trajectory rewards in one group is an error."""
    import pytest

    episodes = [
        _episode("convA", 0, [Trajectory(name="episode", reward=None, steps=[_step(0.5)])]),
        _episode("convA", 1, [Trajectory(name="episode", reward=1.0, steps=[_step(0.5)])]),
    ]
    with pytest.raises(AssertionError):
        episode_broadcast_hook(episodes, _tc(), None)


# ------------------------------------------------------- H8: group-size gate

def _siblings(task_id: str, n: int) -> list:
    return [
        _episode(task_id, i, [Trajectory(name="episode", reward=float(i), steps=[_step(i)])])
        for i in range(n)
    ]


def test_size_gate_detects_legacy_size1_degeneration():
    """The exact failure unified was chosen to avoid: per-rollout uuid keying →
    every group size 1 while siblings exist. Must raise, with the legacy hint."""
    episodes = _siblings("convA", 4)
    healthy = _build_groups_local(episodes, None)
    degenerated = [
        TrajectoryGroup(trajectories=[t], group_id=f"uuid{i}:episode")
        for i, t in enumerate(healthy[0].trajectories)
    ]
    with pytest.raises(GroupSizeDegenerationError, match="legacy per-rollout-uuid"):
        validate_trajectory_groups(episodes, degenerated, None)


def test_size_gate_detects_partial_group_loss():
    """A group silently missing one sibling (size n-1) must also raise."""
    episodes = _siblings("convA", 4)
    groups = _build_groups_local(episodes, None)
    groups[0].trajectories.pop()
    with pytest.raises(GroupSizeDegenerationError):
        validate_trajectory_groups(episodes, groups, None)


def test_size_gate_passes_healthy_batch():
    episodes = _siblings("convA", 4) + _siblings("convB", 4)
    groups = episode_broadcast_hook(episodes, _tc(), None)  # validates internally
    assert {g.group_id for g in groups} == {"convA:episode", "convB:episode"}


def test_expected_n_catches_task_id_fragmentation():
    """Data-level degeneration the recompute alone can't see: every sibling got a
    DIFFERENT task_id → sibling count 1 per task while rollout.n=4. The
    expected_n-pinned hook must raise."""
    episodes = []
    for i in range(4):
        episodes += _siblings(f"frag{i}", 1)
    hook = make_grouping_hook(expected_n=4)
    with pytest.raises(GroupSizeDegenerationError, match="rollout.n=4"):
        hook(episodes, _tc(), None)


def test_expected_n_passes_when_siblings_match():
    hook = make_grouping_hook(expected_n=4)
    groups = hook(_siblings("convA", 4), _tc(), None)
    assert len(groups) == 1 and len(groups[0].trajectories) == 4


# ------------------------- validation-batch stamp vs the rollout.n gate


def _stamp_validation(episodes):
    from uni_mem.workflow.keys import VALIDATE_FIELD

    for ep in episodes:
        ep.task = {VALIDATE_FIELD: True}
    return episodes


def test_expected_n_skipped_for_validation_batches():
    """Regression (landed on-box 2026-07-20, E2-1 首跑): validation rolls each
    task out n_val(=1) times by protocol — val_before_train with 6 val tasks
    crashed the expected_n=8 gate as 6-way "task fragmentation". A fully
    validation-stamped batch must pass the rollout.n gate (group-structure
    recompute still runs)."""
    episodes = _stamp_validation(
        [e for i in range(6) for e in _siblings(f"val{i}", 1)]
    )
    hook = make_grouping_hook(expected_n=8)
    groups = hook(episodes, _tc(), None)
    assert len(groups) == 6 and all(len(g.trajectories) == 1 for g in groups)


def test_expected_n_skipped_for_backend_metadata_stamp():
    """The AUTHORITATIVE channel (round 3 of the on-box saga): the backend stamps
    episode.metadata via stamp_validation_episodes at the exact point the
    trainer passes is_validation=True — no workflow latch chain involved. A
    metadata-stamped batch must pass the rollout.n gate even when episode.task
    carries no stamp."""
    from uni_mem.trainer.backend_ext import stamp_validation_episodes

    episodes = [e for i in range(6) for e in _siblings(f"mval{i}", 1)]
    for ep in episodes:
        assert not (isinstance(ep.task, dict) and ep.task)  # task channel empty
    stamp_validation_episodes(episodes, is_validation=True)
    hook = make_grouping_hook(expected_n=8)
    groups = hook(episodes, _tc(), None)
    assert len(groups) == 6

    # is_validation=False must be a no-op → gate still enforced.
    episodes2 = [e for i in range(6) for e in _siblings(f"t{i}", 1)]
    stamp_validation_episodes(episodes2, is_validation=False)
    with pytest.raises(GroupSizeDegenerationError, match="rollout.n=8"):
        hook(episodes2, _tc(), None)


def test_expected_n_still_enforced_without_stamp():
    """The stamp is the ONLY thing distinguishing val from the legacy size-1
    degeneration — unstamped size-1 batches must still raise."""
    episodes = [e for i in range(6) for e in _siblings(f"t{i}", 1)]
    hook = make_grouping_hook(expected_n=8)
    with pytest.raises(GroupSizeDegenerationError, match="rollout.n=8"):
        hook(episodes, _tc(), None)


def test_mixed_validation_stamp_raises():
    """Half-stamped batches are structurally impossible from the trainer (train
    and val transforms are separate calls) — treat as loud upstream anomaly
    rather than silently relaxing the gate."""
    stamped = _stamp_validation([e for i in range(2) for e in _siblings(f"v{i}", 1)])
    unstamped = [e for i in range(2) for e in _siblings(f"u{i}", 1)]
    hook = make_grouping_hook(expected_n=8)
    with pytest.raises(GroupSizeDegenerationError, match="mixed validation/training"):
        hook(stamped + unstamped, _tc(), None)


# ---------------------------------- E3 drop tier: drop_no_signal_groups


def _per_event_siblings(task_id: str, rewards_by_name: dict[str, list]) -> list:
    """n sibling episodes with per-event named trajectories.

    ``rewards_by_name`` maps event key → per-sibling reward list; a None entry
    means that sibling does not have the event (per-sibling absence, e.g. an
    unmeasured-A skip → legitimate smaller/singleton groups)."""
    n = max(len(v) for v in rewards_by_name.values())
    episodes = []
    for i in range(n):
        trajs = [
            Trajectory(name=name, reward=rewards[i], steps=[_step(rewards[i])])
            for name, rewards in rewards_by_name.items()
            if i < len(rewards) and rewards[i] is not None
        ]
        episodes.append(_episode(task_id, i, trajs))
    return episodes


def test_drop_removes_constant_and_singleton_groups():
    """Reward-constant groups (zero GRPO advantage everywhere) and size-1 groups
    (upstream gives baseline-free raw-reward advantage) are deleted; varying
    groups survive untouched."""
    from uni_mem.trainer.grouping import drop_no_signal_groups

    episodes = _per_event_siblings(
        "convA",
        {
            "q0": [1.0, 0.0, 1.0],        # varying → kept
            "i0": [0.0, 0.0, 0.0],        # constant (structural zero) → dropped
            "i1": [2.0, 2.0, 2.0],        # constant (all judged alike) → dropped
            "q1": [1.0, None, None],      # singleton → dropped
        },
    )
    groups = _build_groups_local(episodes, None)
    kept = drop_no_signal_groups(groups)
    assert {g.group_id for g in kept} == {"convA:q0"}
    assert len(kept[0].trajectories) == 3  # survivors untouched


def test_drop_hook_wiring_and_h8_gate_order():
    """make_grouping_hook(drop_no_signal=True): the H8 size gate validates the
    FULL pre-drop structure (fragmentation still raises), then zero-signal
    groups are dropped from the returned list (ids display-collapsed, see the
    collapse section below)."""
    episodes = _per_event_siblings(
        "convB", {"q0": [1.0, 0.0, 0.5], "i0": [0.0, 0.0, 0.0]}
    )
    hook = make_grouping_hook(expected_n=3, drop_no_signal=True)
    groups = hook(episodes, _tc(), None)
    assert {g.group_id for g in groups} == {"convB:q"}

    # gate order: a fragmented batch dies in validation BEFORE any drop.
    fragmented = [e for i in range(3) for e in _siblings(f"frag{i}", 1)]
    with pytest.raises(GroupSizeDegenerationError, match="rollout.n=3"):
        hook(fragmented, _tc(), None)


def test_drop_off_by_default_keeps_constant_groups():
    episodes = _per_event_siblings(
        "convC", {"q0": [1.0, 0.0, 0.5], "i0": [0.0, 0.0, 0.0]}
    )
    hook = make_grouping_hook(expected_n=3)
    groups = hook(episodes, _tc(), None)
    assert {g.group_id for g in groups} == {"convC:q", "convC:i"}
    assert len(groups) == 2  # both groups kept, ids display-collapsed only


def test_drop_skips_validation_batches():
    """A validation-stamped batch is reward-reporting, not gradient-bound — it
    must stay complete even with the drop switched on (n_val=1 singletons would
    otherwise ALL be dropped and val metrics would vanish)."""
    episodes = _stamp_validation(
        [e for i in range(4) for e in _siblings(f"val{i}", 1)]
    )
    hook = make_grouping_hook(expected_n=8, drop_no_signal=True)
    groups = hook(episodes, _tc(), None)
    assert len(groups) == 4  # all singleton val groups kept


def test_drop_all_zero_signal_returns_empty():
    """Whole batch constant → empty list; the unified trainer then skips the
    step gracefully (has_trajectory_groups=False short-circuit)."""
    episodes = _per_event_siblings(
        "convD", {"q0": [1.0, 1.0, 1.0], "i0": [0.0, 0.0, 0.0]}
    )
    hook = make_grouping_hook(expected_n=3, drop_no_signal=True)
    assert hook(episodes, _tc(), None) == []


# ------------------ per-event metric-role collapse (SwanLab display, 方案 C)


def test_collapse_rewrites_role_segment_only():
    """Direct fn: per-event ids collapse to the event class ("uuid:q3"→"uuid:q");
    group objects, membership and task_id untouched; 'episode' passes through."""
    from uni_mem.trainer.grouping import collapse_event_group_roles

    episodes = _per_event_siblings(
        "convA", {"q0": [1.0, 0.0], "q1": [0.5, 0.2], "i17": [0.0, 1.0]}
    )
    groups = _build_groups_local(episodes, None)
    before = {id(g): list(g.trajectories) for g in groups}
    out = collapse_event_group_roles(groups)
    assert out is groups and len(out) == 3  # q0/q1 stay SEPARATE group objects
    assert sorted(g.group_id for g in out) == ["convA:i", "convA:q", "convA:q"]
    assert {g.group_role for g in out} == {"q", "i"}
    assert all(g.task_id == "convA" for g in out)
    for g in out:
        assert g.trajectories == before[id(g)]  # membership untouched

    ep_groups = _build_groups_local(_siblings("convB", 2), None)
    collapse_event_group_roles(ep_groups)
    assert ep_groups[0].group_id == "convB:episode"  # non-event name: no-op


def test_hook_output_collapsed_and_h8_gate_sees_original_ids():
    """Full hook: the H8 gate validates the PRE-collapse per-event structure (no
    false mismatch), and the returned groups carry collapsed display roles while
    remaining separate GRPO groups."""
    episodes = _per_event_siblings(
        "convE", {"q0": [1.0, 0.0, 0.5], "q1": [0.2, 0.9, 0.4], "i0": [1.0, 0.0, 1.0]}
    )
    hook = make_grouping_hook(expected_n=3)
    groups = hook(episodes, _tc(), None)
    assert len(groups) == 3
    assert {g.group_id for g in groups} == {"convE:q", "convE:i"}
    assert all(len(g.trajectories) == 3 for g in groups)


def test_hook_collapse_applies_to_validation_batches():
    """Val batches skip the drop but still get the display collapse — the
    val/reward/* channel pools by the same group_role."""
    episodes = _stamp_validation(
        _per_event_siblings("val0", {"q0": [1.0], "i0": [0.0]})
    )
    hook = make_grouping_hook(expected_n=8, drop_no_signal=True)
    groups = hook(episodes, _tc(), None)
    assert len(groups) == 2  # n_val singletons all kept
    assert {g.group_id for g in groups} == {"val0:q", "val0:i"}


# --------------------------- drop-stats counter (drained by backend_ext)


def test_drop_stats_drain_and_reset():
    from uni_mem.trainer.grouping import (
        drop_no_signal_groups,
        read_and_reset_drop_stats,
    )

    read_and_reset_drop_stats()  # isolate from other tests' drop calls
    episodes = _per_event_siblings(
        "convF",
        {
            "q0": [1.0, 0.0, 1.0],    # varying → kept (3 steps)
            "i0": [0.0, 0.0, 0.0],    # constant → dropped (3 steps)
            "q1": [1.0, None, None],  # singleton → dropped (1 step)
        },
    )
    drop_no_signal_groups(_build_groups_local(episodes, None))
    stats = read_and_reset_drop_stats()
    assert stats == {"dropped_groups": 2, "dropped_steps": 4, "total_steps": 7}
    assert read_and_reset_drop_stats() == {
        "dropped_groups": 0, "dropped_steps": 0, "total_steps": 0,
    }


def test_drop_stats_accumulate_until_drained():
    """A fully-dropped batch skips its own compute_advantages (trainer graceful
    skip) — its counts must survive into the next successful step's drain."""
    from uni_mem.trainer.grouping import (
        drop_no_signal_groups,
        read_and_reset_drop_stats,
    )

    read_and_reset_drop_stats()
    all_constant = _per_event_siblings("convG", {"i0": [0.0, 0.0]})
    drop_no_signal_groups(_build_groups_local(all_constant, None))  # all dropped
    mixed = _per_event_siblings("convH", {"q0": [1.0, 0.0], "i0": [2.0, 2.0]})
    drop_no_signal_groups(_build_groups_local(mixed, None))
    stats = read_and_reset_drop_stats()
    assert stats == {"dropped_groups": 2, "dropped_steps": 4, "total_steps": 6}


# ---------------- QA cross-sibling signal stats (batch/qa_signal_groups)


def test_qa_signal_per_task_counts():
    """signal = q-groups whose sibling rewards DIFFER (≥2 members, max−min≥eps);
    measured = every q-group present; ingest groups and episode-tier ignored."""
    from uni_mem.trainer.grouping import qa_signal_per_task

    episodes = _per_event_siblings(
        "convA",
        {
            "q0": [1.0, 0.0, 1.0],    # varying → signal + measured
            "q1": [1.0, 1.0, 1.0],    # constant → measured only
            "q2": [1.0, None, None],  # singleton → measured only (no comparison)
            "i0": [1.0, 0.0, 1.0],    # ingest → not a QA, ignored
        },
    )
    per_task = qa_signal_per_task(_build_groups_local(episodes, None))
    assert per_task == {"convA": (1, 3)}
    # episode tier has no q-groups → empty map (metric keys omitted downstream)
    assert qa_signal_per_task(_build_groups_local(_siblings("convB", 2), None)) == {}


def test_qa_signal_train_counter_accumulates_and_drains():
    from uni_mem.trainer.grouping import read_and_reset_qa_signal_stats

    read_and_reset_qa_signal_stats()  # isolate from other tests
    episodes = _per_event_siblings("convI", {"q0": [1.0, 0.0], "q1": [0.5, 0.5]})
    episodes += _per_event_siblings("convJ", {"q0": [1.0, 1.0]})
    hook = make_grouping_hook(expected_n=2)
    hook(episodes, _tc(), None)
    stats = read_and_reset_qa_signal_stats()
    assert stats == {"signal_groups": 1, "measured_groups": 3, "n_tasks": 2}
    assert read_and_reset_qa_signal_stats() == {
        "signal_groups": 0, "measured_groups": 0, "n_tasks": 0,
    }


def test_qa_signal_val_batches_stamp_episode_metrics_not_counter():
    """n_val=4 protocol: a validation batch computes the same disagreement stats
    but surfaces them via episode.metrics (harvested AFTER the transform on the
    val path) — every sibling of a task carries that task's counts, and the
    train counter stays untouched."""
    from uni_mem.trainer.grouping import read_and_reset_qa_signal_stats

    read_and_reset_qa_signal_stats()
    episodes = _stamp_validation(
        _per_event_siblings(
            "valA",
            {"q0": [1.0, 0.0, 1.0, 0.0], "q1": [1.0, 1.0, 1.0, 1.0], "i0": [0.0] * 4},
        )
    )
    hook = make_grouping_hook(expected_n=8, drop_no_signal=True)
    hook(episodes, _tc(), None)
    for ep in episodes:
        assert ep.metrics["qa_signal_groups"] == 1.0
        assert ep.metrics["qa_measured_groups"] == 2.0
    assert read_and_reset_qa_signal_stats() == {
        "signal_groups": 0, "measured_groups": 0, "n_tasks": 0,
    }
