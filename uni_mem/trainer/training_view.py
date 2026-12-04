"""Project final trajectory-group membership onto the backend's episode input."""
from __future__ import annotations

from copy import copy

from .grouping import _validation_stamp_state


def training_state_view(state):
    """Keep rollout records intact while excluding rejected rows before allocation.

    Containers are copied, tensors/steps are not. Surviving trajectories must be
    the same objects used by advantage computation. Metrics remain shared with
    the caller so upstream transform/merge metrics are still recorded normally.
    """
    episodes = state.episodes
    groups = state.trajectory_groups
    if episodes is None or groups is None or _validation_stamp_state(episodes) == "all":
        return state

    retained = {}
    for group in groups:
        for trajectory in group.trajectories:
            if trajectory.uid in retained:
                raise ValueError(f"Duplicate retained trajectory UID: {trajectory.uid}")
            retained[trajectory.uid] = trajectory

    seen = set()
    projected = []
    before = 0
    for episode in episodes:
        kept = []
        for trajectory in episode.trajectories:
            before += 1
            if trajectory.uid not in retained:
                continue
            if trajectory.uid in seen or retained[trajectory.uid] is not trajectory:
                raise ValueError(f"Episode/group trajectory identity mismatch: {trajectory.uid}")
            seen.add(trajectory.uid)
            kept.append(trajectory)
        if kept:
            view = copy(episode)
            view.trajectories = kept
            projected.append(view)
    if seen != retained.keys():
        raise ValueError("Retained trajectory group contains UIDs absent from episodes")

    state.metrics.update({
        "batch/backend_trajs_before_filter": before,
        "batch/backend_trajs_after_filter": len(seen),
        "batch/backend_trajs_removed": before - len(seen),
    })
    view = copy(state)
    view.episodes = projected
    return view
