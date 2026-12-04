"""Regression contracts for the retained-group backport from main 59c2c52.

Exercise real project grouping and both backend subclasses with a NumPy packing
double. This does not require vendor sources or claim to test actual veRL packing.
"""
from __future__ import annotations

import sys
from copy import copy
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from uni_mem._shim import Episode, ModelOutput, Step, Trajectory
from uni_mem.trainer import backend_ext, grouping
from uni_mem.trainer.estimators import grpo_advantages_per_group
from uni_mem.trainer.phased_backend_ext import _make_phased_backend_class
from uni_mem.trainer.training_view import training_state_view
from uni_mem.workflow.keys import VALIDATE_FIELD


def episodes_fixture(role="q"):
    episodes = []
    for sibling in range(8):
        trajectories = []
        for index in range(5):
            reward = float(sibling % 2) if index == 4 else float(index % 2)
            step = Step.from_model_output(ModelOutput(
                content="answer", prompt_ids=[1], completion_ids=[2, 3],
                logprobs=[-0.1, -0.2],
            ))
            step.reward = reward
            trajectories.append(Trajectory(
                uid=f"{sibling}-{index}", name=f"{role}{index}",
                reward=reward, steps=[step],
            ))
        episode = Episode(id=f"conv:{sibling}")
        episode.trajectories = trajectories
        episode.metrics = {"avg_A": 0.85, "num_answered": 100}
        episodes.append(episode)
    return episodes


class PackingBackend:
    """Episodes-first backend double: every supplied trajectory emits one row."""

    def transform_to_backend_batch(self, state, **kwargs):
        self.received_kwargs = kwargs
        trajectories = [t for e in state.episodes for t in e.trajectories]
        # Two action tokens and one observation token per synthetic merged row.
        mask = np.tile([1.0, 1.0, 0.0], (len(trajectories), 1))
        state.metrics["batch/mock_emitted_rows"] = len(trajectories)
        return SimpleNamespace(
            batch={"response_mask": mask},
            non_tensor_batch={"step_ids": [t.uid for t in trajectories]},
        )


@pytest.fixture(params=[backend_ext._make_backend_class, _make_phased_backend_class],
                ids=["standard", "phased"])
def backend(request, monkeypatch):
    module = ModuleType("rllm.trainer.verl.verl_backend")
    module.VerlBackend = PackingBackend
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(grouping, "HAVE_RLLM", False)
    grouping.read_and_reset_drop_stats()
    grouping.read_and_reset_qa_signal_stats()
    yield object.__new__(request.param())
    grouping.read_and_reset_drop_stats()
    grouping.read_and_reset_qa_signal_stats()


def prepare_state(episodes, drop=True):
    groups = grouping.make_grouping_hook(expected_n=8, drop_no_signal=drop)(episodes)
    return SimpleNamespace(episodes=episodes, trajectory_groups=groups,
                           metrics={"batch/avg_A": 0.85})


@pytest.mark.parametrize("role", ["i", "q"], ids=["ingest", "query"])
def test_filtered_groups_remove_rows_and_loss_tokens(backend, role):
    state = prepare_state(episodes_fixture(role))
    originals = [e.trajectories for e in state.episodes]
    rewards = [[t.reward for t in ts] for ts in originals]
    old = PackingBackend().transform_to_backend_batch(state)
    assert len(old.non_tensor_batch["step_ids"]) == 40
    assert sum(len(g.trajectories) for g in state.trajectory_groups) == 8

    batch = backend.transform_to_backend_batch(state, sentinel="forwarded")
    retained = {t.uid for g in state.trajectory_groups for t in g.trajectories}
    assert set(batch.non_tensor_batch["step_ids"]) == retained
    assert len(batch.non_tensor_batch["step_ids"]) == 8
    assert backend.received_kwargs == {"sentinel": "forwarded"}
    mask = batch.batch["response_mask"]
    assert mask.sum() == 16  # old action-token denominator was 80
    old_mask = old.batch["response_mask"]
    old_values = np.asarray([uid in retained for uid in old.non_tensor_batch["step_ids"]])[:, None]
    assert (old_values * old_mask).sum() / old_mask.sum() == pytest.approx(0.2)
    assert state.metrics == {
        "batch/avg_A": 0.85, "batch/backend_trajs_before_filter": 40,
        "batch/backend_trajs_after_filter": 8, "batch/backend_trajs_removed": 32,
        "batch/mock_emitted_rows": 8,
    }

    # Advantages are assigned after packing. Shared trajectory identity lets
    # the later UID lookup on full episodes find the surviving values.
    for group in state.trajectory_groups:
        advantages = grpo_advantages_per_group([t.reward for t in group.trajectories])
        for trajectory, advantage in zip(group.trajectories, advantages):
            trajectory.steps[0].advantage = advantage
    by_uid = {t.uid: t.steps[0].advantage for e in state.episodes for t in e.trajectories}
    mapped = np.asarray([by_uid[uid] for uid in batch.non_tensor_batch["step_ids"]])[:, None] * mask
    assert np.count_nonzero(mapped) == 16
    assert np.all(mapped[:, 2] == 0)
    assert mapped[:, 0].sum() == pytest.approx(0.0)
    assert all(e.trajectories is ts for e, ts in zip(state.episodes, originals))
    assert [[t.reward for t in e.trajectories] for e in state.episodes] == rewards
    assert all(e.metrics == {"avg_A": 0.85, "num_answered": 100} for e in state.episodes)


def test_disabled_drop_keeps_complete_constant_groups(backend):
    state = prepare_state(episodes_fixture(), drop=False)
    batch = backend.transform_to_backend_batch(state)
    assert len(batch.non_tensor_batch["step_ids"]) == 40
    assert state.metrics["batch/backend_trajs_removed"] == 0


@pytest.mark.parametrize("drop", [True, False])
def test_partial_group_is_excluded_even_with_constant_drop_disabled(backend, drop):
    episodes = episodes_fixture()
    episodes[-1].trajectories.pop()  # q4 has seven of eight siblings
    # Add another complete varying group so a valid update survives.
    for sibling, ep in enumerate(episodes):
        ep.trajectories[0].reward = float(sibling % 2)
    state = prepare_state(episodes, drop=drop)
    batch = backend.transform_to_backend_batch(state)
    assert len(batch.non_tensor_batch["step_ids"]) == (8 if drop else 32)
    assert all(not uid.endswith("-4") for uid in batch.non_tensor_batch["step_ids"])
    assert grouping.read_and_reset_drop_stats()["partial_groups_dropped"] == 1


@pytest.mark.parametrize("stamp_channel", ["metadata", "task"])
def test_validation_keeps_full_episodes(backend, stamp_channel):
    episodes = episodes_fixture()
    for ep in episodes:
        setattr(ep, stamp_channel, {VALIDATE_FIELD: True})
    state = prepare_state(episodes)
    assert len(state.trajectory_groups) == 5
    state.trajectory_groups = []  # even incomplete reporting groups cannot prune val
    assert training_state_view(state) is state
    assert len(backend.transform_to_backend_batch(state).non_tensor_batch["step_ids"]) == 40
    assert "batch/backend_trajs_removed" not in state.metrics


def test_fully_dropped_batch_cannot_fall_back_to_original_episodes(backend):
    episodes = episodes_fixture()
    for ep in episodes:
        for trajectory in ep.trajectories:
            trajectory.reward = 1.0
    state = prepare_state(episodes)
    assert state.trajectory_groups == []
    assert training_state_view(state).episodes == []
    assert sum(len(e.trajectories) for e in state.episodes) == 40
    with pytest.raises(ValueError, match="must skip"):
        backend.transform_to_backend_batch(state)
    assert "batch/mock_emitted_rows" not in state.metrics


def test_view_preserves_identity_and_drops_empty_episode_containers(backend):
    state = prepare_state(episodes_fixture())
    # Model an additional downstream filter: the FINAL group membership wins.
    state.trajectory_groups[0].trajectories.pop()
    view = training_state_view(state)
    assert len(view.episodes) == 7 and len(state.episodes) == 8
    assert view is not state and view.metrics is state.metrics
    assert view.episodes[0] is not state.episodes[0]
    trajectory = view.episodes[0].trajectories[0]
    assert trajectory is state.trajectory_groups[0].trajectories[0]
    assert trajectory.steps[0].model_output is state.episodes[0].trajectories[-1].steps[0].model_output
    view.episodes[0].trajectories.clear()
    assert len(state.episodes[0].trajectories) == 5
    assert len(state.trajectory_groups[0].trajectories) == 7


@pytest.mark.parametrize("bad", ["foreign", "duplicate", "copy", "duplicate_episode"])
def test_invalid_membership_fails_before_packing(backend, bad):
    state = prepare_state(episodes_fixture())
    trajs = state.trajectory_groups[0].trajectories
    if bad == "foreign":
        trajs[0] = copy(trajs[0])
        trajs[0].uid = "absent"
    elif bad == "duplicate":
        trajs.append(trajs[0])
    elif bad == "duplicate_episode":
        state.episodes.append(state.episodes[0])
    else:
        trajs[0] = copy(trajs[0])
    with pytest.raises(ValueError):
        backend.transform_to_backend_batch(state)
    assert "batch/mock_emitted_rows" not in state.metrics


@pytest.mark.parametrize("episodes,groups", [(None, []), ([], None)])
def test_absent_episode_or_group_input_is_unchanged(episodes, groups):
    state = SimpleNamespace(episodes=episodes, trajectory_groups=groups, metrics={})
    assert training_state_view(state) is state
