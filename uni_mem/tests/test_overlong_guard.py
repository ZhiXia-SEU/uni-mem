"""Unit tests for the overlong-episode guard (``trainer/overlong_guard.py``).

Local / rllm-absent path (``_shim`` types). Covers: row-token measurement via
model_output vs the prompt_ids/response_ids fallback, the max-over-rows episode
decision, the budget-off and boundary semantics, validation no-op, and the
termination_reason rewrite + drop count.
"""
from __future__ import annotations

from uni_mem._shim import Episode, ModelOutput, Step, TerminationReason, Trajectory
from uni_mem.trainer.overlong_guard import (
    episode_is_overlong,
    episode_max_row_tokens,
    mark_overlong_episodes,
    step_row_tokens,
)


def _step_mo(prompt_len: int, completion_len: int) -> Step:
    """Step whose model_output reports explicit prompt/completion token lengths
    (the primary measurement path — what the real VerlEngine fills)."""
    mo = ModelOutput(
        content="x",
        prompt_ids=[0],
        completion_ids=[0],
        prompt_length=prompt_len,
        completion_length=completion_len,
    )
    s = Step.from_model_output(mo)
    # from_model_output copies ids but not the *_length scalars; attach the mo so
    # step_row_tokens reads prompt_length/completion_length off it.
    s.model_output = mo
    return s


def _step_ids(prompt_ids_n: int, response_ids_n: int) -> Step:
    """Step with NO usable model_output length scalars — forces the
    len(prompt_ids)+len(response_ids) fallback."""
    s = Step(
        prompt_ids=list(range(prompt_ids_n)),
        response_ids=list(range(response_ids_n)),
    )
    s.model_output = None
    return s


def _episode(*step_lists, term=None) -> Episode:
    """Episode with one trajectory per step-list; term = termination_reason."""
    ep = Episode(id="convA:0")
    for steps in step_lists:
        ep.trajectories.append(Trajectory(steps=list(steps)))
    ep.termination_reason = term or TerminationReason.ENV_DONE
    return ep


# ---------------------------------------------------------------- row measurement
def test_step_row_tokens_model_output():
    assert step_row_tokens(_step_mo(1000, 500)) == 1500


def test_step_row_tokens_fallback_ids():
    assert step_row_tokens(_step_ids(300, 200)) == 500


def test_step_row_tokens_none_measurable_is_zero():
    s = Step(prompt_ids=[], response_ids=[])
    s.model_output = None
    assert step_row_tokens(s) == 0


def test_episode_max_row_tokens_is_global_max():
    ep = _episode(
        [_step_mo(1000, 500), _step_mo(2000, 900)],  # traj1: max 2900
        [_step_mo(1500, 100)],                        # traj2: max 1600
    )
    assert episode_max_row_tokens(ep) == 2900


# ------------------------------------------------------------------- boundary/off
def test_boundary_equal_budget_not_overlong():
    ep = _episode([_step_mo(20000, 15000)])  # 35000
    assert episode_is_overlong(ep, 35000) is False


def test_boundary_over_by_one_is_overlong():
    ep = _episode([_step_mo(20000, 15001)])  # 35001
    assert episode_is_overlong(ep, 35000) is True


def test_budget_zero_disables_guard():
    ep = _episode([_step_mo(999999, 999999)])
    assert episode_is_overlong(ep, 0) is False


# --------------------------------------------------------------- mark + drop count
def test_mark_rewrites_and_counts():
    over = _episode([_step_mo(20000, 16000)], term=TerminationReason.ENV_DONE)   # 36000 > 33250
    ok = _episode([_step_mo(10000, 5000)], term=TerminationReason.ENV_DONE)      # 15000
    dropped = mark_overlong_episodes([over, ok], 33250, is_validation=False)
    assert dropped == 1
    assert over.termination_reason == TerminationReason.MAX_RESPONSE_LENGTH_EXCEEDED
    assert ok.termination_reason == TerminationReason.ENV_DONE  # untouched


def test_validation_is_noop():
    over = _episode([_step_mo(20000, 16000)], term=TerminationReason.ENV_DONE)
    dropped = mark_overlong_episodes([over], 33250, is_validation=True)
    assert dropped == 0
    assert over.termination_reason == TerminationReason.ENV_DONE


def test_budget_off_marks_nothing():
    over = _episode([_step_mo(20000, 16000)], term=TerminationReason.ENV_DONE)
    dropped = mark_overlong_episodes([over], 0, is_validation=False)
    assert dropped == 0
    assert over.termination_reason == TerminationReason.ENV_DONE


def test_empty_episode_list():
    assert mark_overlong_episodes([], 33250, is_validation=False) == 0


def test_fallback_ids_drive_decision():
    # No model_output lengths → fallback ids; 34000 > 33250 → overlong.
    over = _episode([_step_ids(20000, 14000)], term=TerminationReason.ENV_DONE)
    dropped = mark_overlong_episodes([over], 33250, is_validation=False)
    assert dropped == 1
    assert over.termination_reason == TerminationReason.MAX_RESPONSE_LENGTH_EXCEEDED
