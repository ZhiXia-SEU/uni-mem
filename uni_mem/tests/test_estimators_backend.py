"""Unit tests for estimators (``trainer/estimators.py``) and the backend
pure helpers (``trainer/backend_ext.py``: global_step resolve + the R-6 merge-
ratio monitor). The rllm-facing class bodies are box-only (P4/A2).
"""
from __future__ import annotations

import pytest

from uni_mem.trainer.backend_ext import (
    CREDIT_DROP_GROUPS_KEY,
    CREDIT_DROP_STEP_FRAC_KEY,
    DRIVER_RSS_KEY,
    MERGE_RATIO_KEY,
    QA_MEASURED_GROUPS_KEY,
    QA_SIGNAL_GROUPS_KEY,
    MergeRegimeDriftError,
    check_driver_rss,
    check_drop_stats,
    check_merge_ratio,
    check_qa_signal_stats,
    driver_rss_gb,
    resolve_global_step,
)
from uni_mem.trainer.estimators import grpo_advantages_per_group, is_registered, register_estimators


# ------------------------------------------------------- GRPO estimator math

def test_grpo_centering_and_normalization():
    # rewards [0,1,2,3]: mean 1.5, sample std (ddof=1) = sqrt(5/3*...) -> check sign/scale
    out = grpo_advantages_per_group([0.0, 1.0, 2.0, 3.0])
    assert len(out) == 4
    assert abs(sum(out)) < 1e-9  # centered → sums to zero
    assert out[0] < 0 < out[-1]  # monotone


def test_grpo_degenerate_group_all_zero():
    # n<2 → no relative signal
    assert grpo_advantages_per_group([5.0]) == [0.0]
    # all equal → std 0 → zeros
    assert grpo_advantages_per_group([2.0, 2.0, 2.0]) == [0.0, 0.0, 0.0]
    # empty
    assert grpo_advantages_per_group([]) == []


def test_grpo_center_only_mode():
    out = grpo_advantages_per_group([0.0, 2.0], norm_by_std=False)
    assert out == [-1.0, 1.0]


def test_grpo_matches_credit_grpo_normalize():
    """Parity with the reused uni_mem.rl.credit.grpo_normalize (same formula)."""
    from uni_mem.rl.credit.base import grpo_normalize

    rewards = [0.2, 0.9, 0.4, 0.7]
    ours = grpo_advantages_per_group(rewards)
    theirs = grpo_normalize({i: r for i, r in enumerate(rewards)})
    for i, v in enumerate(ours):
        assert abs(v - theirs[i]) < 1e-9


def test_register_estimators_matches_rllm_presence():
    # No rllm → registration no-ops False, is_registered False. With rllm present
    # (A800) it registers (or already did at workflow-module import) → True.
    import importlib.util

    have_rllm = importlib.util.find_spec("rllm") is not None
    assert register_estimators() is have_rllm
    assert is_registered() is have_rllm
    # M5: idempotent — repeated calls agree.
    assert register_estimators() is have_rllm


def test_workflow_module_import_triggers_registration_path():
    """M5: the workflow module (always imported inside the TaskRunner actor) is
    the authoritative registration site — assert the seam is wired at its module
    top (same placement as parser_fix), not only in the driver entry."""
    import uni_mem.workflow.memory_workflow as wf
    from uni_mem.trainer import estimators

    assert wf._estimators is estimators  # module-top import + register call ran


# ------------------------------------------------------- R-6 merge ratio (M7)

def test_merge_ratio_in_bounds_is_silent():
    assert check_merge_ratio({MERGE_RATIO_KEY: 1.0}, 3, ratio_max=1.2, ratio_min=0.0, strict=False) is None
    assert check_merge_ratio({MERGE_RATIO_KEY: 1.2}, 3, ratio_max=1.2, ratio_min=0.0, strict=False) is None


def test_merge_ratio_above_max_warns():
    msg = check_merge_ratio({MERGE_RATIO_KEY: 2.5}, 7, ratio_max=1.2, ratio_min=0.0, strict=False)
    assert msg is not None and "MERGE REGIME DRIFT" in msg and "step 7" in msg


def test_merge_ratio_below_min_warns():
    msg = check_merge_ratio({MERGE_RATIO_KEY: 0.5}, 1, ratio_max=1.2, ratio_min=0.9, strict=False)
    assert msg is not None


def test_merge_ratio_strict_raises():
    with pytest.raises(MergeRegimeDriftError):
        check_merge_ratio({MERGE_RATIO_KEY: 9.0}, 2, ratio_max=1.2, ratio_min=0.0, strict=True)


def test_merge_ratio_absent_metric_skips():
    assert check_merge_ratio({}, 5, strict=True) is None
    assert check_merge_ratio(None, 5, strict=True) is None


def test_merge_ratio_env_thresholds(monkeypatch):
    from uni_mem.trainer import backend_ext

    monkeypatch.setenv(backend_ext.MERGE_RATIO_MAX_ENV, "3.0")
    assert check_merge_ratio({MERGE_RATIO_KEY: 2.5}, 0, strict=False) is None
    monkeypatch.setenv(backend_ext.MERGE_RATIO_MAX_ENV, "2.0")
    assert check_merge_ratio({MERGE_RATIO_KEY: 2.5}, 0, strict=False) is not None


# ------------------------------------------------------- R-7 driver RSS (L4)

def test_driver_rss_gb_measurable_and_sane():
    v = driver_rss_gb()
    assert v is not None and 0.0 < v < 1024.0  # a python test process in GiB


def test_check_driver_rss_records_metric_and_warns():
    metrics: dict = {}
    assert check_driver_rss(metrics, 3, rss_gb=10.0, warn_gb=64.0) is None
    assert metrics[DRIVER_RSS_KEY] == 10.0
    msg = check_driver_rss(metrics, 3, rss_gb=100.0, warn_gb=64.0)
    assert msg is not None and "R-7" in msg and metrics[DRIVER_RSS_KEY] == 100.0


def test_check_driver_rss_warn_off_still_records():
    metrics: dict = {}
    assert check_driver_rss(metrics, 1, rss_gb=500.0, warn_gb=0) is None
    assert metrics[DRIVER_RSS_KEY] == 500.0


def test_check_driver_rss_metrics_none_tolerated():
    # metrics=None (defensive path): no crash, no recording, warn logic still runs.
    assert check_driver_rss(None, 1, rss_gb=1.0, warn_gb=64.0) is None
    assert check_driver_rss(None, 1, rss_gb=100.0, warn_gb=64.0) is not None


# --------------------------------------------- E3 drop-stats drain (grouping)

def test_check_drop_stats_writes_metrics():
    metrics: dict = {}
    stats = {"dropped_groups": 3, "dropped_steps": 7, "total_steps": 10}
    assert check_drop_stats(metrics, 5, stats=stats) is stats
    assert metrics[CREDIT_DROP_GROUPS_KEY] == 3.0
    assert metrics[CREDIT_DROP_STEP_FRAC_KEY] == pytest.approx(0.7)


def test_check_drop_stats_omits_keys_when_drop_never_ran():
    # total_steps == 0 → drop tier disabled (or never ran): omit the keys
    # entirely rather than chart flat zeros ("no signal → omit key").
    metrics: dict = {}
    check_drop_stats(
        metrics, 5, stats={"dropped_groups": 0, "dropped_steps": 0, "total_steps": 0}
    )
    assert metrics == {}


def test_check_drop_stats_metrics_none_tolerated():
    stats = {"dropped_groups": 1, "dropped_steps": 1, "total_steps": 2}
    assert check_drop_stats(None, 5, stats=stats) == stats


def test_check_drop_stats_drains_grouping_counter():
    """stats=None → drains grouping's module counter (same TaskRunner actor
    process on the box); a second drain finds it reset."""
    from uni_mem.trainer import grouping

    grouping.read_and_reset_drop_stats()  # isolate from other tests
    grouping._DROP_STATS["dropped_groups"] = 2
    grouping._DROP_STATS["dropped_steps"] = 3
    grouping._DROP_STATS["total_steps"] = 6
    metrics: dict = {}
    check_drop_stats(metrics, 1)
    assert metrics[CREDIT_DROP_GROUPS_KEY] == 2.0
    assert metrics[CREDIT_DROP_STEP_FRAC_KEY] == pytest.approx(0.5)
    metrics2: dict = {}
    check_drop_stats(metrics2, 2)
    assert metrics2 == {}  # drained


# ------------------------------------- QA cross-sibling signal stats drain

def test_check_qa_signal_stats_writes_per_task_means():
    metrics: dict = {}
    stats = {"signal_groups": 5, "measured_groups": 12, "n_tasks": 4}
    assert check_qa_signal_stats(metrics, 3, stats=stats) is stats
    assert metrics[QA_SIGNAL_GROUPS_KEY] == pytest.approx(1.25)
    assert metrics[QA_MEASURED_GROUPS_KEY] == pytest.approx(3.0)


def test_check_qa_signal_stats_omits_keys_without_tasks():
    # episode tier (no q-groups) or no training grouping ran → omit, not zeros.
    metrics: dict = {}
    check_qa_signal_stats(
        metrics, 3, stats={"signal_groups": 0, "measured_groups": 0, "n_tasks": 0}
    )
    assert metrics == {}
    assert check_qa_signal_stats(None, 3, stats={"n_tasks": 2}) == {"n_tasks": 2}


def test_check_qa_signal_stats_drains_grouping_counter():
    from uni_mem.trainer import grouping

    grouping.read_and_reset_qa_signal_stats()  # isolate from other tests
    grouping._QA_SIGNAL_STATS.update(
        {"signal_groups": 3, "measured_groups": 6, "n_tasks": 2}
    )
    metrics: dict = {}
    check_qa_signal_stats(metrics, 1)
    assert metrics[QA_SIGNAL_GROUPS_KEY] == pytest.approx(1.5)
    assert metrics[QA_MEASURED_GROUPS_KEY] == pytest.approx(3.0)
    metrics2: dict = {}
    check_qa_signal_stats(metrics2, 2)
    assert metrics2 == {}  # drained


# ------------------------------------------------------- global_step resolve

class _Engine:
    def __init__(self, current_step=None):
        if current_step is not None:
            self.current_step = current_step


class _TrainerState:
    def __init__(self, global_step):
        self.global_step = global_step


def test_resolve_global_step_prefers_engine_current_step():
    assert resolve_global_step(_Engine(current_step=7)) == 7


def test_resolve_global_step_falls_back_to_trainer_state():
    assert resolve_global_step(_Engine(), _TrainerState(global_step=4)) == 4


def test_resolve_global_step_defaults_zero():
    assert resolve_global_step(_Engine()) == 0
    assert resolve_global_step(_Engine(current_step="notanint")) == 0
