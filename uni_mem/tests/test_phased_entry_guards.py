"""Unit tests for the phased entry's pure helpers (``entry/train_phased.py``).

``guard_phased_config`` (fail-loud validation) and ``_phased_cfg`` (reads the
``rllm.phased.*`` block off the REUSED unified config with Python defaults + CLI
overrides). Both import-free of rllm — run locally.
"""
from __future__ import annotations

import pytest

from uni_mem.entry.train_phased import (
    PhasedConfigError,
    _phased_cfg,
    guard_phased_config,
)


# ------------------------------------------------------------- guard

def test_guard_accepts_valid_config():
    # Returns None (no raise) for a well-formed alternating config.
    assert guard_phased_config(
        commit_mode="per_event_judge", use_judge_outcome=True,
        alt_ingest_steps=1, alt_query_steps=1,
    ) is None


def test_guard_requires_per_event_judge():
    with pytest.raises(PhasedConfigError, match="per_event_judge"):
        guard_phased_config(
            commit_mode="episode", use_judge_outcome=True,
            alt_ingest_steps=1, alt_query_steps=1,
        )


def test_guard_requires_judge_outcome():
    with pytest.raises(PhasedConfigError, match="use_judge_outcome"):
        guard_phased_config(
            commit_mode="per_event_judge", use_judge_outcome=False,
            alt_ingest_steps=1, alt_query_steps=1,
        )


def test_guard_alternating_ratio_must_be_positive():
    with pytest.raises(PhasedConfigError, match="alt_ingest_steps"):
        guard_phased_config(
            commit_mode="per_event_judge", use_judge_outcome=True,
            alt_ingest_steps=0, alt_query_steps=1,
        )


# ------------------------------------------------------------- _phased_cfg

def test_phased_cfg_defaults():
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({})  # no rllm.phased block at all
    got = _phased_cfg(cfg)
    assert got["report_agentic_query"] is False
    assert got["alt_ingest_steps"] == 1
    assert got["alt_query_steps"] == 1
    assert got["pool_run_id_prefix"] == "pool"
    assert "mode" not in got            # alternating-only: no mode selector
    assert "pool_refresh_n" not in got  # query-block index, no refresh knob


def test_phased_cfg_reads_overrides():
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({
        "rllm": {"phased": {
            "report_agentic_query": True,
            "alt_ingest_steps": 3, "alt_query_steps": 2,
        }}
    })
    got = _phased_cfg(cfg)
    assert got["report_agentic_query"] is True
    assert got["alt_ingest_steps"] == 3
    assert got["alt_query_steps"] == 2
