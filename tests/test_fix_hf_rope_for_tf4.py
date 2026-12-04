import json

import pytest

from uni_mem.sft.fix_hf_rope_for_tf4 import plan_patch, patch_raw


def test_plan_adds_missing_top_level_rope_theta():
    theta, changes = plan_patch(
        {"rope_theta": 5_000_000},
        {"rope_parameters": {"rope_theta": 5_000_000}},
    )
    assert theta == 5_000_000
    assert changes == ["add top-level rope_theta=5000000"]


def test_patch_aligns_both_views():
    raw = {"rope_parameters": {"rope_theta": 10_000}}
    changes = patch_raw(raw, 5_000_000)
    assert raw == {
        "rope_theta": 5_000_000,
        "rope_parameters": {"rope_theta": 5_000_000},
    }
    assert changes == ["rope_theta=5000000", "rope_parameters.rope_theta=5000000"]


def test_existing_matching_config_needs_no_patch():
    theta, changes = plan_patch(
        {"rope_theta": 5_000_000},
        {
            "rope_theta": 5_000_000,
            "rope_parameters": {"rope_theta": 5_000_000},
        },
    )
    assert theta == 5_000_000
    assert changes == []


def test_conflicting_nested_value_is_rejected():
    with pytest.raises(ValueError, match="disagrees with BASE"):
        plan_patch(
            {"rope_theta": 5_000_000},
            {"rope_parameters": {"rope_theta": 10_000}},
        )


def test_missing_base_value_is_rejected():
    with pytest.raises(ValueError, match="no top-level rope_theta"):
        plan_patch({}, {"rope_parameters": {"rope_theta": 5_000_000}})
