"""Local half of the G2 gate: guard that the ``EXPECTED`` sync_config table stays
consistent with the ``rllm.*`` values actually declared in the yaml.

The full G2 gate (loading through rllm's real ``sync_config`` and asserting the
resolved verl-native values) is A800-only. But the mapping from each verl-native
key to its rllm.* source is fixed (``utils.py:_SHARED_KEYS``), so we CAN verify
locally that ``EXPECTED[verl_path]`` equals the value the yaml sets under the
corresponding ``rllm.*`` path. If they drift, the box gate would fail — catch it
here instead.

We also assert the yaml never sets a shared key on the verl-native side (the R-1
footgun: that value would be silently overwritten).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from uni_mem.scripts.g2_sync_config_check import EXPECTED, EXPECTED_NATIVE

_YAML = Path(__file__).resolve().parents[1] / "configs" / "memory_grpo_unified.yaml"

# verl-native shared-key path -> the rllm.* path sync_config mirrors it from
# (subset of utils.py:_SHARED_KEYS, the ones G2 asserts).
_VERL_TO_RLLM = {
    "data.max_prompt_length": "rllm.data.max_prompt_length",
    "data.max_response_length": "rllm.data.max_response_length",
    "data.train_batch_size": "rllm.data.train_batch_size",
    "actor_rollout_ref.rollout.temperature": "rllm.rollout.train.temperature",
    "actor_rollout_ref.rollout.val_kwargs.temperature": "rllm.rollout.val.temperature",
    "actor_rollout_ref.rollout.n": "rllm.rollout.n",
    "actor_rollout_ref.rollout.val_kwargs.n": "rllm.rollout.n_val",
    "algorithm.adv_estimator": "rllm.algorithm.adv_estimator",
    "actor_rollout_ref.actor.clip_ratio_high": "rllm.algorithm.eps_clip_high",
    "actor_rollout_ref.actor.loss_agg_mode": "rllm.algorithm.loss_agg_mode",
    "trainer.total_epochs": "rllm.trainer.total_epochs",
}


def _load_yaml() -> dict:
    with open(_YAML, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _select(d: dict, dotted: str):
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def test_expected_table_covers_every_mapped_key():
    # The two tables must describe the same set of verl-native paths.
    assert set(EXPECTED) == set(_VERL_TO_RLLM), (
        "EXPECTED and _VERL_TO_RLLM must list the same verl-native keys"
    )


def test_expected_matches_yaml_rllm_source():
    """Each EXPECTED[verl_path] must equal the value the yaml declares under the
    rllm.* source that sync_config mirrors from."""
    y = _load_yaml()
    mismatches = []
    for verl_path, want in EXPECTED.items():
        rllm_path = _VERL_TO_RLLM[verl_path]
        got = _select(y, rllm_path)
        ok = (got == want) or (
            isinstance(want, (int, float))
            and isinstance(got, (int, float))
            and float(got) == float(want)
        )
        if not ok:
            mismatches.append(f"{verl_path} (from {rllm_path}): yaml has {got!r}, EXPECTED {want!r}")
    assert not mismatches, "G2 table/yaml drift:\n" + "\n".join(mismatches)


@pytest.mark.parametrize("shared_verl_key", list(_VERL_TO_RLLM))
def test_shared_keys_not_set_on_verl_native_side(shared_verl_key):
    """R-1: a shared key set on the verl-native side would be silently overwritten
    by the rllm.* default. Assert the yaml does NOT set any of them natively."""
    y = _load_yaml()
    got = _select(y, shared_verl_key)
    assert got is None, (
        f"{shared_verl_key} is set on the verl-native side ({got!r}) — move it to "
        f"{_VERL_TO_RLLM[shared_verl_key]} (R-1: it would be silently overwritten)."
    )


def test_val_temperature_is_greedy():
    """The specific R-1 trap the doc calls out: new val default samples; we force 0."""
    y = _load_yaml()
    assert _select(y, "rllm.rollout.val.temperature") == 0.0


def test_max_prompt_not_default_2048():
    """The headline trap: base.yaml default is 2048; ours must be 28000 on rllm side
    (< rollout.max_model_len 30000 so the graceful prompt guard fires before vLLM's
    hard cap — 2026-07-25 on-box lesson)."""
    y = _load_yaml()
    assert _select(y, "rllm.data.max_prompt_length") == 28000


def test_expected_native_pins_match_yaml():
    """B2: the verl-native micro-batch pins must be present in the yaml exactly as
    the gate expects — with use_dynamic_bsz=false, a missing micro-batch size is a
    worker-init crash (ActorConfig.__post_init__ assertion)."""
    y = _load_yaml()
    for path, want in EXPECTED_NATIVE.items():
        got = _select(y, path)
        assert got == want, f"{path}: yaml has {got!r}, EXPECTED_NATIVE {want!r}"
