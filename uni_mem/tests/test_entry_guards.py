"""Unit tests for the entry survivors (``entry/train_memory_agent.py``):
the yaml-workflow_args guard, the manifest spec_hash verification, the
workflow_args projection, and the 2026-07-17 gap-audit ports — runtime_overrides
threading (B1/H1), the USE_JUDGE_OUTCOME strict guards (M3), answerer/judge kwarg
threading (H2/M2) and the mem0 overrides flattening (H3). Pure (no rllm) — the
rest of the entry is box-only.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import yaml as _yaml
from omegaconf import OmegaConf

from uni_mem.harness import manifest as harness_manifest
from uni_mem.harness.builder import build_harness
from uni_mem.utils.event_budget import (
    EVENT_OUTPUT_BUDGET_RESERVE_TOKENS,
)
from uni_mem.entry.train_memory_agent import (
    YamlEnvArgsError,
    YamlWorkflowArgsError,
    _maybe_build_answerer,
    _maybe_build_reward_judge,
    _mem0_config_from_yaml,
    _parse_strict_bool,
    _reward_overrides_from_yaml,
    _runtime_overrides_from_yaml,
    build_workflow_args,
    guard_no_yaml_workflow_args,
    verify_harness_binding,
)

_UNIFIED_YAML = Path(__file__).resolve().parents[1] / "configs" / "memory_grpo_unified.yaml"


# ------------------------------------------------- yaml workflow_args guard

def test_guard_passes_when_no_yaml_workflow_args():
    guard_no_yaml_workflow_args(OmegaConf.create({"rllm": {"workflow": {}}}))
    guard_no_yaml_workflow_args(OmegaConf.create({"rllm": {}}))


def test_guard_raises_on_yaml_workflow_args():
    cfg = OmegaConf.create({"rllm": {"workflow": {"workflow_args": {"max_steps": 5}}}})
    with pytest.raises(YamlWorkflowArgsError):
        guard_no_yaml_workflow_args(cfg)


def test_guard_passes_when_workflow_args_explicitly_nulled():
    """Explicit null = unset. This is how memory_grpo_unified.yaml neutralizes
    rllm base.yaml's shipped non-empty workflow_args template (agent_cls/env_cls/
    timeout/gamma) — the guard tripped on that upstream default at first on-box
    launch (2026-07-19, migration-validation step 6 —
    docs/archive/a800_migration_validation_2026-07.md §6)."""
    guard_no_yaml_workflow_args(
        OmegaConf.create({"rllm": {"workflow": {"workflow_args": None}}})
    )


def test_unified_yaml_nulls_workflow_args():
    """The `workflow_args: null` line must stay in memory_grpo_unified.yaml —
    dropping it re-trips guard_no_yaml_workflow_args on rllm base.yaml's
    template at launch (composed via defaults: [rllm: base, ...])."""
    import yaml

    data = yaml.safe_load(_UNIFIED_YAML.read_text(encoding="utf-8"))
    assert "workflow_args" in data["rllm"]["workflow"]
    assert data["rllm"]["workflow"]["workflow_args"] is None


# ------------------------------------------------- manifest spec_hash verify

def test_verify_skips_without_ckpt():
    built = build_harness("v4_3", mode="rl")
    assert verify_harness_binding(built, None) == "skipped_no_ckpt"


def test_verify_skips_when_manifest_missing():
    built = build_harness("v4_3", mode="rl")
    with tempfile.TemporaryDirectory() as d:
        assert verify_harness_binding(built, d) == "skipped_no_manifest"


def test_verify_passes_on_matching_manifest():
    built = build_harness("v4_3", mode="rl")
    with tempfile.TemporaryDirectory() as d:
        harness_manifest.write_manifest(d, built.manifest())
        assert verify_harness_binding(built, d) == "verified"


def test_verify_raises_on_mismatched_manifest():
    built = build_harness("v4_3", mode="rl")
    with tempfile.TemporaryDirectory() as d:
        bad = dict(built.manifest())
        bad["spec_hash"] = "deadbeefdeadbeef"
        harness_manifest.write_manifest(d, bad)
        with pytest.raises(harness_manifest.HarnessMismatchError):
            verify_harness_binding(built, d)


# ------------------------------------------------- workflow_args projection

def test_build_workflow_args_projection():
    built = build_harness("v4_3", mode="rl")
    wa = build_workflow_args(built, mem0_config={"use_mock": True}, max_steps=64)
    assert set(wa) == {
        "system_prompt", "tools_schema", "env_args", "max_steps", "gen_kwargs",
        "max_consecutive_length", "commit_mode",
    }
    assert wa["max_steps"] == 64
    assert wa["max_consecutive_length"] == 3  # H4 default
    assert wa["commit_mode"] == "episode"  # M11 default (broadcast tier)
    assert wa["env_args"]["mem0_config"] == {"use_mock": True}
    # live reward machinery rides inside env_args (never through yaml).
    assert "reward_fn" in wa["env_args"]
    assert "event_prompts" in wa["env_args"]
    assert wa["system_prompt"] == built.agent_args["system_prompt"]
    assert wa["tools_schema"] is built.tools_schema


# ------------------------------------------- B1/H1: runtime_overrides threading

def _cfg_with_env(env_args: dict, *, meot: int = -1, max_prompt: int = 32768):
    return OmegaConf.create(
        {
            "rllm": {
                "env": {"max_event_output_tokens": meot, "env_args": env_args},
                "data": {"max_prompt_length": max_prompt},
            }
        }
    )


_MINIMAL_ENV_ARGS = {"max_steps": 30000, "qa_sample_size": 50}


def test_runtime_overrides_threads_required_and_derives_event_budget():
    ro = _runtime_overrides_from_yaml(_cfg_with_env(dict(_MINIMAL_ENV_ARGS)))
    assert ro["max_steps"] == 30000
    assert ro["qa_sample_size"] == 50
    assert ro["qa_sample_seed"] == 42
    # H1: -1 → derive from rllm.data.max_prompt_length (32768 - reserve).
    assert ro["max_event_output_tokens"] == 32768 - EVENT_OUTPUT_BUDGET_RESERVE_TOKENS
    # spec-as-default: optional hashed knobs NOT threaded when yaml omits them.
    assert "search_limit_mode" not in ro
    assert "max_searches_per_event" not in ro


def test_runtime_overrides_threads_optional_only_when_set():
    env_args = dict(_MINIMAL_ENV_ARGS, search_limit_mode="CAP_ONLY", max_searches_per_event=5)
    ro = _runtime_overrides_from_yaml(_cfg_with_env(env_args))
    assert ro["search_limit_mode"] == "cap_only"
    assert ro["max_searches_per_event"] == 5


def test_runtime_overrides_unknown_env_args_key_raises():
    env_args = dict(_MINIMAL_ENV_ARGS, bogus_knob=1)
    with pytest.raises(YamlEnvArgsError, match="bogus_knob"):
        _runtime_overrides_from_yaml(_cfg_with_env(env_args))


def test_runtime_overrides_meot_inside_env_args_raises():
    env_args = dict(_MINIMAL_ENV_ARGS, max_event_output_tokens=-1)
    with pytest.raises(YamlEnvArgsError, match="max_event_output_tokens"):
        _runtime_overrides_from_yaml(_cfg_with_env(env_args))


def test_runtime_overrides_meot_verbatim_and_off():
    assert (
        _runtime_overrides_from_yaml(_cfg_with_env(dict(_MINIMAL_ENV_ARGS), meot=0))[
            "max_event_output_tokens"
        ]
        == 0
    )
    assert (
        _runtime_overrides_from_yaml(_cfg_with_env(dict(_MINIMAL_ENV_ARGS), meot=12345))[
            "max_event_output_tokens"
        ]
        == 12345
    )


def test_runtime_overrides_on_the_real_unified_yaml():
    """The shipped yaml's env block must assemble cleanly (all keys known) and
    reproduce its own values — guards against the '13 dead keys' regression."""
    with open(_UNIFIED_YAML, encoding="utf-8") as f:
        y = _yaml.safe_load(f)
    cfg = OmegaConf.create({"rllm": y["rllm"]})
    ro = _runtime_overrides_from_yaml(cfg)
    env_args = y["rllm"]["env"]["env_args"]
    assert ro["max_steps"] == env_args["max_steps"]
    assert ro["qa_sample_size"] == env_args["qa_sample_size"]
    assert ro["max_event_steps"] == env_args["max_event_steps"]
    assert ro["search_limit_mode"] == env_args["search_limit_mode"]
    assert ro["recent_dialogue_k"] == env_args["recent_dialogue_k"]
    # -1 in yaml → derived from rllm.data.max_prompt_length.
    assert (
        ro["max_event_output_tokens"]
        == y["rllm"]["data"]["max_prompt_length"] - EVENT_OUTPUT_BUDGET_RESERVE_TOKENS
    )
    # And build_harness accepts the assembled overrides end-to-end (env_args carry
    # the threaded values, not the spec defaults).
    built = build_harness("v4_3", mode="rl", runtime_overrides=ro)
    assert built.env_args["max_steps"] == env_args["max_steps"]
    assert built.env_args["qa_sample_size"] == env_args["qa_sample_size"]
    assert built.env_args["max_event_output_tokens"] == ro["max_event_output_tokens"]


# ---------------------------------------- M3: USE_JUDGE_OUTCOME strict guards

def test_parse_strict_bool_accepts_canonical_spellings():
    assert _parse_strict_bool(True, key="k") is True
    assert _parse_strict_bool(0, key="k") is False
    assert _parse_strict_bool(1, key="k") is True
    assert _parse_strict_bool("false", key="k") is False
    assert _parse_strict_bool(" TRUE ", key="k") is True


@pytest.mark.parametrize("bad", ["banana", "off", "yes", 2, 1.0, None])
def test_parse_strict_bool_rejects_everything_else(bad):
    with pytest.raises(ValueError):
        _parse_strict_bool(bad, key="rllm.reward.use_judge_outcome")


def _reward_cfg(use_judge_outcome, exclude=None):
    block = {"reward": {"bonus_weight": 0.0, "use_judge_outcome": use_judge_outcome}}
    if exclude is not ...:
        block["env"] = {"env_args": {"exclude_categories": exclude}}
    return OmegaConf.create({"rllm": block})


def test_reward_overrides_judge_linkage_raises_without_judge():
    with pytest.raises(ValueError, match="reward_judge.enabled"):
        _reward_overrides_from_yaml(_reward_cfg(True), judge_wired=False)


def test_reward_overrides_judge_linkage_passes_with_judge():
    ov = _reward_overrides_from_yaml(_reward_cfg("1"), judge_wired=True)
    assert ov["use_judge_outcome"] is True


def test_reward_overrides_exclude_categories_default_and_null():
    ov = _reward_overrides_from_yaml(_reward_cfg(False, exclude=...), judge_wired=False)
    assert ov["exclude_categories"] == [5]  # mem0-aligned default
    ov_null = _reward_overrides_from_yaml(_reward_cfg(False, exclude=None), judge_wired=False)
    assert ov_null["exclude_categories"] == []  # explicit null → keep all


def test_reward_overrides_rejects_sloppy_flag():
    with pytest.raises(ValueError):
        _reward_overrides_from_yaml(_reward_cfg("banana"), judge_wired=True)


# ------------------------------------------- H2/M2: answerer / judge threading

def test_answerer_kwargs_threaded(monkeypatch):
    captured = {}

    class FakeAnswerer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    import uni_mem.utils.external_answerer as ea_mod

    monkeypatch.setattr(ea_mod, "ExternalAnswerer", FakeAnswerer)
    cfg = OmegaConf.create(
        {
            "rllm": {
                "external_answerer": {
                    "enabled": True,
                    "model": "qwen3",
                    "base_url": "http://127.0.0.1:8300/v1",
                    "timeout": 90.0,
                    "max_retries": 7,
                    "strict_unknown_fallback": True,
                    "content_filter_max_retries": 4,
                }
            }
        }
    )
    assert _maybe_build_answerer(cfg) is not None
    # H2: the one-line silent-drift killer — compacted memories only carry updated_at.
    assert captured["memory_time_field"] == "updated_at"
    assert captured["timeout"] == 90.0
    assert captured["max_retries"] == 7
    assert captured["strict_unknown_fallback"] is True
    assert captured["content_filter_max_retries"] == 4
    assert captured["backoff_initial"] == 1.0  # class-default mirror when unset


def test_judge_kwargs_threaded(monkeypatch):
    captured = {}

    class FakeJudge:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    import uni_mem.utils.reward_judge as rj_mod

    monkeypatch.setattr(rj_mod, "RewardJudge", FakeJudge)
    cfg = OmegaConf.create(
        {
            "rllm": {
                "reward_judge": {
                    "enabled": True,
                    "model": "qwen3",
                    "mode": "with_evidence",
                    "temperature": 0.0,
                    "timeout": 45.0,
                    "max_tokens": 256,
                }
            }
        }
    )
    assert _maybe_build_reward_judge(cfg) is not None
    # M2: yaml temperature/mode/timeout are live, not dead keys.
    assert captured["mode"] == "with_evidence"
    assert captured["temperature"] == 0.0
    assert captured["timeout"] == 45.0
    assert captured["max_tokens"] == 256
    assert captured["max_retries"] == 10  # class-default mirror when unset


def test_answerer_and_judge_disabled_return_none():
    cfg = OmegaConf.create({"rllm": {}})
    assert _maybe_build_answerer(cfg) is None
    assert _maybe_build_reward_judge(cfg) is None


# ------------------------------------------------ M4: w_checker/WProbe threading

def test_w_probe_kwargs_threaded(monkeypatch):
    checker_kwargs, probe_kwargs = {}, {}

    class FakeChecker:
        def __init__(self, **kwargs):
            checker_kwargs.update(kwargs)

    class FakeProbe:
        def __init__(self, **kwargs):
            probe_kwargs.update(kwargs)

    import uni_mem.utils.w_checker as wc_mod

    monkeypatch.setattr(wc_mod, "WChecker", FakeChecker)
    monkeypatch.setattr(wc_mod, "WProbe", FakeProbe)
    cfg = OmegaConf.create(
        {
            "rllm": {
                "w_checker": {
                    "enabled": True,
                    "model": "qwen3",
                    "mode": "with_evidence",
                    "temperature": 0.0,
                    "timeout": 30.0,
                    "scheme": "B",
                    "search_k": 50,
                    "max_candidates": 200,
                }
            }
        }
    )
    from uni_mem.entry.train_memory_agent import _maybe_build_w_probe

    assert _maybe_build_w_probe(cfg) is not None
    assert checker_kwargs["mode"] == "with_evidence"
    assert checker_kwargs["temperature"] == 0.0
    assert checker_kwargs["timeout"] == 30.0
    assert checker_kwargs["max_retries"] == 10  # class-default mirror when unset
    assert isinstance(probe_kwargs["checker"], FakeChecker)
    assert probe_kwargs["scheme"] == "B"
    assert probe_kwargs["search_k"] == 50
    assert probe_kwargs["max_candidates"] == 200


def test_w_probe_disabled_returns_none():
    from uni_mem.entry.train_memory_agent import _maybe_build_w_probe

    assert _maybe_build_w_probe(OmegaConf.create({"rllm": {}})) is None
    assert (
        _maybe_build_w_probe(OmegaConf.create({"rllm": {"w_checker": {"enabled": False}}}))
        is None
    )


# ------------------------------------------------ H3: mem0 overrides flattening

def test_mem0_overrides_nested_flattened_to_dotted():
    cfg = OmegaConf.create(
        {
            "rllm": {
                "mem0": {
                    "use_mock": False,
                    "config_path": "configs/mem0.yaml",
                    "overrides": {"vector_store": {"config": {"host": "10.0.0.7", "port": 6333}}},
                }
            }
        }
    )
    mc = _mem0_config_from_yaml(cfg)
    assert mc["overrides"] == {
        "vector_store.config.host": "10.0.0.7",
        "vector_store.config.port": 6333,
    }


def test_mem0_overrides_flat_spelling_passthrough_and_empty():
    cfg = OmegaConf.create(
        {"rllm": {"mem0": {"overrides": {"vector_store.config.host": "h"}}}}
    )
    assert _mem0_config_from_yaml(cfg)["overrides"] == {"vector_store.config.host": "h"}
    cfg_empty = OmegaConf.create({"rllm": {"mem0": {"overrides": {}}}})
    assert _mem0_config_from_yaml(cfg_empty)["overrides"] is None


# --------------------------------------- L1: RL truncation probe scalar config

def test_truncation_probe_config_off_by_default(monkeypatch):
    from uni_mem.entry.train_memory_agent import _maybe_truncation_probe_config

    monkeypatch.delenv("RL4MEM_DUMP_TRUNCATIONS", raising=False)
    assert _maybe_truncation_probe_config(OmegaConf.create({})) is None


def test_truncation_probe_config_assembled(monkeypatch):
    from uni_mem.entry.train_memory_agent import (
        _maybe_truncation_probe_config,
        build_workflow_args,
    )

    monkeypatch.setenv("RL4MEM_DUMP_TRUNCATIONS", "1")
    monkeypatch.setenv("RL4MEM_TRUNC_DUMP_DIR", "/tmp/exp1")
    monkeypatch.setenv("RL4MEM_TRUNC_DUMP_CAP", "7")
    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {"model": {"path": "/models/qwen3-4b"}},
            "rllm": {"data": {"max_prompt_length": 32768}, "disable_thinking": False},
        }
    )
    pc = _maybe_truncation_probe_config(cfg)
    assert pc == {
        "output_dir": "/tmp/exp1",
        "max_prompt_length": 32768,
        "tokenizer_path": "/models/qwen3-4b",
        "disable_thinking": False,
        "per_step_dump_cap": 7,
    }
    # threads through build_workflow_args only when armed (key absent otherwise)
    built = build_harness("v4_3", mode="rl")
    wa = build_workflow_args(built, mem0_config=None, max_steps=8, truncation_probe_config=pc)
    assert wa["truncation_probe_config"] == pc
    wa_off = build_workflow_args(built, mem0_config=None, max_steps=8)
    assert "truncation_probe_config" not in wa_off


# ------------------------------ M11: commit-mode startup guard (per_event_judge)


def test_guard_commit_mode_accepts_valid_modes():
    from uni_mem.entry.train_memory_agent import guard_commit_mode

    for mode in ("episode", "per_event"):
        # judge anchor irrelevant for the non-judge tiers
        assert guard_commit_mode(mode, use_judge_outcome=False) == mode
    assert guard_commit_mode("per_event_judge", use_judge_outcome=True) == "per_event_judge"


def test_guard_commit_mode_judge_requires_outcome_anchor():
    """per_event_judge reads per_qa_A — all-None without use_judge_outcome, so
    every query event would silently skip commit. Refuse to start (the 37h
    USE_JUDGE_OUTCOME failure class)."""
    from uni_mem.entry.train_memory_agent import guard_commit_mode

    with pytest.raises(ValueError, match="use_judge_outcome"):
        guard_commit_mode("per_event_judge", use_judge_outcome=False)


def test_guard_commit_mode_unknown_mode_dies_at_startup():
    from uni_mem.entry.train_memory_agent import guard_commit_mode

    with pytest.raises(ValueError, match="commit_mode"):
        guard_commit_mode("per_event_bogus", use_judge_outcome=True)
