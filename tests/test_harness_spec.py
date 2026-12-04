"""A0 — golden equivalence tests for ``uni_mem.harness.build_harness``.

The builder must reproduce, field-for-field, what the three entry points
(rl/eval/sft) assemble today. These tests pin the values the entries' own tests
assert (test_train_rl / run_eval / generate_sft_data), so A2-A4 can rewire the
entries onto the builder without changing any of those assertions.
"""
from __future__ import annotations

import functools

import pytest

from uni_mem.harness import build_harness, get_spec, list_versions
from uni_mem.harness.versions.v4_3.params import REWARD_DEFAULTS
from uni_mem.prompts.agentic_memory_agent import (
    AGENTIC_MEMORY_SYSTEM_PROMPT,
    AGENTIC_FEWSHOT_EXAMPLES,
)
from uni_mem.rewards.memory_reward import (
    DEFAULT_EXCLUDE_CATEGORIES,
    DEFAULT_FORMAT_BONUS,
    DEFAULT_MAX_PRED_LEN,
    DEFAULT_SKIP_PENALTY,
    DEFAULT_WRITE_BONUS,
    memory_reward_fn,
)
from uni_mem.tools.memory_tools import AGENTIC_POLICY_TOOL_MAP, TOOL_MAP

V1 = "v4_3"
V1_2 = "v4_3"
V1_3 = "v4_3"
V2_1 = "v4_3"
V2_2 = "v4_3"
V2_3 = "v4_3"
V2_4 = "v4_3"
V2_4_LONGMEM = "v4_3"
V2_5 = "v4_3"
V2_6 = "v4_3"
V3_1 = "v4_3"
V3_2 = "v4_3"
V4_1 = "v4_3"
V4_2 = "v4_3"
V4_3 = "v4_3"


def _schema_default(tool_map) -> int:
    inst = tool_map["memory_search"](name="memory_search")
    return inst.json["function"]["parameters"]["properties"]["limit"]["default"]


# ---------------------------------------------------------------- registry


def test_list_versions_and_spec_identity():
    """v4_3 is the only shipped version and the registry exposes exactly it."""
    assert list_versions() == [V4_3]
    spec = get_spec(V4_3)
    assert spec.name == V4_3
    assert spec.forked_from is None  # root of this repository
    assert spec.env_name == "agentic_memory_env"


def test_registry_validate_does_not_raise():
    # Re-registration with the same spec object is a no-op; validate() ran at
    # import. Importing get_spec proves the module-load registration succeeded.
    assert get_spec(V1).name == V1


# ---------------------------------------------------------------- rl mode (red-line)


def test_build_rl_search_limit_override_reaches_schema_and_env():
    built = build_harness(
        V1,
        mode="rl",
        answerer=None,
        runtime_overrides={
            "max_steps": 50,
            "qa_sample_size": 8,
            "agentic_search_limit": 14,
            "agentic_query_search_limit": 33,
            "agentic_search_max_limit": 77,
            "strict_agentic_protocol": False,
        },
    )
    assert _schema_default(built.agent_args["tool_map"]) == 14
    assert built.env_args["agentic_search_limit"] == 14
    assert built.env_args["agentic_query_search_limit"] == 33
    assert built.env_args["agentic_search_max_limit"] == 77
    assert built.env_args["strict_agentic_protocol"] is False


def test_build_rl_reward_overrides_compose():
    built = build_harness(
        V1,
        mode="rl",
        answerer=None,
        runtime_overrides={"max_steps": 50, "qa_sample_size": 8},
        reward_overrides={"bonus_weight": 0.1, "max_pred_len": 150},
    )
    reward_fn = built.env_args["reward_fn"]
    assert reward_fn.keywords["bonus_weight"] == 0.1
    assert reward_fn.keywords["max_pred_len"] == 150
    assert tuple(reward_fn.keywords["exclude_categories"]) == (5,)


def test_build_rl_with_answerer_drops_answer_query():
    sentinel = object()
    built = build_harness(
        V1,
        mode="rl",
        answerer=sentinel,
        runtime_overrides={"max_steps": 50, "qa_sample_size": 8},
    )
    assert "answer_query" not in built.agent_args["tool_map"]
    assert built.env_args["external_answerer"] is sentinel


# ---------------------------------------------------------------- eval mode


# ---------------------------------------------------------------- sft mode


# ---------------------------------------------------------------- manifest


def test_manifest_hash_stable_across_answerer():
    """include_answer_query must NOT change spec_hash (user decision): a
    self-answer SFT and an external-answerer RL on the same version bind."""
    self_answer = build_harness(V1, mode="rl", answerer=None,
                                runtime_overrides={"max_steps": 50, "qa_sample_size": 8})
    external = build_harness(V1, mode="rl", answerer=object(),
                             runtime_overrides={"max_steps": 50, "qa_sample_size": 8})
    sft = build_harness(V1, mode="sft")
    h = self_answer.manifest()["spec_hash"]
    assert external.manifest()["spec_hash"] == h
    assert sft.manifest()["spec_hash"] == h
    # but include_answer_query is recorded in bake_params for traceability
    assert self_answer.manifest()["bake_params"]["include_answer_query"] is True
    assert external.manifest()["bake_params"]["include_answer_query"] is False


def test_manifest_hash_changes_with_search_limit():
    a = build_harness(V1, mode="rl", answerer=None,
                      runtime_overrides={"max_steps": 50, "qa_sample_size": 8})
    b = build_harness(V1, mode="rl", answerer=None,
                      runtime_overrides={"max_steps": 50, "qa_sample_size": 8,
                                         "agentic_search_limit": 14})
    assert a.manifest()["spec_hash"] != b.manifest()["spec_hash"]


def test_manifest_shape_and_stability():
    built = build_harness(V1, mode="rl", answerer=None,
                          runtime_overrides={"max_steps": 50, "qa_sample_size": 8})
    m = built.manifest()
    assert set(m.keys()) == {"version", "spec_hash", "bake_params"}
    assert m["version"] == V1
    assert len(m["spec_hash"]) == 16
    # recomputing is deterministic
    assert built.manifest()["spec_hash"] == m["spec_hash"]


def test_manifest_roundtrip_and_verify(tmp_path):
    from uni_mem.harness import manifest as man

    built = build_harness(V1, mode="rl", answerer=None,
                          runtime_overrides={"max_steps": 50, "qa_sample_size": 8})
    m = built.manifest()
    man.write_manifest(tmp_path, m)
    assert man.read_manifest(tmp_path)["spec_hash"] == m["spec_hash"]
    man.verify_manifest(tmp_path, expected=m)  # matches → no raise

    bad = dict(m, spec_hash="0" * 16, version="v2_other")
    with pytest.raises(man.HarnessMismatchError):
        man.verify_manifest(tmp_path, expected=bad)


# ---------------------------------------------------------------- reward mirror drift


def test_v1_reward_defaults_match_module_defaults():
    """v1 ``REWARD_DEFAULTS`` hand-mirrors ``memory_reward.py`` DEFAULT_*.

    reward weights live in ``bake_params`` (not ``spec_hash``), so a drift here
    would NOT turn the golden/spec_hash tests red — and nothing else asserts the
    two are in sync. This guard catches that silent drift (esp. exclude_categories,
    the one field that changes scoring). We assert equality rather than importing
    the module defaults into params.py, to keep the v1 folder a self-contained,
    pin-able snapshot (A5: fork = copy a versions/<v>/ folder).
    """
    assert REWARD_DEFAULTS == {
        "bonus_weight": DEFAULT_FORMAT_BONUS,
        "max_pred_len": DEFAULT_MAX_PRED_LEN,
        "exclude_categories": tuple(sorted(DEFAULT_EXCLUDE_CATEGORIES)),
        "write_bonus_weight": DEFAULT_WRITE_BONUS,
        "skip_penalty_weight": DEFAULT_SKIP_PENALTY,
    }


# ---------------------------------------------------------------- behavior versioning


def test_search_render_in_env_args_and_hash():
    built = build_harness(V1, mode="rl", answerer=None,
                          runtime_overrides={"max_steps": 50, "qa_sample_size": 8})
    assert built.env_args["search_render"] == "compact"
    assert built.env_args["conv_truncate_tokens"] is None


def test_search_render_change_moves_spec_hash():
    """search_render is an A-layer field: selecting a different renderer must
    change spec_hash (so an old parquet can't be reused under a new renderer)."""
    compact = build_harness(V1, mode="rl", answerer=None).manifest()["spec_hash"]
    full = build_harness(V1, mode="rl", answerer=None,
                         runtime_overrides={"search_render": "full"}).manifest()["spec_hash"]
    assert compact != full


def test_validate_rejects_unknown_search_render():
    import dataclasses
    spec = get_spec(V1)
    bad = dataclasses.replace(
        spec, env_params={**spec.env_params, "search_render": "nope"}
    )
    with pytest.raises(ValueError, match="search_render"):
        bad.validate()
