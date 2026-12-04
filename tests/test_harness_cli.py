"""E2 — ``harness show`` / ``diff`` CLI + diffview logic.

Covers the verdict logic (does a fork need an SFT reload?) at the pure-function
level and the CLI wiring at the stdout/exit-code level. The "reload required"
field-level path is exercised by building v1 twice and mutating one built's
``_hash_fields`` / ``_bake_params`` in place — no fake v2 in the global
registry needed (``BuiltHarness`` is a plain, non-frozen dataclass).
"""
from __future__ import annotations

import copy

from uni_mem.harness import build_harness
from uni_mem.harness.cli import main
from uni_mem.harness.diffview import (
    diff_built,
    diff_specs,
    render_diff,
    render_summary,
    summarize_spec,
)

V1 = "v4_3"
EXPECTED_SPEC_HASH = "3198fc1a10eb4cee"


# ---------------------------------------------------------------- diff: identical


def test_diff_identical_version_no_reload():
    d = diff_specs(V1, V1)
    assert d["reload_required"] is False
    assert d["hash_a"] == d["hash_b"] == EXPECTED_SPEC_HASH
    assert d["hashed_field_diffs"] == []
    assert d["bake_param_diffs"] == []


def test_render_diff_identical_says_reusable():
    text = render_diff(diff_specs(V1, V1))
    assert "✓" in text
    assert "REUSABLE" in text
    assert "3198fc1a" in text


# ---------------------------------------------------------------- diff: field-level


def _mutated_built():
    """Build v1 twice; mutate one to simulate a fork touching hash + bake fields."""
    a = build_harness(V1, mode="rl", answerer=None)
    b = build_harness(V1, mode="rl", answerer=None)
    b.version = "v2_fork_sim"
    b._hash_fields = copy.deepcopy(b._hash_fields)
    b._bake_params = copy.deepcopy(b._bake_params)
    # hashed: a scalar, the long system prompt, and one tool's schema.
    b._hash_fields["agentic_search_limit"] = 12
    b._hash_fields["system_prompt"] = b._hash_fields["system_prompt"][:100]
    b._hash_fields["tools_schema"][0]["function"]["description"] = "CHANGED"
    # bake-only: a reward weight.
    b._bake_params["reward_defaults"] = dict(b._bake_params["reward_defaults"])
    b._bake_params["reward_defaults"]["bonus_weight"] = 0.1
    return a, b


def test_diff_built_reports_reload_and_field_diffs():
    a, b = _mutated_built()
    d = diff_built(a, b)
    assert d["reload_required"] is True
    assert d["hash_a"] != d["hash_b"]

    joined = "\n".join(d["hashed_field_diffs"])
    assert "agentic_search_limit: 10 → 12" in joined
    assert "system_prompt: changed" in joined
    # the mutated tool is memory_search (first in the policy order).
    assert "tools_schema[memory_search]: schema changed" in joined

    bake = "\n".join(d["bake_param_diffs"])
    assert "reward_defaults.bonus_weight: 0.05 → 0.1" in bake


def test_diff_built_reports_added_removed_tools():
    a, b = _mutated_built()
    # drop a tool from b → removed branch; the canonical schema includes
    # answer_query (include_answer_query=True), safe to pop.
    b._hash_fields["tools_schema"] = [
        e for e in b._hash_fields["tools_schema"]
        if e["function"]["name"] != "answer_query"
    ]
    d = diff_built(a, b)
    tool_line = next(s for s in d["hashed_field_diffs"] if s.startswith("tools_schema:"))
    assert "-answer_query" in tool_line


def test_render_diff_reload_says_required():
    text = render_diff(diff_built(*_mutated_built()))
    assert "⚠" in text
    assert "RELOAD REQUIRED" in text
    assert "invalidate parquet" in text


def test_diff_with_no_hash_change_keeps_bake_diffs():
    """spec_hash equal but a bake param differs → no reload, but diff is shown."""
    a = build_harness(V1, mode="rl", answerer=None)
    b = build_harness(V1, mode="rl", answerer=None)
    b._bake_params = copy.deepcopy(b._bake_params)
    b._bake_params["max_event_steps"] = 99
    d = diff_built(a, b)
    assert d["reload_required"] is False
    assert any("max_event_steps: 24 → 99" in s for s in d["bake_param_diffs"])


# ---------------------------------------------------------------- show


def test_summarize_spec_fields():
    s = summarize_spec(V1)
    assert s["version"] == V1
    assert s["forked_from"] is None
    assert s["spec_hash"] == EXPECTED_SPEC_HASH
    assert s["spec_hash_short"] == EXPECTED_SPEC_HASH[:8]
    assert s["system_prompt"]["chars"] > 0
    assert set(s["event_prompts"]) == {
        "ingest_off", "ingest_window", "ingest_tool", "query"
    }
    assert s["policy_tools"] == [
        "memory_search", "create_memory", "update_memory",
        "delete_memory", "answer_query", "finish_event",
    ]
    assert "agentic_search_limit" in s["hashed_scalars"]


def test_render_summary_smoke():
    text = render_summary(summarize_spec(V1))
    assert V1 in text
    assert "3198fc1a" in text
    assert "memory_search" in text


# ---------------------------------------------------------------- CLI


def test_cli_show_ok(capsys):
    rc = main(["show", V1])
    out = capsys.readouterr().out
    assert rc == 0
    assert V1 in out and "3198fc1a" in out


def test_cli_diff_self_ok(capsys):
    rc = main(["diff", V1, V1])
    out = capsys.readouterr().out
    assert rc == 0
    assert "✓" in out and "REUSABLE" in out


def test_cli_show_unknown_version(capsys):
    rc = main(["show", "nope"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "nope" in err and "v4_3" in err


def test_cli_diff_needs_two_args(capsys):
    rc = main(["diff", V1])
    assert rc == 2
    assert "usage" in capsys.readouterr().err


def test_cli_unknown_subcommand(capsys):
    rc = main(["bogus"])
    assert rc == 2
    assert "unknown subcommand" in capsys.readouterr().err


def test_cli_list_still_default(capsys):
    rc = main([])
    out = capsys.readouterr().out
    assert rc == 0
    assert V1 in out
