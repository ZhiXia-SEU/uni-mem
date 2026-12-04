"""Harness ``show`` / ``diff`` logic (E2) — backs ``python -m uni_mem.harness``.

The point of ``diff`` is to answer, for a fork, the only question that matters
before reusing SFT data: **did this change touch a field that goes into
``spec_hash`` (→ old parquet/checkpoint is invalid, regenerate SFT) or only a
``bake_params`` field (reward weights / runtime guards → no reload)?**

Single-source-of-truth (mirrors ``golden.py``): we do NOT re-derive "which
fields are hashed" here — that would be free to drift from what ``builder.py``
actually hashes. Instead we ``build_harness(v, mode="rl", answerer=None)`` and
read the realized ``_hash_fields`` / ``_bake_params`` / ``manifest()`` straight
off the built artifact. So the diff's notion of the hashed surface is, by
construction, identical to the digest's input (``builder.py`` ``hash_fields`` /
``bake_params`` blocks).

``mode="rl", answerer=None`` is the canonical projection (same as the golden
snapshot): ``_hash_fields`` is answerer/mode-independent, and the two
consumption-derived ``bake_params`` keys (``mode`` / ``include_answer_query``)
are equal on both sides of a diff, so they never show up as spurious diffs.

Compute (``summarize_spec`` / ``diff_built`` / ``diff_specs``) returns plain
dicts so tests can assert structure; ``render_*`` turns them into the human text
the CLI prints. The two stay split so a test can exercise the verdict logic
without scraping stdout.
"""
from __future__ import annotations

from typing import Any

from .builder import build_harness
from .registry import get_spec
from .spec import BuiltHarness

# Canonical projection for spec-to-spec comparison (see module docstring).
_DIFF_MODE = "rl"

# The hashed-field keys that are plain scalars (everything in _hash_fields except
# the long-text/structured ones rendered specially). Kept as a tuple so ``show``
# and ``diff`` enumerate the SAME set.
_HASHED_SCALAR_KEYS = (
    "memory_id_alias",
    "ingestion_chunk_size",
    "agentic_search_limit",
    "agentic_query_search_limit",
    "recent_dialogue_k",
    "recent_dialogue_mode",
    "include_read_recent_dialogue",
)


def _build_canonical(version: str) -> BuiltHarness:
    """Build the answerer-independent projection used by both show and diff."""
    return build_harness(version, mode=_DIFF_MODE, answerer=None)


def _first_line(text: str) -> str:
    return text.split("\n", 1)[0] if text else ""


def _tools_by_name(schema: list[dict]) -> dict[str, dict]:
    """Index an OpenAI-shape tool schema by function name for tool-level diff."""
    out: dict[str, dict] = {}
    for entry in schema:
        name = entry.get("function", {}).get("name")
        if name is not None:
            out[name] = entry
    return out


# ---------------------------------------------------------------- show


def summarize_spec(version: str) -> dict[str, Any]:
    """Structured, human-oriented summary of one harness version (``show``)."""
    spec = get_spec(version)
    built = _build_canonical(version)
    hf = built._hash_fields
    manifest = built.manifest()
    spec_hash = manifest["spec_hash"]

    event_prompts = {k: len(v) for k, v in hf["event_prompts"].items()}
    return {
        "version": version,
        "forked_from": spec.forked_from,
        "env_name": spec.env_name,
        "spec_hash": spec_hash,
        "spec_hash_short": spec_hash[:8],
        "system_prompt": {
            "chars": len(hf["system_prompt"]),
            "first_line": _first_line(hf["system_prompt"]),
        },
        "event_prompts": event_prompts,
        "policy_tools": list(built.agent_args["tool_map"].keys()),
        "hashed_scalars": {k: hf[k] for k in _HASHED_SCALAR_KEYS},
        "bake_params": dict(built._bake_params),
    }


def render_summary(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"harness: {summary['version']}")
    forked = summary["forked_from"]
    lines.append(f"  forked_from: {forked if forked is not None else '(root)'}")
    lines.append(f"  env_name:    {summary['env_name']}")
    lines.append(
        f"  spec_hash:   {summary['spec_hash_short']}  ({summary['spec_hash']})"
    )
    lines.append("")
    sp = summary["system_prompt"]
    lines.append(f"  system_prompt: {sp['chars']} chars — {sp['first_line']!r}")
    lines.append("  event_prompts:")
    for name, chars in summary["event_prompts"].items():
        lines.append(f"    {name:<14} {chars} chars")
    lines.append("  policy tools:  " + ", ".join(summary["policy_tools"]))
    lines.append("")
    lines.append("  hashed scalars (change → SFT reload):")
    for k, v in summary["hashed_scalars"].items():
        lines.append(f"    {k:<28} = {v}")
    lines.append("")
    lines.append("  bake_params (change → no reload):")
    bp = summary["bake_params"]
    lines.append(f"    reward_defaults = {bp.get('reward_defaults')}")
    for k in (
        "strict_agentic_protocol",
        "max_event_steps",
        "max_consecutive_invalid_actions",
        "max_consecutive_duplicate_search",
        "max_event_output_tokens",
    ):
        lines.append(f"    {k:<32} = {bp.get(k)}")
    return "\n".join(lines)


# ---------------------------------------------------------------- diff


def _diff_hash_fields(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Field-level diff of two ``_hash_fields`` dicts (these gate parquet reuse).

    Long text (system_prompt, each event prompt) is reported as a char-count
    delta rather than dumped; tools_schema is compared per tool name.
    """
    diffs: list[str] = []

    if a["system_prompt"] != b["system_prompt"]:
        diffs.append(
            f"system_prompt: changed ({len(a['system_prompt'])} → "
            f"{len(b['system_prompt'])} chars)"
        )

    ep_a, ep_b = a["event_prompts"], b["event_prompts"]
    for key in ("ingest_off", "ingest_window", "ingest_tool", "query"):
        if ep_a.get(key) != ep_b.get(key):
            diffs.append(
                f"event_prompts.{key}: changed "
                f"({len(ep_a.get(key, ''))} → {len(ep_b.get(key, ''))} chars)"
            )

    ta, tb = _tools_by_name(a["tools_schema"]), _tools_by_name(b["tools_schema"])
    removed = [n for n in ta if n not in tb]
    added = [n for n in tb if n not in ta]
    if removed or added:
        parts = [f"-{n}" for n in removed] + [f"+{n}" for n in added]
        diffs.append("tools_schema: " + " ".join(parts))
    for name in ta:
        if name in tb and ta[name] != tb[name]:
            diffs.append(f"tools_schema[{name}]: schema changed")

    for key in _HASHED_SCALAR_KEYS:
        if a.get(key) != b.get(key):
            diffs.append(f"{key}: {a.get(key)} → {b.get(key)}")

    return diffs


def _diff_bake_params(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Diff two ``_bake_params`` dicts. ``reward_defaults`` is expanded per key.

    ``mode`` / ``include_answer_query`` / ``reward_overrides`` are consumption-
    derived and equal on both canonical builds, so they are skipped — only
    genuine spec-default differences (reward weights, runtime guards) surface.
    """
    diffs: list[str] = []
    skip = {"mode", "include_answer_query", "reward_overrides"}

    rd_a = a.get("reward_defaults", {}) or {}
    rd_b = b.get("reward_defaults", {}) or {}
    for key in sorted(set(rd_a) | set(rd_b)):
        if rd_a.get(key) != rd_b.get(key):
            diffs.append(f"reward_defaults.{key}: {rd_a.get(key)} → {rd_b.get(key)}")

    for key in sorted(set(a) | set(b)):
        if key in skip or key == "reward_defaults":
            continue
        if a.get(key) != b.get(key):
            diffs.append(f"{key}: {a.get(key)} → {b.get(key)}")

    return diffs


def diff_built(a: BuiltHarness, b: BuiltHarness) -> dict[str, Any]:
    """Pure verdict over two built harnesses (testable without the registry)."""
    ha = a.manifest()["spec_hash"]
    hb = b.manifest()["spec_hash"]
    return {
        "version_a": a.version,
        "version_b": b.version,
        "hash_a": ha,
        "hash_b": hb,
        "reload_required": ha != hb,
        "hashed_field_diffs": _diff_hash_fields(a._hash_fields, b._hash_fields),
        "bake_param_diffs": _diff_bake_params(a._bake_params, b._bake_params),
    }


def diff_specs(version_a: str, version_b: str) -> dict[str, Any]:
    """Build both canonically and diff them."""
    return diff_built(_build_canonical(version_a), _build_canonical(version_b))


def render_diff(diff: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"diff: {diff['version_a']} → {diff['version_b']}")
    lines.append("")
    if diff["reload_required"]:
        lines.append(
            f"⚠ spec_hash differs: {diff['hash_a'][:8]} → {diff['hash_b'][:8]}"
            "  →  SFT RELOAD REQUIRED"
        )
        lines.append(
            f"  a {diff['version_b']} parquet/checkpoint won't pass the RL "
            "hard-check; regenerate SFT data."
        )
    else:
        lines.append(
            f"✓ spec_hash identical: {diff['hash_a'][:8]}  →  REUSABLE (no reload)"
        )
        lines.append("  SFT data is interchangeable across these versions.")

    lines.append("")
    hfd = diff["hashed_field_diffs"]
    if hfd:
        lines.append("  hashed fields changed (these invalidate parquet):")
        for d in hfd:
            lines.append(f"    {d}")
    else:
        lines.append("  (no hashed-field differences)")

    lines.append("")
    bpd = diff["bake_param_diffs"]
    if bpd:
        lines.append("  bake_params changed (reward/runtime only — no reload):")
        for d in bpd:
            lines.append(f"    {d}")
    else:
        lines.append("  (no bake_params differences)")

    return "\n".join(lines)
