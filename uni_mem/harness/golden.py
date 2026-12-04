"""Golden snapshot serializer for a built harness (E1).

A version's ``_golden/`` directory holds a deterministic JSON snapshot of what
``build_harness`` produces — a drift gate (``test_harness_golden.py`` rebuilds
and compares) and a living document ("look once, know what this version is").

``serialize_built`` is the SINGLE serializer shared by the ``snapshot`` CLI and
the golden test, so the two can never drift. ``BuiltHarness.env_args`` /
``agent_args`` carry non-JSON objects (a ``functools.partial`` reward, a tool
class map, the env class, the frozen ``EventPromptBundle``); each gets a stable,
readable placeholder rather than a repr that could vary across runs.

The canonical snapshot projects ``mode="rl", answerer=None`` with the load-
bearing runtime knobs (``max_steps``/``qa_sample_size``) the RL entry always
supplies — rl is the frozen/red-line path and its ``env_args`` is the scalar
superset. The per-mode value differences are already pinned by
``test_harness_spec.py``; the golden adds a whole-bundle drift gate on top.
"""
from __future__ import annotations

import functools
import importlib
import json
from pathlib import Path
from typing import Any

from .builder import build_harness
from .spec import BuiltHarness, EventPromptBundle

GOLDEN_DIRNAME = "_golden"

# The canonical projection the snapshot + golden test agree on.
CANONICAL_MODE = "rl"
CANONICAL_RUNTIME_OVERRIDES = {"max_steps": 50, "qa_sample_size": 8}

# The four golden files (each value of the returned payload maps to <key>.json).
GOLDEN_FILES = ("agent_args", "env_args", "tools_schema", "manifest")


def _serialize_tool_map(tool_map: dict[str, type]) -> list[str]:
    """Ordered list of tool ``NAME`` strings.

    Use ``.NAME`` (stable, e.g. ``"memory_search"``) not ``cls.__name__`` — the
    tuned search class is dynamically named ``MemorySearchToolLimit10``, which
    would make the golden churn with the limit. The baked ``limit`` default is
    already captured in ``tools_schema``.
    """
    out: list[str] = []
    for name, cls in tool_map.items():
        out.append(getattr(cls, "NAME", name))
    return out


def _serialize_reward_fn(reward_fn: Any) -> dict:
    """Placeholder capturing the reward callable + its baked keywords.

    A bare ``memory_reward_fn`` (sft) → ``partial=False, keywords={}``; an
    eval/rl ``functools.partial`` → its keyword shaping (all JSON-safe scalars /
    lists; tuples coerced to lists) so the reward projection is visible.
    """
    if isinstance(reward_fn, functools.partial):
        func = reward_fn.func
        keywords = {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in sorted(reward_fn.keywords.items())
        }
        return {
            "__callable__": getattr(func, "__name__", repr(func)),
            "partial": True,
            "keywords": keywords,
        }
    return {
        "__callable__": getattr(reward_fn, "__name__", repr(reward_fn)),
        "partial": False,
        "keywords": {},
    }


def _serialize_value(key: str, value: Any) -> Any:
    """Project one env_args/agent_args value to a JSON-safe placeholder."""
    if key == "tool_map" and isinstance(value, dict):
        return _serialize_tool_map(value)
    if key == "reward_fn":
        return _serialize_reward_fn(value)
    if key == "external_answerer":
        return f"__answerer__:{'None' if value is None else 'present'}"
    if key == "reward_judge":
        return f"__reward_judge__:{'None' if value is None else 'present'}"
    if key == "event_prompts" and isinstance(value, EventPromptBundle):
        return {
            "ingest_off": value.ingest_off,
            "ingest_window": value.ingest_window,
            "ingest_tool": value.ingest_tool,
            "query": value.query,
        }
    return value


def serialize_built(built: BuiltHarness) -> dict[str, Any]:
    """Return the four golden payloads keyed by :data:`GOLDEN_FILES`.

    Deterministic and JSON-safe: runtime objects become readable placeholders;
    everything else passes through. The env class is recorded by name.

    The result is normalized through a JSON round-trip so it equals what a
    write+read of the golden file yields (e.g. the manifest's
    ``exclude_categories`` tuple becomes a list). That makes the golden drift
    test a pure structural compare — newline/EOL agnostic, so an OneDrive
    CRLF flip on the working tree can't spuriously fail it.
    """
    agent_args = {k: _serialize_value(k, v) for k, v in built.agent_args.items()}
    env_args = {k: _serialize_value(k, v) for k, v in built.env_args.items()}
    env_args["env_class"] = built.env_class.__name__
    payload = {
        "agent_args": agent_args,
        "env_args": env_args,
        "tools_schema": built.tools_schema,
        "manifest": built.manifest(),
    }
    return json.loads(json.dumps(payload, ensure_ascii=False))


def build_canonical(version: str) -> BuiltHarness:
    """The one projection snapshot + golden test agree on (see module docstring)."""
    return build_harness(
        version,
        mode=CANONICAL_MODE,
        answerer=None,
        runtime_overrides=dict(CANONICAL_RUNTIME_OVERRIDES),
    )


def golden_dir(version: str) -> Path:
    """Resolve ``versions/<version>/_golden`` from the package's ``__file__``.

    Path-based (not cwd-based) so it is stable across working directories and
    the OneDrive checkout.
    """
    mod = importlib.import_module(f"uni_mem.harness.versions.{version}")
    pkg_file = mod.__file__
    if pkg_file is None:  # pragma: no cover - namespace package guard
        raise RuntimeError(f"cannot resolve package dir for version {version!r}")
    return Path(pkg_file).parent / GOLDEN_DIRNAME


def _dumps(payload: Any) -> str:
    # Same formatting contract as manifest.write_manifest: sorted keys, 2-space
    # indent, real (non-ASCII) bytes for em-dashes, trailing newline.
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def write_golden(version: str) -> list[Path]:
    """Build the canonical projection and write the four ``_golden/*.json``.

    Returns the written paths. Used by the ``snapshot`` CLI.
    """
    payload = serialize_built(build_canonical(version))
    out_dir = golden_dir(version)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for key in GOLDEN_FILES:
        path = out_dir / f"{key}.json"
        path.write_text(_dumps(payload[key]), encoding="utf-8")
        written.append(path)
    return written


def read_golden(version: str) -> dict[str, Any]:
    """Load the committed ``_golden/*.json`` for a version (golden test side)."""
    out_dir = golden_dir(version)
    return {
        key: json.loads((out_dir / f"{key}.json").read_text(encoding="utf-8"))
        for key in GOLDEN_FILES
    }
