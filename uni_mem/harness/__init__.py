"""Versioned agent harness.

``build_harness(version, *, mode)`` is the single source that assembles the
agent/env wiring eval / sft / rl consume. ``get_spec`` / ``list_versions``
expose the registry. Importing this package self-registers all versions.

See ``docs/refactor_harness_versioning/`` for the design and ``versions/`` for
how to fork a new version.
"""
from __future__ import annotations

from . import versions as _versions  # noqa: F401  (side-effect: registers versions)
from .builder import build_harness
from .registry import get_spec, list_versions

__all__ = ["build_harness", "get_spec", "list_versions"]
