"""Harness CLI — ``python -m uni_mem.harness``.

Subcommands:
  ``list`` / ``ls``        — print registered versions (default).
  ``show <version>``       — print a human-readable summary of one version's
                             spec (hashed surface + bake_params). [E2]
  ``diff <vA> <vB>``       — compare two versions and判定 whether a fork needs an
                             SFT reload (spec_hash differs) vs only reward/runtime
                             changed (bake_params). [E2]
  ``snapshot <version>``   — (re)generate the version's ``_golden/`` snapshot
                             from ``build_harness`` (E1 drift gate / living doc).
"""
from __future__ import annotations

import sys

from .diffview import diff_specs, render_diff, render_summary, summarize_spec
from .golden import write_golden
from .registry import get_spec, list_versions


def _cmd_snapshot(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m uni_mem.harness snapshot <version>", file=sys.stderr)
        return 2
    version = argv[0]
    get_spec(version)  # KeyError with the known-versions list if unknown
    written = write_golden(version)
    print(f"wrote {len(written)} golden files for {version}:")
    for path in written:
        print(f"  {path}")
    return 0


def _cmd_show(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m uni_mem.harness show <version>", file=sys.stderr)
        return 2
    try:
        summary = summarize_spec(argv[0])
    except KeyError as exc:
        print(f"harness: {exc}", file=sys.stderr)
        return 2
    print(render_summary(summary))
    return 0


def _cmd_diff(argv: list[str]) -> int:
    if len(argv) != 2:
        print(
            "usage: python -m uni_mem.harness diff <versionA> <versionB>",
            file=sys.stderr,
        )
        return 2
    try:
        diff = diff_specs(argv[0], argv[1])
    except KeyError as exc:
        print(f"harness: {exc}", file=sys.stderr)
        return 2
    print(render_diff(diff))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("list", "ls"):
        for name in list_versions():
            print(name)
        return 0
    if argv[0] == "snapshot":
        return _cmd_snapshot(argv[1:])
    if argv[0] == "show":
        return _cmd_show(argv[1:])
    if argv[0] == "diff":
        return _cmd_diff(argv[1:])
    print(
        f"harness: unknown subcommand {argv[0]!r} "
        "(expected: list | show | diff | snapshot)",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
