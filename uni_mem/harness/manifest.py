"""Harness manifest: content hash + on-disk binding between a harness version
and the parquet / checkpoint it produced.

The ``spec_hash`` covers ONLY the fields that, if changed, would invalidate an
already-generated SFT parquet: the realized prompt text, the policy tool JSON
schema (including the baked memory_search ``limit`` default), and the scalars
that surface in obs/prompt text. It deliberately EXCLUDES:

  * reward weights and runtime guards (recorded in ``bake_params`` only — they
    don't change the baked messages), and
  * ``include_answer_query`` — which tool set the *consuming* mode realizes
    (self-answer SFT always has answer_query; an external-answerer RL run drops
    it). Baking that into the hash would make a legitimate
    "self-answer SFT → external-answerer RL on the same version" pipeline fail
    the Phase-B hard check. So the hash always canonicalizes the tool schema
    with ``include_answer_query=True`` and records the actual flag in
    ``bake_params`` instead. (User decision; supersedes plan.md §2.6 wording.)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MANIFEST_FILENAME = "harness.json"


class HarnessMismatchError(RuntimeError):
    """Raised when an on-disk manifest's spec_hash != the expected one."""


def compute_spec_hash_from_fields(hash_fields: dict[str, Any]) -> str:
    """Digest the realized, answerer-independent hash inputs.

    Determinism: ``sort_keys`` (insertion order can't drift the hash),
    ``separators`` without whitespace, ``ensure_ascii=False`` so prompts'
    em-dashes / non-ASCII hash by their real bytes consistently. Tool schemas go
    through the same ``json.dumps(sort_keys=True)`` so per-tool property order is
    canonicalized. Digest = sha256, first 16 hex (64 bits) per plan §2.6.
    """
    blob = json.dumps(
        hash_fields,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def write_manifest(dir_path: str | Path, manifest: dict) -> Path:
    """Write ``<dir>/harness.json``. Returns the written path."""
    out = Path(dir_path) / MANIFEST_FILENAME
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out


def read_manifest(dir_path: str | Path) -> dict:
    """Read ``<dir>/harness.json``. Raises FileNotFoundError if absent."""
    path = Path(dir_path) / MANIFEST_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest(dir_path: str | Path, *, expected: dict) -> None:
    """Assert the manifest on disk binds to the expected harness.

    Raises :class:`HarnessMismatchError` if the stored ``spec_hash`` differs from
    ``expected["spec_hash"]``, naming both versions and hashes. Field-level
    "which hash input differs" is left to the ``diff`` CLI (E2), which has both
    realized specs in memory and can recompute.
    """
    verify_manifest_file(Path(dir_path) / MANIFEST_FILENAME, expected=expected)


def verify_manifest_file(path: str | Path, *, expected: dict) -> None:
    """Assert that a manifest file binds to ``expected``.

    This is the path-level primitive used by both directory checkpoints and
    file sidecars.  It intentionally lets ``FileNotFoundError`` propagate.
    """
    found = json.loads(Path(path).read_text(encoding="utf-8"))
    if found.get("spec_hash") != expected.get("spec_hash"):
        raise HarnessMismatchError(
            "harness manifest mismatch: on-disk "
            f"version={found.get('version')!r} spec_hash={found.get('spec_hash')!r} "
            f"!= expected version={expected.get('version')!r} "
            f"spec_hash={expected.get('spec_hash')!r}. The checkpoint/parquet was "
            "produced by a different harness version — regenerate SFT data or "
            "point --harness-version at the matching version."
        )
