"""Make a transformers-5.x HF export readable by transformers 4.57.6.

The script is intentionally small and only edits ``config.json``.  A Qwen3
export written by transformers 5.x may keep ``rope_theta`` only inside
``rope_parameters``; transformers 4.57.6 ignores that field and silently uses
10000.  The BASE model supplies the authoritative value (5000000 for
Qwen3-4B-Instruct-2507).

Run this from the vLLM environment.  Without ``--apply`` it is a dry run:

    python -m uni_mem.sft.fix_hf_rope_for_tf4 \
        --model-dir /path/to/merged_hf \
        --base /path/to/Qwen3-4B-Instruct-2507

Add ``--apply`` to write the fix.  The original config is preserved as
``config.json.before-rope-fix`` and the file is reloaded with transformers
4.57.6 before the command succeeds.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any


SUPPORTED_TRANSFORMERS = "4.57.6"
BACKUP_NAME = "config.json.before-rope-fix"


def _number(value: Any, *, label: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number, got {value!r}")
    if not math.isfinite(float(value)):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return value


def _same_number(a: Any, b: Any) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing file: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def base_rope_theta(base_raw: dict[str, Any]) -> int | float:
    value = base_raw.get("rope_theta")
    if value is None:
        raise ValueError("BASE config.json has no top-level rope_theta")
    return _number(value, label="BASE rope_theta")


def plan_patch(base_raw: dict[str, Any], merged_raw: dict[str, Any]) -> tuple[int | float, list[str]]:
    """Validate both views and return the authoritative theta plus changes."""
    want = base_rope_theta(base_raw)
    top = merged_raw.get("rope_theta")
    nested = merged_raw.get("rope_parameters")
    nested_theta = None
    if nested is not None:
        if not isinstance(nested, dict):
            raise ValueError("merged rope_parameters must be a JSON object")
        if "rope_theta" in nested:
            nested_theta = _number(
                nested["rope_theta"], label="merged rope_parameters.rope_theta"
            )

    if top is not None:
        top = _number(top, label="merged rope_theta")
        if not _same_number(top, want):
            raise ValueError(f"merged top-level rope_theta={top!r} disagrees with BASE={want!r}")
    if nested_theta is not None and not _same_number(nested_theta, want):
        raise ValueError(
            "merged rope_parameters.rope_theta="
            f"{nested_theta!r} disagrees with BASE={want!r}"
        )

    changes: list[str] = []
    if top is None:
        changes.append(f"add top-level rope_theta={want}")
    if nested_theta is not None and not _same_number(nested_theta, want):
        # Kept for clarity; disagreement currently raises above.
        changes.append(f"align rope_parameters.rope_theta={want}")
    return want, changes


def patch_raw(merged_raw: dict[str, Any], theta: int | float) -> list[str]:
    changes: list[str] = []
    if not _same_number(merged_raw.get("rope_theta"), theta):
        merged_raw["rope_theta"] = theta
        changes.append(f"rope_theta={theta}")
    nested = merged_raw.get("rope_parameters")
    if isinstance(nested, dict) and not _same_number(nested.get("rope_theta"), theta):
        nested["rope_theta"] = theta
        changes.append(f"rope_parameters.rope_theta={theta}")
    return changes


def require_transformers() -> Any:
    try:
        import transformers
    except Exception as exc:  # pragma: no cover - environment failure
        raise SystemExit(f"[rope-fix] cannot import transformers: {exc}") from exc
    version = getattr(transformers, "__version__", "unknown")
    if version != SUPPORTED_TRANSFORMERS:
        raise SystemExit(
            f"[rope-fix] wrong transformers version: {version}; "
            f"run this script in transformers {SUPPORTED_TRANSFORMERS}"
        )
    return transformers


def validate_with_transformers(model_dir: Path, base_dir: Path, transformers: Any) -> None:
    from transformers import AutoConfig

    base_cfg = AutoConfig.from_pretrained(
        str(base_dir), local_files_only=True, trust_remote_code=False
    )
    merged_cfg = AutoConfig.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False
    )
    want = getattr(base_cfg, "rope_theta", None)
    got = getattr(merged_cfg, "rope_theta", None)
    if not _same_number(got, want):
        raise RuntimeError(
            f"4.x validation failed: BASE rope_theta={want!r}, "
            f"merged rope_theta={got!r}"
        )
    print(f"[rope-fix] 4.x validation PASS: rope_theta={got}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Patch a transformers-5.x HF export for transformers 4.57.6."
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument(
        "--apply", action="store_true", help="write the patch; otherwise dry-run"
    )
    args = parser.parse_args(argv)

    transformers = require_transformers()
    model_dir = args.model_dir.resolve()
    base_dir = args.base.resolve()
    model_config = model_dir / "config.json"
    base_config = base_dir / "config.json"
    if not model_dir.is_dir():
        raise SystemExit(f"[rope-fix] model directory does not exist: {model_dir}")
    if not base_dir.is_dir():
        raise SystemExit(f"[rope-fix] base directory does not exist: {base_dir}")

    base_raw = load_json(base_config)
    merged_raw = load_json(model_config)
    theta, changes = plan_patch(base_raw, merged_raw)
    print(f"[rope-fix] python: {sys.executable}")
    print(f"[rope-fix] transformers: {transformers.__version__}")
    print(f"[rope-fix] model: {model_dir}")
    print(f"[rope-fix] base:  {base_dir}")
    print(f"[rope-fix] BASE rope_theta: {theta}")

    if not changes:
        print("[rope-fix] config already has the expected top-level rope_theta")
    else:
        print("[rope-fix] planned changes: " + "; ".join(changes))

    if args.apply and changes:
        backup = model_config.with_name(BACKUP_NAME)
        if not backup.exists():
            shutil.copy2(model_config, backup)
            print(f"[rope-fix] backup: {backup}")
        patch_raw(merged_raw, theta)
        model_config.write_text(
            json.dumps(merged_raw, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[rope-fix] wrote: {model_config}")
    elif changes:
        print("[rope-fix] dry-run only; add --apply to write the fix")
        print(
            "[rope-fix] post-apply validation is skipped because the current "
            "config is expected to fail 4.x RoPE validation"
        )
        return 0

    validate_with_transformers(model_dir, base_dir, transformers)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
