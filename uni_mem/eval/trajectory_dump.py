"""Dump per-conversation LLM chat trajectories for offline inspection.

Writes pretty JSON artifacts under ``output_dir``:

* ``manifest.json`` — lightweight index of conversation ids to JSON files.
* ``by_conv/<task_id>.json`` — one pretty-printed JSON array of trajectory
  records for that conversation. Each record has
  ``{uid, task_id, reward, info, steps, messages}``.

The JSON files are never truncated so they stay faithful to what the LLM
actually saw and what the env returned at each step.

**Why we stitch across all steps (not just steps[-1]):** ``MemoryAgent`` trims
``self.messages`` to the current event round to keep previous events from
becoming implicit context. The final step's snapshot therefore only contains the tail.
Earlier steps' deepcopied snapshots still hold the trimmed-away content, so we
stitch adjacent snapshots by overlap to recover the complete chronological
history without globally deduping repeated tool results.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)


def _traj_id(traj: Any, idx: int) -> str:
    """Best-effort stable id for the trajectory's source task.

    Prefers ``traj.task["conversation_id"]`` (set by the engine when it
    constructs the env), falls back to ``traj.info["task_id"]``, finally
    to a positional ``trajN`` slug.
    """
    task = getattr(traj, "task", None) or {}
    cid = str(task.get("conversation_id", "") or "")
    if cid:
        return cid
    info = getattr(traj, "info", None) or {}
    cid = str(info.get("task_id", "") or "")
    return cid or f"traj{idx}"


def _safe_conv_id(cid: str, idx: int) -> str:
    """Filesystem-safe conversation id slug."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in cid)[:80] or f"traj{idx}"


def _msg_fingerprint(msg: dict) -> tuple:
    """Comparable identity for stitching overlapping step snapshots.

    Tool call ids and structured assistant tool_calls are included so the
    overlap check distinguishes adjacent messages that share plain content.
    This fingerprint is intentionally local to snapshot stitching; using it as
    a trajectory-global dedupe key loses legitimate repeated tool results.
    """
    role = str(msg.get("role", ""))
    content_raw = msg.get("content", "")
    content = "" if content_raw is None else str(content_raw)
    tool_call_id = str(msg.get("tool_call_id", "") or "")
    tool_calls = msg.get("tool_calls")
    if tool_calls:
        try:
            tc_serial = json.dumps(tool_calls, sort_keys=True, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            tc_serial = str(tool_calls)
    else:
        tc_serial = ""
    return (role, content, tool_call_id, tc_serial)


def _common_prefix_len(left: list[tuple], right: list[tuple]) -> int:
    """Length of the equal prefix shared by two fingerprint lists."""
    limit = min(len(left), len(right))
    i = 0
    while i < limit and left[i] == right[i]:
        i += 1
    return i


def _snapshot_append_start(prev: list[dict], curr: list[dict]) -> int:
    """Return the index in ``curr`` where new messages begin.

    rllm Step snapshots are usually cumulative within one event, but
    MemoryAgent trims at event boundaries. The trimmed snapshot commonly looks
    like ``[system] + previous_round_tail + new_messages``. We therefore stitch
    by adjacent-snapshot overlap rather than by global message dedupe.
    """
    if not prev or not curr:
        return 0

    prev_fp = [_msg_fingerprint(m) for m in prev]
    curr_fp = [_msg_fingerprint(m) for m in curr]

    best = _common_prefix_len(prev_fp, curr_fp)

    starts = [0]
    if (
        len(curr_fp) > 1
        and prev_fp
        and curr_fp[0] == prev_fp[0]
        and str(curr[0].get("role", "")) == "system"
    ):
        starts.append(1)

    for start in starts:
        max_len = min(len(prev_fp), len(curr_fp) - start)
        for length in range(max_len, 0, -1):
            if prev_fp[-length:] != curr_fp[start : start + length]:
                continue
            end = start + length
            # A one-message non-prefix overlap is too easy to hit with repeated
            # tool outputs. Prefer a harmless duplicate over dropping content.
            if length < 2 and end > best:
                continue
            if end > best:
                best = end
            break

    return best


def _full_messages(traj: Any) -> list[dict]:
    """Stitch chat snapshots across every step in chronological order.

    Adjacent snapshots overlap heavily within an event, while event-boundary
    trimming can remove older rounds from later snapshots. Stitching each
    snapshot against the previous one preserves trimmed-away history without
    globally deduping repeated tool messages from different events.
    """
    steps = getattr(traj, "steps", None) or []
    if not steps:
        return []
    out: list[dict] = []
    prev_snapshot: list[dict] = []
    for step in steps:
        snapshot = [m for m in (getattr(step, "chat_completions", None) or []) if isinstance(m, dict)]
        append_start = _snapshot_append_start(prev_snapshot, snapshot)
        out.extend(snapshot[append_start:])
        prev_snapshot = snapshot
    return out


def _step_records(traj: Any) -> list[dict]:
    """Serializable step/event timeline without duplicating chat snapshots."""
    out: list[dict] = []
    steps = getattr(traj, "steps", None) or []
    for i, step in enumerate(steps):
        out.append(
            {
                "step_index": i,
                "reward": float(getattr(step, "reward", 0.0) or 0.0),
                "done": bool(getattr(step, "done", False)),
                "info": dict(getattr(step, "info", {}) or {}),
            }
        )
    return out


def _to_record(traj: Any, idx: int) -> dict:
    """Serializable dict for one trajectory (untruncated, all-steps union)."""
    return {
        "uid": str(getattr(traj, "uid", "") or ""),
        "task_id": _traj_id(traj, idx),
        "reward": float(getattr(traj, "reward", 0.0) or 0.0),
        "info": dict(getattr(traj, "info", {}) or {}),
        "steps": _step_records(traj),
        "messages": _full_messages(traj),
    }


def dump_trajectories(
    trajectories: Iterable[Any],
    output_dir: str | Path,
) -> Path:
    """Persist every trajectory under ``output_dir``.

    Returns the directory path so the caller can log / surface it.
    """
    trajs = list(trajectories)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    by_conv = out / "by_conv"
    by_conv.mkdir(parents=True, exist_ok=True)

    target_paths = {
        by_conv / f"{_safe_conv_id(_traj_id(traj, i), i)}.json"
        for i, traj in enumerate(trajs)
    }
    stale_paths = {path.with_suffix(".jsonl") for path in target_paths}
    for path in target_paths | stale_paths:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as e:
            logger.warning("Failed to clear old trajectory dump %s: %s", path, e)

    manifest: dict[str, Any] = {
        "total_trajectories": len(trajs),
        "conversations": {},
    }
    records_by_conv: dict[str, list[dict]] = {}
    for i, traj in enumerate(trajs):
        cid = _traj_id(traj, i)
        safe_cid = _safe_conv_id(cid, i)
        json_path = by_conv / f"{safe_cid}.json"
        try:
            rec = _to_record(traj, i)
        except (TypeError, ValueError) as e:
            logger.warning("Failed to serialize trajectory %d (%s): %s", i, cid, e)
            continue

        records_by_conv.setdefault(str(json_path), []).append(rec)
        entry = manifest["conversations"].setdefault(
            cid,
            {
                "task_id": cid,
                "path": json_path.relative_to(out).as_posix(),
                "num_trajectories": 0,
            },
        )
        entry["num_trajectories"] += 1

    for path_str, records in records_by_conv.items():
        path = Path(path_str)
        try:
            path.write_text(
                json.dumps(records, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
        except OSError as e:
            logger.warning("Failed to write trajectory dump %s: %s", path, e)

    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    logger.info(
        "Dumped %d trajectories to %s (%d per-conversation json files)",
        len(trajs), out, len(manifest["conversations"]),
    )
    return out
