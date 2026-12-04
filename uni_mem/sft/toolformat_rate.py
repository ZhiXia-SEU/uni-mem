"""Tool-call format-legality rate from run_eval --dump-trajectories output.

Reads a run_eval ``--dump-trajectories`` output dir and computes, per checkpoint,
how often the policy produced a well-formed tool call. This is the RL-readiness
GATE from the SFT-checkpoint-selection brief (Step 1): a policy whose tool calls
don't parse into a legal action can't earn reward under GRPO, so it is
disqualified BEFORE ranking survivors on exploration metrics. Measured under the
RL sampling condition (T=1.0) — the sweep sets ``--temperature 1.0`` on the
run_eval call that produced this dump.

Three signals, cheapest-first (all read from the persisted dump, no live hooks):

1. step-level toolformat% (MAIN GATE): fraction of assistant turns that yielded
   >= 1 legal executable tool call. Reads ``step.info['step_format']`` (+1 legal
   / -1 no-legal-call), emitted per step by the env
   (agentic_memory_env._tag_step_info) and persisted verbatim by
   trajectory_dump. ``-1`` means the turn produced NO parseable executable call:
   empty action, all-unknown-name, raw-text wrap, or the rllm ToolAgent
   ``finish`` fallback (agentic has no finish tool, so it only appears on a parse
   failure). NOTE: a legal name whose EXECUTION later errors (write-before-search
   rejected, tool-not-allowed-this-event, ...) is still +1 — this gate is about
   parse/format legality, not semantic validity.

2. finish-bundled turns (DIAGNOSTIC): ``agentic_finish_bundled_turns`` — turns
   that bundled ``finish_event`` WITH another action (e.g. create_memory +
   finish_event in one step); the env rejects the bundle (finish_event_bundled).
   These are format-legal (+1 above) but behaviourally sloppy; a high count
   flags a policy that doesn't separate acting from finishing.

3. block-level parse-fail rate (DIAGNOSTIC, best-effort): scans assistant message
   text for ``<tool_call>...</tool_call>`` blocks and counts ``json.loads``
   failures — the literal "Error parsing tool call" numerator/denominator. N/A
   when the dump stored structured ``tool_calls`` instead of raw text.

Usage:
    python -m uni_mem.sft.toolformat_rate <run_eval_output_dir> [--json]

The arg may be the run_eval output dir, its ``trajectories/`` subdir, or the
``by_conv/`` dir directly — the by_conv locator tries all three.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Non-greedy so multiple blocks in one assistant turn are matched separately;
# DOTALL so a tool_call body spanning newlines is captured whole.
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def _find_by_conv(d: Path) -> Path:
    """Locate the by_conv/ dir that holds per-conversation trajectory JSON."""
    for cand in (d / "by_conv", d / "trajectories" / "by_conv", d):
        if cand.is_dir() and any(
            p.name != "manifest.json" for p in cand.glob("*.json")
        ):
            return cand
    raise SystemExit(f"[toolformat] no by_conv/*.json trajectory dump under {d}")


def _iter_records(by_conv: Path):
    """Yield each trajectory record dict across all by_conv/*.json files."""
    for jf in sorted(by_conv.glob("*.json")):
        if jf.name == "manifest.json":
            continue
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(f"[toolformat] skip unreadable {jf}: {e}", file=sys.stderr)
            continue
        if isinstance(data, list):
            for rec in data:
                if isinstance(rec, dict):
                    yield rec


def compute(by_conv: Path) -> dict:
    step_valid = step_invalid = 0
    finish_bundled = 0
    block_total = block_fail = 0
    n_traj = 0
    convs: set[str] = set()

    for rec in _iter_records(by_conv):
        n_traj += 1
        tid = str(rec.get("task_id", "") or "")
        if tid:
            convs.add(tid)

        # (1) step-level format + (2) finish-bundled (episode-cumulative counter,
        # so take the max seen across this trajectory's steps = its terminal value).
        max_bundled = 0
        for st in rec.get("steps", []) or []:
            info = st.get("info", {}) or {}
            sf = info.get("step_format")
            if sf == 1:
                step_valid += 1
            elif sf == -1:
                step_invalid += 1
            b = info.get("agentic_finish_bundled_turns")
            if isinstance(b, (int, float)) and int(b) > max_bundled:
                max_bundled = int(b)
        finish_bundled += max_bundled

        # (3) block-level parse-fail (best-effort): only recoverable when the
        # assistant content is raw <tool_call> text (not structured tool_calls).
        for m in rec.get("messages", []) or []:
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            content = m.get("content")
            if not isinstance(content, str) or "<tool_call>" not in content:
                continue
            for body in _TOOL_CALL_RE.findall(content):
                block_total += 1
                try:
                    json.loads(body.strip())
                except ValueError:
                    block_fail += 1

    step_total = step_valid + step_invalid
    return {
        "toolformat_pct": (step_valid / step_total) if step_total else None,
        "step_valid": step_valid,
        "step_invalid": step_invalid,
        "step_total": step_total,
        "finish_bundled_turns": finish_bundled,
        "block_parse_total": block_total,
        "block_parse_fail": block_fail,
        "block_parse_fail_rate": (block_fail / block_total) if block_total else None,
        "n_trajectories": n_traj,
        "n_conversations": len(convs),
    }


def _fmt_pct(x: float | None) -> str:
    return f"{x * 100:.2f}%" if x is not None else "N/A"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Tool-call format-legality rate from run_eval --dump-trajectories output."
    )
    p.add_argument(
        "eval_dir",
        type=Path,
        help="run_eval output dir (or its trajectories/ or by_conv/ subdir).",
    )
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON only.")
    args = p.parse_args(argv)

    by_conv = _find_by_conv(args.eval_dir)
    res = compute(by_conv)

    if args.json:
        print(json.dumps(res, ensure_ascii=False))
        return 0

    print(
        f"toolformat% (GATE)  : {_fmt_pct(res['toolformat_pct'])}  "
        f"({res['step_valid']}/{res['step_total']} steps produced a legal tool call)"
    )
    print(
        f"finish-bundled turns: {res['finish_bundled_turns']}  "
        f"(create+finish-style bundles, rejected by env)"
    )
    if res["block_parse_fail_rate"] is not None:
        print(
            f"block parse-fail    : {res['block_parse_fail']}/{res['block_parse_total']} = "
            f"{_fmt_pct(res['block_parse_fail_rate'])}  (literal <tool_call> JSON decode failures)"
        )
    else:
        print("block parse-fail    : N/A (dump stored structured tool_calls, not raw text)")
    print(f"trajectories={res['n_trajectories']} conversations={res['n_conversations']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
