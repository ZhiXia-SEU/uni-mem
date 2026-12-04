"""Aggregate pass@1 / pass@k / gap across k independent run_eval runs.

The SFT-checkpoint-selection brief ranks survivors of the format gate by
EXPLORATION headroom, not greedy accuracy. Pass@k coverage and the
Pass@k - Pass@1 gap are the strongest documented predictors: a checkpoint with
high pass@1 but small gap has spent its exploration budget; a large gap means
RL still has room to sharpen. Sampled at the RL temperature (T=1.0), NOT greedy.

Input: k ``records.json`` files, one per independent T=1.0 run of the SAME
checkpoint on the SAME eval split (the sweep runs run_eval k times and collects
them). Each records.json is ``[EvalRecord-as-dict, ...]`` with
``conversation_id`` / ``qa_index`` / ``category`` / ``is_correct_judge``.

Definitions (cat=5 / --exclude-categories dropped, unjudged records ignored):
  * pass@1 = mean over the k runs of that run's single-run judge accuracy
    (correct / judged). Averaging over runs de-noises the T=1.0 sampling.
  * pass@k = fraction of DISTINCT questions (conversation_id, qa_index) answered
    correctly in AT LEAST ONE of the k runs (union coverage).
  * gap = pass@k - pass@1  (>= 0; the exploration headroom RL can convert).
  * mean_f1 = mean over the k runs of that run's mean per-QA f1 (SAME judged
    denominator as pass@1). Token-overlap diagnostic, NOT the selection target.

Usage:
    python -m uni_mem.sft.aggregate_pass_at_k run0/records.json run1/records.json ... \
        [--exclude-categories 5] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load_records(path: Path) -> list[dict] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"[pass@k] skip unreadable {path}: {e}", file=sys.stderr)
        return None
    if not isinstance(data, list):
        print(f"[pass@k] skip {path}: not a records.json list", file=sys.stderr)
        return None
    return data


def compute(records_paths: list[Path], exclude_categories: set[str]) -> dict:
    per_run_acc: list[float] = []      # single-run accuracy for pass@1
    per_run_f1: list[float] = []       # single-run mean f1 (same judged denom as pass@1)
    q_judged: set[tuple] = set()       # distinct questions judged in >=1 run
    q_any_correct: set[tuple] = set()  # judged correct in >=1 run
    runs_used = 0

    for path in records_paths:
        recs = _load_records(path)
        if recs is None:
            continue
        judged = [
            r for r in recs
            if isinstance(r, dict)
            and r.get("is_correct_judge") is not None
            and str(r.get("category")) not in exclude_categories
        ]
        if not judged:
            print(f"[pass@k] {path}: 0 judged records (all None/excluded)", file=sys.stderr)
            continue
        runs_used += 1
        correct = sum(1 for r in judged if r.get("is_correct_judge"))
        per_run_acc.append(correct / len(judged))
        # Mean f1 over the SAME judged set, so this run's f1 shares pass@1's
        # denominator. f1 is a per-QA field present regardless of the judge
        # verdict; guard non-numeric in case a record is missing it.
        run_f1s = [float(r["f1"]) for r in judged if isinstance(r.get("f1"), (int, float))]
        if run_f1s:
            per_run_f1.append(sum(run_f1s) / len(run_f1s))
        for r in judged:
            key = (str(r.get("conversation_id", "")), r.get("qa_index"))
            q_judged.add(key)
            if r.get("is_correct_judge"):
                q_any_correct.add(key)

    pass_1 = (sum(per_run_acc) / len(per_run_acc)) if per_run_acc else None
    mean_f1 = (sum(per_run_f1) / len(per_run_f1)) if per_run_f1 else None
    n_q = len(q_judged)
    pass_k = (len(q_any_correct) / n_q) if n_q else None
    gap = (pass_k - pass_1) if (pass_k is not None and pass_1 is not None) else None
    return {
        "pass_1": pass_1,
        "pass_k": pass_k,
        "gap": gap,
        "mean_f1": mean_f1,
        "k_runs_used": runs_used,
        "k_runs_requested": len(records_paths),
        "n_questions": n_q,
        "n_questions_any_correct": len(q_any_correct),
        "per_run_accuracy": per_run_acc,
        "per_run_f1": per_run_f1,
    }


def _fmt(x: float | None) -> str:
    return f"{x:.4f}" if x is not None else "NA"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Aggregate pass@1 / pass@k / gap across k run_eval records.json files."
    )
    p.add_argument("records", nargs="+", type=Path, help="k records.json paths (one per T=1.0 run).")
    p.add_argument(
        "--exclude-categories",
        default="5",
        help="Comma-separated categories to drop (default 5 = adversarial, unscorable).",
    )
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON only.")
    args = p.parse_args(argv)

    excl = {c.strip() for c in args.exclude_categories.split(",") if c.strip()}
    res = compute(args.records, excl)

    if args.json:
        print(json.dumps(res, ensure_ascii=False))
        return 0

    print(
        f"pass@1 = {_fmt(res['pass_1'])}  (mean single-run acc over {res['k_runs_used']} runs)"
    )
    print(
        f"pass@{res['k_runs_used']} = {_fmt(res['pass_k'])}  "
        f"({res['n_questions_any_correct']}/{res['n_questions']} distinct questions correct in >=1 run)"
    )
    print(f"gap    = {_fmt(res['gap'])}  (pass@k - pass@1, exploration headroom)")
    print(f"mean_f1 = {_fmt(res['mean_f1'])}  (mean per-QA f1 over the same judged set, averaged over runs)")
    if res["k_runs_used"] < res["k_runs_requested"]:
        print(
            f"[warn] only {res['k_runs_used']}/{res['k_runs_requested']} runs had judged records",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
