"""LLM-judge success rate over a generated SFT run, per trajectory.

Input is the ``<parquet_stem>.qa_records.json`` sidecar that generate_sft_data
writes next to the parquet (the windowed training parquet itself has no predicted
answers or ids, so it cannot be judged directly — the sidecar preserves exactly
what the eval judge needs: question / gold / pred / evidence / category, grouped
per trajectory). Judging is done with the SAME LLM-judge run_eval uses (default
``with_evidence`` mode, cat=5 excluded), so the J-score here is comparable to the
eval J-score — just measured on the train-split teacher data.

    python -m uni_mem.sft.judge_sft_records \
        --records outputs/sft/sft_v2_2.qa_records.json \
        --judge-model gpt-4o-2024-11-20 --judge-mode with_evidence \
        --judge-base-url $OPENAI_BASE_URL --judge-api-key $OPENAI_API_KEY

The gold answers + evidence already live in the sidecar (build_eval_records
resolved them from LoCoMo at generation time), so LoCoMo is not needed again here;
pass --locomo only to RE-resolve evidence for records that were saved without it.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any


def _load_entries(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit(f"[judge] {path} is not a list of trajectory entries")
    return data


def _records_from_entry(entry: dict) -> list[Any]:
    from ..eval.report import EvalRecord

    out = []
    for d in entry.get("records", []):
        # asdict() dumped every field, so EvalRecord(**d) reconstructs exactly;
        # tolerate forward/backward field drift by dropping unknown keys.
        allowed = EvalRecord.__dataclass_fields__.keys()  # type: ignore[attr-defined]
        out.append(EvalRecord(**{k: v for k, v in d.items() if k in allowed}))
    return out


def _traj_jscore(records: list[Any]) -> tuple[int, int]:
    """(correct, judged) over this trajectory's records with a judge verdict."""
    judged = [r for r in records if r.is_correct_judge is not None]
    correct = sum(1 for r in judged if r.is_correct_judge)
    return correct, len(judged)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Per-trajectory LLM-judge success over SFT records.")
    p.add_argument("--records", type=Path, required=True,
                   help="qa_records.json sidecar written by generate_sft_data.")
    p.add_argument("--judge-model", default="gpt-4o-2024-11-20")
    p.add_argument("--judge-mode", choices=["with_evidence", "base", "mem0_base"], default="with_evidence",
                   help="with_evidence (default) injects the LoCoMo evidence transcript; "
                        "base uses the existing prompt without evidence; mem0_base uses "
                        "the standalone Mem0 template without evidence.")
    p.add_argument("--judge-concurrency", type=int, default=4)
    p.add_argument("--judge-base-url", default=None, help="Defaults to $OPENAI_BASE_URL.")
    p.add_argument("--judge-api-key", default=None, help="Defaults to $OPENAI_API_KEY.")
    p.add_argument("--judge-skip-em-one", action="store_true",
                   help="Treat EM=1.0 records as correct without a judge call (saves budget).")
    p.add_argument("--exclude-categories", default="5",
                   help="Comma-separated categories to skip (default 5 = adversarial, no gold).")
    p.add_argument("--limit", type=int, default=-1, help="Judge only the first N trajectories.")
    p.add_argument("--output", type=Path, default=None,
                   help="Optional JSON to write the judged per-trajectory + overall results.")
    p.add_argument("--dry-run", action="store_true",
                   help="Parse + partition only; make NO judge API calls (offline check).")
    args = p.parse_args(argv)

    from ..eval.legacy_runner import _parse_exclude_categories, _partition_records_for_judge

    entries = _load_entries(args.records)
    if args.limit > 0:
        entries = entries[: args.limit]
    exclude = _parse_exclude_categories(args.exclude_categories)

    # Reconstruct records, split scorable vs excluded; excluded stay is_correct_judge=None.
    per_traj: list[dict] = []
    to_judge_all: list[Any] = []
    for e in entries:
        recs = _records_from_entry(e)
        to_judge, skipped = _partition_records_for_judge(recs, exclude)
        for r in skipped:
            r.is_correct_judge = None
            r.judge_text = "skipped: excluded category"
        to_judge_all.extend(to_judge)
        per_traj.append({"uid": e.get("uid"), "conversation_id": e.get("conversation_id"),
                         "reward": e.get("reward"), "records": recs, "n_to_judge": len(to_judge)})

    n_traj = len(per_traj)
    n_qa = sum(len(t["records"]) for t in per_traj)
    print(f"[judge] {n_traj} trajectories | {n_qa} QA records | "
          f"{len(to_judge_all)} scorable (excluded cats={sorted(exclude)})")

    if args.dry_run:
        print("[judge] --dry-run: no judge calls made.")
        return 0

    if to_judge_all:
        from ..eval.llm_judge import JudgeClient, run_judge

        judge = JudgeClient(
            model=args.judge_model,
            concurrency=args.judge_concurrency,
            base_url=args.judge_base_url,
            api_key=args.judge_api_key,
            mode=args.judge_mode,
        )
        asyncio.run(run_judge(to_judge_all, judge, skip_em_one=args.judge_skip_em_one))

    # ---- aggregate per trajectory + overall
    total_correct = total_judged = 0
    print("[judge] per-trajectory J-score:")
    results = []
    for t in per_traj:
        correct, judged = _traj_jscore(t["records"])
        total_correct += correct
        total_judged += judged
        j = (correct / judged) if judged else float("nan")
        print(f"  - conv={t['conversation_id']} uid={t['uid']} reward={float(t['reward']):.3f} "
              f"J={j:.3f} ({correct}/{judged} judged)")
        results.append({
            "uid": t["uid"], "conversation_id": t["conversation_id"], "reward": t["reward"],
            "judge_correct": correct, "judge_total": judged,
            "jscore": (j if judged else None),
        })

    overall = (total_correct / total_judged) if total_judged else float("nan")
    print(f"[judge] OVERALL J-score: {overall:.4f} ({total_correct}/{total_judged} judged)  "
          f"mode={args.judge_mode} model={args.judge_model}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "overall_jscore": (overall if total_judged else None),
            "judge_correct": total_correct, "judge_total": total_judged,
            "judge_model": args.judge_model, "judge_mode": args.judge_mode,
            "per_trajectory": results,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[judge] wrote results → {args.output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
