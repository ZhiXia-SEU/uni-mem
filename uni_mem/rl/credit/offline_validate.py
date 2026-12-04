"""Offline diagnostic validation for the event-credit privileged labels (Phase D).

Before B3 event-level credit can be trusted, the attribution *heuristic itself*
must be validated offline (design "§落地前必做的一步" + the G1-G6 gate table). This
module runs that check over a captured replay buffer (the same JSONL the
advantage-replay harness consumes — ``uni_mem.rl.credit.replay``), producing the
(a)-(d) reports:

* **(a) A separability** — does the graded judge ``A(q)`` actually separate
  CORRECT from WRONG? Reported as mean F1/EM conditioned on A=1 vs A=0 (+ a
  point-biserial-style Pearson of A vs F1). If A doesn't track F1 at all, the
  signal-source swap (F1 → judge) bought nothing.
* **(b) W/R vs human spot-check** — sample QAs for manual review. We can't
  adjudicate fidelity in code, so this emits a stratified sample of per-QA records
  (with whatever the buffer carries: W/R/A/F1/category/gold) plus a hook
  (``score_human_agreement``) to fold in human labels once collected.
* **(c) stage-outcome predicts A** — does ``W∧R`` predict ``A``? A 2x2 confusion of
  predicted-correct (W-hit ∧ R-hit) vs actual A, with precision/recall/accuracy.
* **(d) W∧R∧¬A ratio, BY CATEGORY** — the noise-floor residual. strict-W should
  make this small for single-hop; multi-hop (cat 2/3/4) is expected highest and is
  the bucket Phase E must NOT exempt. Split by category per the design (G3).

``R`` here reuses ``PerEventRetrieval._qa_recall`` verbatim so the offline R
matches exactly what the shipped retrieval strategy scores on; ``R-hit`` =
``recall > 0`` (set-membership, the design's W∧R sense). ``W``/``A`` are read from
the per-QA signals captured in the buffer.

Pure Python (no rllm / torch / numpy). Locally importable + unit-testable on
synthetic groups; the real buffer is produced on the A800 by the gated dump hook.

CLI: ``python -m uni_mem.rl.credit.offline_validate <buffer> [--sample N] [--json]``.
"""
from __future__ import annotations

import argparse
import json
from typing import Any

from .context import SiblingGroup, parse_event_key
from .replay import _mean, _pearson, load_buffer, resolve_buffer_paths
from .strategies import PerEventRetrieval

_RECALL = PerEventRetrieval._qa_recall  # canonical R recall, staticmethod


# --------------------------------------------------------------------------- #
# Flatten a buffer into per-QA records (one per (group, rollout, query event))
# --------------------------------------------------------------------------- #
def _qa_signal(seq, index: int):
    """Element ``index`` of a per-QA list, or None if out of range / None entry."""
    if 0 <= index < len(seq):
        v = seq[index]
        return v
    return None


def per_qa_records(groups: list[SiblingGroup]) -> list[dict]:
    """Flatten every query event in every rollout into a per-QA diagnostic record.

    One record per (group, rollout idx, query-event index), carrying the signals
    the (a)-(d) reports need: W / R recall / R-hit / A / F1 / EM / category / gold.
    Ingest events are skipped (no per-QA outcome). None-valued signals are kept as
    None so each report can decide whether to drop or count them.
    """
    out: list[dict] = []
    for gi, group in enumerate(groups):
        # The query-event indices present in this group (data-derived → identical
        # across siblings, but read per-rollout to be safe).
        for idx, sig in group.rollouts.items():
            q_indices = sorted(
                {
                    parse_event_key(ek)[1]
                    for ek in group.events_of_rollout(idx)
                    if parse_event_key(ek)[0] == "query"
                }
            )
            for qi in q_indices:
                recall = _RECALL(sig, qi)  # None when evidence undefined
                w = _qa_signal(sig.per_qa_W, qi)
                a = _qa_signal(sig.per_qa_A, qi)
                f1 = _qa_signal(sig.per_qa_f1, qi)
                em = _qa_signal(sig.per_qa_em, qi)
                cat = _qa_signal(sig.per_qa_category, qi)
                out.append(
                    {
                        "group": gi,
                        "idx": idx,
                        "qa_index": qi,
                        "W": None if w is None else float(w),
                        "recall": None if recall is None else float(recall),
                        "R_hit": None if recall is None else (recall > 0.0),
                        "A": None if a is None else float(a),
                        "F1": None if f1 is None else float(f1),
                        "EM": None if em is None else float(em),
                        "category": None if cat is None else int(cat),
                        "gold": _qa_signal(sig.gold_answers, qi),
                    }
                )
    return out


# --------------------------------------------------------------------------- #
# (a) A(q) separability — does the judge track correctness?
# --------------------------------------------------------------------------- #
def report_a_separability(records: list[dict]) -> dict:
    """Mean F1/EM conditioned on A=1 vs A=0, + Pearson(A, F1).

    If A is a good outcome signal, F1|A=1 ≫ F1|A=0 and the correlation is strongly
    positive. Only records with BOTH a non-None A and F1 enter the comparison.
    """
    paired = [r for r in records if r["A"] is not None and r["F1"] is not None]
    a1 = [r for r in paired if r["A"] >= 0.5]
    a0 = [r for r in paired if r["A"] < 0.5]
    a_vec = [r["A"] for r in paired]
    f1_vec = [r["F1"] for r in paired]
    em_vec = [r["EM"] for r in paired if r["EM"] is not None]
    return {
        "n_paired": len(paired),
        "n_A1": len(a1),
        "n_A0": len(a0),
        "f1_given_A1": _mean([r["F1"] for r in a1]),
        "f1_given_A0": _mean([r["F1"] for r in a0]),
        "f1_gap": _mean([r["F1"] for r in a1]) - _mean([r["F1"] for r in a0]),
        "em_given_A1": _mean([r["EM"] for r in a1 if r["EM"] is not None]),
        "em_given_A0": _mean([r["EM"] for r in a0 if r["EM"] is not None]),
        "pearson_A_F1": _pearson(a_vec, f1_vec),
        "mean_A": _mean(a_vec),
        "mean_F1": _mean(f1_vec),
        "mean_EM": _mean(em_vec),
    }


# --------------------------------------------------------------------------- #
# (b) W/R vs human spot-check — emit a sample + an agreement scorer hook
# --------------------------------------------------------------------------- #
def spot_check_sample(records: list[dict], n: int = 50, seed: int = 0) -> list[dict]:
    """A deterministic, stratified-by-category sample of per-QA records for human
    review of the W/R verdicts. Deterministic (sorted + strided) so a rerun emits
    the same sample — reviewers can resume. Records keep W/R/A/F1/category/gold so
    a human can adjudicate fidelity (W) and retrieval (R) by eye.
    """
    if n <= 0 or not records:
        return []
    # Stratify by category: round-robin across category buckets so the sample
    # isn't dominated by the most common category. Within a bucket, stride evenly.
    buckets: dict[Any, list[dict]] = {}
    for r in sorted(records, key=lambda r: (r["group"], r["idx"], r["qa_index"])):
        buckets.setdefault(r["category"], []).append(r)
    ordered_cats = sorted(buckets, key=lambda c: (c is None, c))
    sample: list[dict] = []
    bucket_iters = {c: iter(buckets[c]) for c in ordered_cats}
    while len(sample) < n and bucket_iters:
        for c in list(ordered_cats):
            if c not in bucket_iters:
                continue
            try:
                sample.append(next(bucket_iters[c]))
            except StopIteration:
                del bucket_iters[c]
            if len(sample) >= n:
                break
    return sample


def score_human_agreement(
    sample: list[dict], human_labels: dict[tuple, dict]
) -> dict:
    """Compare machine W/R against human labels (Phase D (b), once labels exist).

    ``human_labels`` maps ``(group, idx, qa_index)`` → ``{"W": 0/1, "R": 0/1}``
    (omit a key to skip that signal for that record). Returns per-signal agreement
    rate over the records that have a human label. This is the hook the design
    leaves for "W/R 判定 vs 人工抽检" — empty until a reviewer fills it in.
    """
    agree = {"W": [0, 0], "R": [0, 0]}  # signal -> [agreements, comparable]
    for r in sample:
        key = (r["group"], r["idx"], r["qa_index"])
        hl = human_labels.get(key)
        if not hl:
            continue
        if "W" in hl and r["W"] is not None:
            agree["W"][1] += 1
            agree["W"][0] += int((r["W"] >= 0.5) == bool(hl["W"]))
        if "R" in hl and r["R_hit"] is not None:
            agree["R"][1] += 1
            agree["R"][0] += int(bool(r["R_hit"]) == bool(hl["R"]))
    return {
        sig: {"agree": a, "n": t, "rate": (a / t if t else None)}
        for sig, (a, t) in agree.items()
    }


# --------------------------------------------------------------------------- #
# (c) stage-outcome predicts A — does W∧R predict the answer being correct?
# --------------------------------------------------------------------------- #
def report_c_stage_predicts_a(records: list[dict]) -> dict:
    """2x2 confusion of predicted-correct (W-hit ∧ R-hit) vs actual A.

    Only records with non-None W, R-hit, AND A enter the confusion. Reports
    precision/recall/accuracy of "W∧R" as a predictor of A=1.
    """
    usable = [
        r for r in records
        if r["W"] is not None and r["R_hit"] is not None and r["A"] is not None
    ]
    tp = fp = fn = tn = 0
    for r in usable:
        pred = (r["W"] >= 0.5) and bool(r["R_hit"])
        actual = r["A"] >= 0.5
        if pred and actual:
            tp += 1
        elif pred and not actual:
            fp += 1
        elif not pred and actual:
            fn += 1
        else:
            tn += 1
    n = len(usable)
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    accuracy = (tp + tn) / n if n else None
    return {
        "n": n,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision_WR_for_A": precision,
        "recall_WR_for_A": recall,
        "accuracy": accuracy,
    }


# --------------------------------------------------------------------------- #
# (d) W∧R∧¬A ratio, BY CATEGORY — the noise-floor residual (G3)
# --------------------------------------------------------------------------- #
def report_d_noise_floor_by_category(records: list[dict]) -> dict:
    """Fraction of W∧R QAs that were nonetheless answered WRONG (¬A), per category.

    strict-W should keep this SMALL for single-hop; multi-hop (cat 2/3/4) is
    expected highest and must NOT be exempted in Phase E. Denominator = QAs where
    W∧R held (the bucket the noise-floor exemption would apply to); numerator =
    those with A=0. Records missing W / R-hit / A are excluded.
    """
    usable = [
        r for r in records
        if r["W"] is not None and r["R_hit"] is not None and r["A"] is not None
    ]
    by_cat: dict[Any, list[int]] = {}  # category -> [WR_and_notA, WR_total]
    overall = [0, 0]
    for r in usable:
        if not ((r["W"] >= 0.5) and bool(r["R_hit"])):
            continue  # not in the W∧R bucket
        cat = r["category"]
        bucket = by_cat.setdefault(cat, [0, 0])
        bucket[1] += 1
        overall[1] += 1
        if r["A"] < 0.5:  # answered wrong despite W∧R
            bucket[0] += 1
            overall[0] += 1
    out = {
        str(cat): {"wr_not_a": z, "wr_total": t, "ratio": (z / t if t else None)}
        for cat, (z, t) in sorted(by_cat.items(), key=lambda kv: (kv[0] is None, kv[0]))
    }
    out["overall"] = {
        "wr_not_a": overall[0],
        "wr_total": overall[1],
        "ratio": (overall[0] / overall[1] if overall[1] else None),
    }
    return out


# --------------------------------------------------------------------------- #
# Coverage diagnostics (how much of the buffer is even measurable)
# --------------------------------------------------------------------------- #
def report_coverage(records: list[dict]) -> dict:
    """How many per-QA records carry each signal (None = unmeasured)."""
    n = len(records)
    def _cov(key):
        c = sum(1 for r in records if r[key] is not None)
        return {"n": c, "frac": (c / n if n else 0.0)}
    return {
        "n_qa_records": n,
        "W": _cov("W"),
        "recall": _cov("recall"),
        "A": _cov("A"),
        "F1": _cov("F1"),
        "category": _cov("category"),
    }


def build_validation_report(groups: list[SiblingGroup], *, sample_n: int = 50) -> dict:
    """Assemble the full (a)-(d) offline-validation report over a buffer."""
    records = per_qa_records(groups)
    return {
        "buffer": {
            "n_groups": len(groups),
            "n_rollouts": sum(len(g.rollouts) for g in groups),
            "n_qa_records": len(records),
        },
        "coverage": report_coverage(records),
        "a_separability": report_a_separability(records),
        "c_stage_predicts_a": report_c_stage_predicts_a(records),
        "d_noise_floor_by_category": report_d_noise_floor_by_category(records),
        "b_spot_check_sample": spot_check_sample(records, n=sample_n),
    }


# --------------------------------------------------------------------------- #
# Render + CLI
# --------------------------------------------------------------------------- #
def _fmt(v, pct: bool = False) -> str:
    if v is None:
        return "n/a"
    return f"{v:.1%}" if pct else f"{v:+.3f}"


def render_validation_report(report: dict) -> str:
    b = report["buffer"]
    cov = report["coverage"]
    a = report["a_separability"]
    c = report["c_stage_predicts_a"]
    d = report["d_noise_floor_by_category"]
    lines = [
        "=" * 72,
        "offline credit-label validation (Phase D (a)-(d))",
        "=" * 72,
        f"buffer: {b['n_groups']} groups, {b['n_rollouts']} rollouts, "
        f"{b['n_qa_records']} per-QA records",
        f"coverage: W={_fmt(cov['W']['frac'], pct=True)} A={_fmt(cov['A']['frac'], pct=True)} "
        f"recall={_fmt(cov['recall']['frac'], pct=True)} F1={_fmt(cov['F1']['frac'], pct=True)} "
        f"category={_fmt(cov['category']['frac'], pct=True)}",
        "",
        "-- (a) A(q) separability",
        f"   F1|A=1={_fmt(a['f1_given_A1'])}  F1|A=0={_fmt(a['f1_given_A0'])}  "
        f"gap={_fmt(a['f1_gap'])}  pearson(A,F1)={_fmt(a['pearson_A_F1'])}  "
        f"(n_paired={a['n_paired']}, A1={a['n_A1']}/A0={a['n_A0']})",
        "",
        "-- (c) W&R predicts A",
        f"   precision={_fmt(c['precision_WR_for_A'])} recall={_fmt(c['recall_WR_for_A'])} "
        f"accuracy={_fmt(c['accuracy'])}  (tp={c['tp']} fp={c['fp']} fn={c['fn']} tn={c['tn']}, n={c['n']})",
        "",
        "-- (d) W&R&!A ratio by category (strict-W -> small for single-hop; cat 2/3/4 not exempt)",
    ]
    for cat, m in d.items():
        if cat == "overall":
            continue
        lines.append(
            f"   cat {cat}: {_fmt(m['ratio'], pct=True)}  ({m['wr_not_a']}/{m['wr_total']})"
        )
    ov = d["overall"]
    lines.append(f"   overall: {_fmt(ov['ratio'], pct=True)}  ({ov['wr_not_a']}/{ov['wr_total']})")
    lines.append("")
    lines.append(
        f"-- (b) spot-check sample: {len(report['b_spot_check_sample'])} records emitted "
        "for human W/R review (--json to dump; feed back via score_human_agreement)"
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m uni_mem.rl.credit.offline_validate",
        description="Offline (a)-(d) validation of the event-credit privileged labels.",
    )
    parser.add_argument(
        "buffer", help="buffer file, a directory of *.jsonl, or a glob (dump_dir/*.jsonl)"
    )
    parser.add_argument("--sample", type=int, default=50, help="spot-check sample size (b)")
    parser.add_argument("--json", action="store_true", help="emit the raw report as JSON")
    parser.add_argument("--out", default=None, help="write the JSON report to this path")
    args = parser.parse_args(argv)

    paths = resolve_buffer_paths(args.buffer)
    groups = load_buffer(paths)
    report = build_validation_report(groups, sample_n=args.sample)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"wrote {args.out}")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_validation_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

