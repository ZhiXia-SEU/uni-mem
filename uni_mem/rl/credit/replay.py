"""Offline advantage-replay harness — apples-to-apples credit-strategy comparison.

Comparing two credit strategies by running two full GRPO trainings confounds the
algorithm difference with rollout variance. But strategies only differ in the
post-rollout ``event_advantages``/``assign`` step; the rollout itself (and the
``CreditContext`` built from it) is strategy-agnostic. So capturing one ctx and
replaying N strategies against it offline isolates the pure algorithm difference.
This module is that harness — and the same captured buffer doubles as the carrier
for Phase D's offline (a)-(d) validation.

Design choices (locked; see docs/rl_event_credit/plan.md "正交工作项"):

* **Dump point = before ``assign(ctx)``, full ctx WITH ``A_ep``.** Captured on the
  old stack in ``credit_patch._patched_stepwise_advantage_broadcast`` (unified
  stack: ``uni_mem/trainer/credit_dump.py``, same semantic point) after
  ``_build_credit_context`` stamped each rollout's episode advantage, so A_ep-reading
  strategies (episode_broadcast / episode_redistribute) replay faithfully. (The
  earlier ``_gather_credit_inputs`` point has no A_ep yet — too early.)
* **What persists** = exactly what strategies consume: per_qa_f1/em/A,
  per_qa_evidence_chunks, per_qa_retrieved_chunks, episode_reward,
  episode_advantage, gold_*, num_chunks, event_keys, plus each group's step_rows
  (row_index / idx / event_key) + uid. ``per_qa_retrieved`` (raw mem0 dicts, large,
  no strategy reads it) is **dropped by default** — gate it on with
  ``include_retrieved=True`` to keep the buffer small.
* **Format = JSONL, one file per ``_stepwise_advantage_broadcast`` call** (= one
  update-step batch = one CreditContext), one line per SiblingGroup. Easy to append,
  stream, and selectively replay.
* **Scope** = replay only re-runs ``event_advantages``/``assign`` on the fixed
  captured ctx. It does NOT model the drop-rows compute path (a training-time
  optimization covered separately by tests/test_credit_drop.py).

``row_index`` is a ``(tag, i)`` tuple in the real seam but a bare int in synthetic
tests; JSON has no tuples, so it is tag-encoded (list ⇒ tuple on load) losslessly.

Pure Python (no rllm / torch / numpy). Locally importable and unit-testable; the
real buffer is produced on the A800 by the gated dump hook firing inside a rollout.

CLI: ``python -m uni_mem.rl.credit.replay <buffer> --strategies a,b,c``.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Any

from .base import get_credit_assigner
from .context import CreditContext, RolloutSignals, SiblingGroup, StepRow, parse_event_key
from .strategies import PerEventRetrieval

# --------------------------------------------------------------------------- #
# row_index tuple <-> JSON: the seam uses (tag, i) tuples, tests use bare ints.
# JSON has no tuple, so tag-encode and restore losslessly.
# --------------------------------------------------------------------------- #
def _encode_row_index(ri: Any) -> Any:
    """(tag, i) tuple -> {"__t__": [tag, i]}; leave ints/strs as-is."""
    if isinstance(ri, tuple):
        return {"__t__": list(ri)}
    return ri


def _decode_row_index(ri: Any) -> Any:
    """Inverse of :func:`_encode_row_index`."""
    if isinstance(ri, dict) and "__t__" in ri:
        return tuple(ri["__t__"])
    return ri


# --------------------------------------------------------------------------- #
# SiblingGroup <-> plain dict
# --------------------------------------------------------------------------- #
# Fields of RolloutSignals to persist. per_qa_retrieved is deliberately omitted
# from the default set (large raw mem0 dicts, no strategy reads it) — see
# _signals_to_dict's include_retrieved gate.
_SIGNAL_FIELDS = (
    "idx",
    "prompt_uid",
    "event_keys",
    "per_qa_f1",
    "per_qa_em",
    "per_qa_evidence_chunks",
    "per_qa_retrieved_chunks",
    "per_qa_A",
    "per_qa_W",
    "per_qa_category",
    "gold_answers",
    "gold_evidence",
    "episode_reward",
    "episode_advantage",
    "num_chunks",
)


def _signals_to_dict(sig: RolloutSignals, *, include_retrieved: bool = False) -> dict:
    out = {f: getattr(sig, f) for f in _SIGNAL_FIELDS}
    if include_retrieved:
        out["per_qa_retrieved"] = sig.per_qa_retrieved
    return out


def _signals_from_dict(d: dict) -> RolloutSignals:
    kwargs = {f: d[f] for f in _SIGNAL_FIELDS if f in d}
    if "per_qa_retrieved" in d:
        kwargs["per_qa_retrieved"] = d["per_qa_retrieved"]
    return RolloutSignals(**kwargs)


def group_to_dict(group: SiblingGroup, *, include_retrieved: bool = False) -> dict:
    """One SiblingGroup -> a JSON-safe dict (one buffer line)."""
    return {
        "prompt_uid": group.prompt_uid,
        "rollouts": {
            str(idx): _signals_to_dict(sig, include_retrieved=include_retrieved)
            for idx, sig in group.rollouts.items()
        },
        "step_rows": [
            {
                "row_index": _encode_row_index(sr.row_index),
                "idx": sr.idx,
                "event_key": sr.event_key,
                "step_format": int(getattr(sr, "step_format", 0) or 0),
            }
            for sr in group.step_rows
        ],
    }


def group_from_dict(d: dict) -> SiblingGroup:
    """Inverse of :func:`group_to_dict`."""
    rollouts = {int(k): _signals_from_dict(v) for k, v in d["rollouts"].items()}
    step_rows = [
        StepRow(
            row_index=_decode_row_index(r["row_index"]),
            idx=int(r["idx"]),
            event_key=str(r["event_key"]),
            step_format=int(r.get("step_format", 0) or 0),
        )
        for r in d["step_rows"]
    ]
    return SiblingGroup(prompt_uid=str(d["prompt_uid"]), rollouts=rollouts, step_rows=step_rows)


# --------------------------------------------------------------------------- #
# Buffer file I/O — one JSONL file per CreditContext (update-step batch)
# --------------------------------------------------------------------------- #
def dump_context(
    ctx: CreditContext,
    path: str,
    *,
    include_retrieved: bool = False,
) -> str:
    """Write one CreditContext to ``path`` as JSONL (one SiblingGroup per line).

    Returns ``path``. Atomic-ish: writes to ``path + ".tmp"`` then renames, so a
    half-written file from a crashed rollout never looks like a complete buffer.
    """
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for group in ctx.groups:
            fh.write(json.dumps(group_to_dict(group, include_retrieved=include_retrieved)) + "\n")
    os.replace(tmp, path)
    return path


def load_context(path: str) -> CreditContext:
    """Read one JSONL buffer file back into a CreditContext."""
    groups: list[SiblingGroup] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            groups.append(group_from_dict(json.loads(line)))
    return CreditContext(groups=groups)


def load_buffer(paths: list[str]) -> list[SiblingGroup]:
    """Flatten one or more buffer files into a single list of SiblingGroups.

    Each file is one update-step batch; replay treats every group as an
    independent comparison unit, so flattening across files (and steps) is the
    natural aggregation for distribution/correlation metrics.
    """
    groups: list[SiblingGroup] = []
    for p in paths:
        groups.extend(load_context(p).groups)
    return groups


def resolve_buffer_paths(spec: str) -> list[str]:
    """Resolve a buffer arg (a file, a directory of ``*.jsonl``, or a glob) to files."""
    if os.path.isdir(spec):
        return sorted(glob.glob(os.path.join(spec, "*.jsonl")))
    matches = sorted(glob.glob(spec))
    if matches:
        return matches
    if os.path.isfile(spec):
        return [spec]
    raise FileNotFoundError(f"no buffer files found for {spec!r}")


# --------------------------------------------------------------------------- #
# Small stats primitives (pure Python — no numpy)
# --------------------------------------------------------------------------- #
def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: list[float]) -> float:
    """Sample std (ddof=1), matching grpo_normalize's std. 0.0 for n<2."""
    n = len(xs)
    if n < 2:
        return 0.0
    m = _mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5


def _quantile(xs: list[float], q: float) -> float:
    """Linear-interpolation quantile (q in [0,1]). 0.0 on empty."""
    if not xs:
        return 0.0
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson correlation; None when undefined (n<2 or a constant series)."""
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    mx, my = _mean(xs), _mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


def _distribution(xs: list[float]) -> dict:
    """Summary stats of an advantage sample."""
    return {
        "n": len(xs),
        "mean": _mean(xs),
        "std": _std(xs),
        "min": min(xs) if xs else 0.0,
        "max": max(xs) if xs else 0.0,
        "p10": _quantile(xs, 0.10),
        "p50": _quantile(xs, 0.50),
        "p90": _quantile(xs, 0.90),
    }


# --------------------------------------------------------------------------- #
# Per-event signal lookups shared by the metrics (reuse the strategy's recall so
# the correlation's R matches exactly what per_event_retrieval scores on).
# --------------------------------------------------------------------------- #
_RECALL = PerEventRetrieval._qa_recall  # canonical R recall, staticmethod


def _query_signal(sig: RolloutSignals, index: int, which: str):
    """One per-QA signal for query event q{index}: 'R' / 'A' / 'F1'. None if N/A."""
    if which == "R":
        return _RECALL(sig, index)
    if which == "A":
        a = sig.per_qa_A
        return float(a[index]) if 0 <= index < len(a) and a[index] is not None else None
    if which == "F1":
        f = sig.per_qa_f1
        return float(f[index]) if 0 <= index < len(f) else None
    raise ValueError(f"unknown query signal {which!r}")


# --------------------------------------------------------------------------- #
# Replay: run one strategy over a buffer, collect advantages tagged by event kind
# --------------------------------------------------------------------------- #
def replay_strategy(groups: list[SiblingGroup], strategy: str, **kwargs) -> dict:
    """Replay one strategy over every group; return advantages + per-row tags.

    Returns ``{"rows": [...], "by_group": {...}}`` where each row is
    ``{group, idx, event_key, kind, index, advantage, R, A, F1}`` — ``R/A/F1`` are
    the per-QA signals for query rows (None for ingest), captured here so the
    correlation pass needs no second strategy call. ``by_group[i]`` is the raw
    ``assign`` output ``{row_index: advantage}`` for replay-consistency checks.
    """
    rows: list[dict] = []
    by_group: dict[int, dict] = {}
    for gi, group in enumerate(groups):
        assigner = get_credit_assigner(strategy, **kwargs)
        out = assigner.assign(CreditContext(groups=[group]))
        by_group[gi] = out
        for sr in group.step_rows:
            kind, index = parse_event_key(sr.event_key)
            sig = group.rollouts.get(sr.idx)
            row = {
                "group": gi,
                "idx": sr.idx,
                "event_key": sr.event_key,
                "kind": kind,
                "index": index,
                "advantage": float(out.get(sr.row_index, 0.0)),
                "R": None,
                "A": None,
                "F1": None,
            }
            if kind == "query" and sig is not None:
                row["R"] = _query_signal(sig, index, "R")
                row["A"] = _query_signal(sig, index, "A")
                row["F1"] = _query_signal(sig, index, "F1")
            rows.append(row)
    return {"rows": rows, "by_group": by_group}


def _zero_variance_event_ratio(groups: list[SiblingGroup], by_group: dict[int, dict]) -> dict:
    """Fraction of (group, event_key) units whose every row got advantage 0.0.

    A zero-variance event carries no gradient (GRPO of a constant/singleton group),
    so this is the share of events a per-event strategy effectively ignores — and
    the upper bound on what drop_zero_advantage_events could prune. Split ingest vs
    query because they behave very differently (ingest is broadcast in B2).
    """
    counts = {"ingest": [0, 0], "query": [0, 0]}  # kind -> [zero_units, total_units]
    for gi, group in enumerate(groups):
        out = by_group[gi]
        # group rows by (idx-agnostic) event_key, collecting every row's advantage
        per_event: dict[str, list[float]] = {}
        for sr in group.step_rows:
            per_event.setdefault(sr.event_key, []).append(float(out.get(sr.row_index, 0.0)))
        for ek, advs in per_event.items():
            kind, _ = parse_event_key(ek)
            counts[kind][1] += 1
            if all(a == 0.0 for a in advs):
                counts[kind][0] += 1
    out = {}
    for kind, (z, t) in counts.items():
        out[kind] = {"zero": z, "total": t, "ratio": (z / t if t else 0.0)}
    total_z = sum(c[0] for c in counts.values())
    total_t = sum(c[1] for c in counts.values())
    out["overall"] = {"zero": total_z, "total": total_t, "ratio": (total_z / total_t if total_t else 0.0)}
    return out


def _query_correlations(rows: list[dict]) -> dict:
    """Pearson(query advantage, signal) for signal in {R, A, F1}.

    The Phase-C acceptance check ("query advantage strongly correlates with R") in
    its offline form. Only query rows with a defined signal enter each correlation.
    """
    out = {}
    for which in ("R", "A", "F1"):
        adv, sig = [], []
        for r in rows:
            if r["kind"] != "query" or r[which] is None:
                continue
            adv.append(r["advantage"])
            sig.append(float(r[which]))
        out[which] = {"n": len(adv), "pearson": _pearson(adv, sig)}
    return out


def analyze_strategy(groups: list[SiblingGroup], strategy: str, **kwargs) -> dict:
    """Full per-strategy report: advantage distributions, zero-variance, correlations."""
    rep = replay_strategy(groups, strategy, **kwargs)
    rows = rep["rows"]
    ingest_adv = [r["advantage"] for r in rows if r["kind"] == "ingest"]
    query_adv = [r["advantage"] for r in rows if r["kind"] == "query"]
    return {
        "strategy": strategy,
        "n_rows": len(rows),
        "advantage": {
            "all": _distribution([r["advantage"] for r in rows]),
            "ingest": _distribution(ingest_adv),
            "query": _distribution(query_adv),
        },
        "zero_variance_events": _zero_variance_event_ratio(groups, rep["by_group"]),
        "query_correlations": _query_correlations(rows),
        "_by_group": rep["by_group"],  # kept for divergence; stripped before JSON print
    }


def cross_strategy_divergence(reports: dict[str, dict], groups: list[SiblingGroup]) -> dict:
    """How much strategies disagree, row by row, over the same fixed ctx.

    For each pair, mean absolute advantage difference across all rows + Pearson of
    the two advantage vectors. Aligns rows by (group, row_index) so identical
    strategies score 0 divergence / corr 1 — the apples-to-apples payoff.
    """
    names = sorted(reports)
    # canonical row order: (group, row_index) over all groups
    keys: list[tuple] = []
    for gi, group in enumerate(groups):
        for sr in group.step_rows:
            keys.append((gi, sr.row_index))
    vectors = {
        name: [reports[name]["_by_group"][gi].get(ri, 0.0) for (gi, ri) in keys]
        for name in names
    }
    pairs = {}
    for a_i in range(len(names)):
        for b_i in range(a_i + 1, len(names)):
            a, b = names[a_i], names[b_i]
            va, vb = vectors[a], vectors[b]
            mad = _mean([abs(x - y) for x, y in zip(va, vb)]) if va else 0.0
            pairs[f"{a}__vs__{b}"] = {"mean_abs_diff": mad, "pearson": _pearson(va, vb)}
    return pairs


# --------------------------------------------------------------------------- #
# Top-level report + CLI
# --------------------------------------------------------------------------- #
def build_report(groups: list[SiblingGroup], strategies: list[str]) -> dict:
    """Replay every strategy over the buffer and assemble the comparison report.

    The per-strategy ``_by_group`` maps are used for cross-strategy divergence,
    then stripped so the returned dict is JSON-serializable and compact.
    """
    reports = {name: analyze_strategy(groups, name) for name in strategies}
    divergence = cross_strategy_divergence(reports, groups)
    n_query_events = sum(
        1 for g in groups for ek in g.event_keys() if parse_event_key(ek)[0] == "query"
    )
    n_ingest_events = sum(
        1 for g in groups for ek in g.event_keys() if parse_event_key(ek)[0] == "ingest"
    )
    for rep in reports.values():
        rep.pop("_by_group", None)
    return {
        "buffer": {
            "n_groups": len(groups),
            "n_rollouts": sum(len(g.rollouts) for g in groups),
            "n_step_rows": sum(len(g.step_rows) for g in groups),
            "n_query_events": n_query_events,
            "n_ingest_events": n_ingest_events,
        },
        "strategies": reports,
        "cross_strategy_divergence": divergence,
    }


def _fmt_corr(c) -> str:
    return "n/a" if c is None else f"{c:+.3f}"


def render_report(report: dict) -> str:
    """Human-readable text rendering of :func:`build_report` (for the CLI)."""
    b = report["buffer"]
    lines = [
        "=" * 72,
        "advantage-replay report",
        "=" * 72,
        f"buffer: {b['n_groups']} groups, {b['n_rollouts']} rollouts, "
        f"{b['n_step_rows']} step rows "
        f"({b['n_ingest_events']} ingest + {b['n_query_events']} query events)",
        "",
    ]
    for name, rep in report["strategies"].items():
        adv = rep["advantage"]
        zv = rep["zero_variance_events"]
        corr = rep["query_correlations"]
        lines.append(f"── strategy: {name}")
        for kind in ("all", "ingest", "query"):
            d = adv[kind]
            lines.append(
                f"   adv[{kind:6}] n={d['n']:4d} mean={d['mean']:+.4f} std={d['std']:.4f} "
                f"p10={d['p10']:+.3f} p50={d['p50']:+.3f} p90={d['p90']:+.3f}"
            )
        lines.append(
            f"   zero-variance events: overall {zv['overall']['ratio']:.1%} "
            f"(ingest {zv['ingest']['ratio']:.1%}, query {zv['query']['ratio']:.1%})"
        )
        lines.append(
            f"   query-adv corr: R={_fmt_corr(corr['R']['pearson'])} (n={corr['R']['n']})  "
            f"A={_fmt_corr(corr['A']['pearson'])} (n={corr['A']['n']})  "
            f"F1={_fmt_corr(corr['F1']['pearson'])} (n={corr['F1']['n']})"
        )
        lines.append("")
    if report["cross_strategy_divergence"]:
        lines.append("── cross-strategy divergence (over the same fixed ctx)")
        for pair, m in report["cross_strategy_divergence"].items():
            lines.append(
                f"   {pair}: mean|Δadv|={m['mean_abs_diff']:.4f} corr={_fmt_corr(m['pearson'])}"
            )
        lines.append("")
    return "\n".join(lines)


def _default_strategies() -> list[str]:
    """The four shipped strategies, in a stable comparison order."""
    return ["episode_broadcast", "per_event_grpo", "per_event_retrieval", "episode_redistribute"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m uni_mem.rl.credit.replay",
        description="Offline advantage-replay: compare credit strategies over a captured buffer.",
    )
    parser.add_argument(
        "buffer",
        help="buffer file, a directory of *.jsonl, or a glob (e.g. dump_dir/*.jsonl)",
    )
    parser.add_argument(
        "--strategies",
        default=",".join(_default_strategies()),
        help="comma-separated strategy names (default: the four shipped strategies)",
    )
    parser.add_argument("--json", action="store_true", help="emit the raw report as JSON")
    parser.add_argument("--out", default=None, help="write the JSON report to this path")
    args = parser.parse_args(argv)

    paths = resolve_buffer_paths(args.buffer)
    groups = load_buffer(paths)
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    report = build_report(groups, strategies)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"wrote {args.out}")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
