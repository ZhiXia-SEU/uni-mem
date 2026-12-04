"""Filter an SFT parquet by reward (and optionally row size), post-hoc.

Recommended flow: generate with ``--reward-threshold 0.0`` (keep every window),
inspect the per-trajectory reward printout + visualize_sft_parquet, then filter
here without re-running the (expensive) rollout.

Each parquet row is one event window ``{messages, reward}`` where ``reward`` is the
owning EPISODE's reward (avg external-answerer F1), duplicated across the episode's
windows. So filtering rows by ``reward >= threshold`` is equivalent to keeping all
windows of the episodes that passed — the same thing --reward-threshold does at
generation time, just replayable offline.

    python -m uni_mem.sft.filter_sft_parquet \
        --input outputs/sft/sft_v2_2.parquet \
        --output outputs/sft/sft_v2_2_r02.parquet \
        --reward-threshold 0.2
"""
from __future__ import annotations

import argparse
from pathlib import Path


def _hist(rewards: list[float]) -> list[int]:
    bins = [0] * 10
    for r in rewards:
        bins[min(9, max(0, int(float(r) * 10)))] += 1
    return bins


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Filter an SFT parquet by reward / row size.")
    p.add_argument("--input", type=Path, required=True, help="Source SFT parquet.")
    p.add_argument("--output", type=Path, required=True, help="Destination parquet.")
    p.add_argument("--reward-threshold", type=float, default=0.2,
                   help="Keep rows whose reward >= this (default 0.2).")
    p.add_argument("--min-messages", type=int, default=2,
                   help="Drop rows with fewer than this many messages (default 2: "
                        "system/user + >=1 assistant target).")
    p.add_argument("--dry-run", action="store_true", help="Report only; write nothing.")
    args = p.parse_args(argv)

    import pandas as pd

    df = pd.read_parquet(args.input)
    n0 = len(df)
    if n0 == 0:
        print(f"[filter] {args.input} is empty; nothing to do.")
        return 0
    if "reward" not in df.columns or "messages" not in df.columns:
        raise SystemExit(f"[filter] {args.input} lacks 'messages'/'reward' columns: {list(df.columns)}")

    msg_len = df["messages"].map(lambda m: len(m) if hasattr(m, "__len__") else 0)
    keep = (df["reward"].astype(float) >= args.reward_threshold) & (msg_len >= args.min_messages)
    out = df[keep].reset_index(drop=True)

    print(f"[filter] input rows: {n0} | reward hist(0..1): {_hist(df['reward'].tolist())}")
    print(
        f"[filter] kept {len(out)}/{n0} rows "
        f"(reward>={args.reward_threshold}, messages>={args.min_messages})"
    )
    if len(out):
        print(f"[filter] kept reward: min={out['reward'].min():.3f} "
              f"max={out['reward'].max():.3f} mean={out['reward'].mean():.3f}")

    if args.dry_run:
        print("[filter] --dry-run: not writing.")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, index=False)
    print(f"[filter] wrote {len(out)} rows → {args.output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
