"""Split an SFT parquet into train / held-out val shards (row-level, reproducible).

The SFT trainer's built-in ``test_freq`` computes a val-loss on ``data.val_files``.
That val-loss is only a trend/over-fit monitor — the real checkpoint selection is
the conv-30 J-score sweep (sweep_jscore.sh), run after training. To keep the
monitor honest (no leakage) we hold out a small random slice of rows here instead
of pointing ``val_files`` at the training set.

Row-level (not conversation-level) split is fine: each row is one event window and
val-loss is a coarse monitor, not the selection metric. The split is seeded so it
is reproducible.

    PYTHONPATH=. python -m uni_mem.sft.split_train_val \
        --input outputs/sft/sft_r02.parquet \
        --train-out outputs/sft/sft_r02_train.parquet \
        --val-out outputs/sft/sft_r02_val.parquet \
        --val-ratio 0.05 --seed 42
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Split an SFT parquet into train/val shards.")
    p.add_argument("--input", type=Path, required=True, help="Source SFT parquet.")
    p.add_argument("--train-out", type=Path, required=True, help="Destination train parquet.")
    p.add_argument("--val-out", type=Path, required=True, help="Destination val parquet.")
    p.add_argument("--val-ratio", type=float, default=0.05,
                   help="Fraction of rows held out for val (default 0.05).")
    p.add_argument("--seed", type=int, default=42, help="Shuffle seed for reproducibility.")
    p.add_argument("--min-val", type=int, default=1,
                   help="Floor on val row count so a tiny dataset still yields a monitor (default 1).")
    args = p.parse_args(argv)

    import pandas as pd

    df = pd.read_parquet(args.input)
    n = len(df)
    if n == 0:
        raise SystemExit(f"[split] {args.input} is empty; nothing to split.")
    if not (0.0 < args.val_ratio < 1.0):
        raise SystemExit(f"[split] --val-ratio must be in (0,1), got {args.val_ratio}")

    # Reproducible shuffle, then slice. frac=1 + fixed random_state gives a stable order.
    shuffled = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    n_val = max(args.min_val, int(round(n * args.val_ratio)))
    n_val = min(n_val, n - 1) if n > 1 else 0  # always keep >=1 train row when possible
    val_df = shuffled.iloc[:n_val].reset_index(drop=True)
    train_df = shuffled.iloc[n_val:].reset_index(drop=True)

    for out, part in ((args.train_out, train_df), (args.val_out, val_df)):
        out.parent.mkdir(parents=True, exist_ok=True)
        part.to_parquet(out, index=False)

    print(
        f"[split] {args.input} rows={n} → train={len(train_df)} ({args.train_out}) "
        f"val={len(val_df)} ({args.val_out}) | val_ratio={args.val_ratio} seed={args.seed}"
    )
    if len(val_df) < 5:
        print(
            f"[split] NOTE: only {len(val_df)} val rows — enough for a val-loss trend, "
            f"but noisy. Selection is the conv-30 J-score sweep regardless."
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
