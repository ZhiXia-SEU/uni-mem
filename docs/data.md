# Data

## Raw files

```text
raw_data/
  locomo/locomo10.json                 # LoCoMo (Maharana et al., 2024)
  longmemeval/longmemeval_oracle.json  # LongMemEval (Wu et al., 2025), oracle split
```

Neither file is committed. Download from the upstream releases:

- LoCoMo: <https://github.com/snap-research/locomo>
- LongMemEval: <https://github.com/xiaowu0162/LongMemEval>

## LoCoMo

`uni_mem.data.prepare_locomo` normalizes `locomo10.json` into registry rows
(`conversation`, `qa_pairs`, `evidence_text`, `reference_date`) and expands each
conversation with frozen QA subsets used for GRPO sibling comparisons.

```bash
# Memory-R2-style split: train : validation : test = 2:1:7
python -m uni_mem.data.prepare_locomo --train-ratio 0.8

# paper-aligned full test set
python -m uni_mem.data.prepare_locomo --full-test
```

Notes:

- Categories follow LoCoMo's numbering; category 5 (adversarial) is excluded
  from scoring (`exclude_categories=(5,)` in the harness spec and in the reward
  function), because those questions have no gold answer.
- `--prefix-k K` registers a `locomo_prefix_k{K}` variant that truncates each
  conversation to its first K sessions; useful for short smoke runs.

## LongMemEval

`uni_mem.data.prepare_longmemeval` flattens `haystack_sessions` into one dated
turn list per question and registers it as a **test-only** split (it is the
out-of-distribution set here).

```bash
python -m uni_mem.data.prepare_longmemeval
```

Per-record granularity is one QA → one row; `question_type` is preserved so
results can be broken down by category (single-session-user / -assistant /
-preference, multi-session, temporal-reasoning, knowledge-update).

## Where the registered data lives

Registration goes through rllm's `DatasetRegistry`, so the parquet files live in
rllm's data directory rather than in this repository. Re-register after moving
machines; eval/training read by name (`--dataset locomo`, `--dataset
longmemeval`).
