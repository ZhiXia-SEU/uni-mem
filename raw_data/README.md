# Raw datasets

Place the downloaded raw files here; nothing in this directory is committed.

```text
raw_data/
  locomo/locomo10.json                 # LoCoMo (Maharana et al., 2024) locomo10.json
  longmemeval/longmemeval_oracle.json  # LongMemEval (Wu et al., 2025) oracle split
```

LoCoMo: https://github.com/snap-research/locomo
LongMemEval: https://github.com/xiaowu0162/LongMemEval

Register the splits once the files are in place (needs rllm installed):

```bash
python -m uni_mem.data.prepare_locomo --train-ratio 0.8
python -m uni_mem.data.prepare_longmemeval
```

`--train-ratio` follows the Memory-R2 split (train : validation : test = 2:1:7).
Pass `--full-test` instead when you want the paper-aligned full LoCoMo test set.
