# Training

Two stages, both on Qwen3-4B-Instruct:

1. **SFT cold start** (optional but used for the reported numbers) — teacher
   rollouts over the harness, then a LoRA-free full fine-tune with verl's SFT
   trainer.
2. **Two-stage GRPO** — alternating construction / retrieval updates under one
   shared policy, with event-wise credit and update-robust attribution.

Generated artefacts carry `harness.json` (`version`, `spec_hash`, `bake_params`).
GRPO refuses to resume from a checkpoint whose `spec_hash` differs from the
version it builds (`v4_3` → `3198fc1a`); a missing manifest warns and continues.

## 1. SFT cold start

### 1.1 Teacher rollouts → SFT parquet

The teacher (any strong chat model reachable over an OpenAI-compatible API)
drives the same env/tools as evaluation; its successful trajectories become
supervised data.

```bash
python -m uni_mem.sft.generate_sft_data \
  --harness-version v4_3 \
  --teacher api --teacher-model gpt-5.4 \
  --teacher-base-url "$TEACHER_BASE_URL" --teacher-api-key "$TEACHER_API_KEY" \
  --data-source registry --dataset locomo --split train \
  --num-tasks -1 --trajectories-per-task 4 \
  --reward-threshold 0.4 \
  --mem0-config configs/mem0.yaml \
  --answerer-model gpt-oss-120b --answerer-base-url "$ANSWERER_BASE_URL" \
  --output outputs/sft/sft_v43.parquet
```

Hashed knobs (`--ingestion-chunk-size`, `--recent-dialogue[-k]`) default to
**the harness spec value**; only pass them if you deliberately deviate — doing
so changes `spec_hash` and the parquet will no longer match `v4_3` RL runs.

### 1.2 Filter and split

```bash
python -m uni_mem.sft.filter_sft_parquet \
    --input outputs/sft/sft_v43.parquet \
    --output outputs/sft/sft_v43_clean.parquet
python -m uni_mem.sft.split_train_val \
    --input outputs/sft/sft_v43_clean.parquet \
    --train-out outputs/sft/sft_v43_clean_train.parquet \
    --val-out outputs/sft/sft_v43_clean_val.parquet \
    --val-ratio 0.05
```

### 1.3 Train

```bash
EVALS_PER_EPOCH=1 SWANLAB_MODE=local SWANLAB_LOG_DIR=outputs/sft/swanlog \
bash uni_mem/sft/train_sft.sh \
  data.train_files=outputs/sft/sft_v43_clean_train.parquet \
  data.val_files=outputs/sft/sft_v43_clean_val.parquet \
  model.path=/models/Qwen3-4B-Instruct \
  trainer.experiment_name=sft-4b-v43
```

Defaults match the paper's recipe: lr 1e-5, warmup 0.1, global batch 8,
bf16, max length 16384, 3 epochs, loss on assistant tokens only. `train_sft.py`
passes the harness manifest through into the checkpoint.

### 1.4 Checkpoint selection (optional)

`sweep_ckpt_select_seperate.sh` merges FSDP shards, serves each checkpoint with
vLLM, evaluates on the LoCoMo validation split, and aggregates pass@1 / pass@k,
tool-format rate and next-token entropy:

```bash
HARNESS_VERSION=v4_3 MEM0_CONFIG=configs/mem0.yaml \
  bash uni_mem/sft/sweep_ckpt_select_seperate.sh outputs/sft/<run>
```

Pick the checkpoint that balances pass@1, format compliance and policy entropy
rather than the pass@1 maximum alone.

## 2. Two-stage GRPO

Entry: `uni_mem.entry.train_phased_evnext` (evindex variant — stage-A scoring
recalls memories by the query's evidence IDs through the chunk-lineage index,
which is what makes construction credit independent of the learned retriever).

```bash
BASE_MODEL=/models/Qwen3-4B-Instruct \
SERVE_HOST=127.0.0.1 \
TRAIN_BATCH=4 ROLLOUT_N=8 PPO_MINI=1 \
ALT_INGEST_STEPS=1 ALT_QUERY_STEPS=1 \
USE_JUDGE_OUTCOME=1 \
QUERY_REANSWER_GATE=1 \
REANSWER_INCLUDE_SUPERSEDED=1 SUPERSEDED_KEEP_N=2 \
EXPERIMENT_NAME=unimem_v43_evnext \
COLLECTION_SUFFIX=unimem_v43 \
bash uni_mem/scripts/grpo_phased_evnext.sh
```

What each block does:

| knob | effect |
|---|---|
| `ALT_INGEST_STEPS:ALT_QUERY_STEPS` | update alternation. `1:1` is the paper setting; long blocks (e.g. `32:32`) degrade shared-policy learning. |
| `USE_JUDGE_OUTCOME=1` | reward anchor = graded judge verdict (`avg_A_strict`) instead of F1 — same metric as the reported J. |
| `QUERY_REANSWER_GATE=1` | event-wise credit on the query side: wrong answer → re-answer over evidence-indexed memory; verdict decides learn vs mask. |
| `REANSWER_INCLUDE_SUPERSEDED=1` + `SUPERSEDED_KEEP_N` | update-robust attribution: keep the versions `update_memory` overwrote and show them to the answerer. |
| `TRAIN_BATCH × ROLLOUT_N` | sequences per step (must divide across GPUs). |
| `PPO_MINI` | `TRAIN_BATCH // PPO_MINI` updates per step. |

Immutable requirements enforced at startup: `rllm.credit.commit_mode=per_event_judge`
(the script pins it) and `use_judge_outcome=true`.

### Alternation / schedule sanity

- Both legs must be ≥ 1; the entry raises otherwise.
- `REANSWER_INCLUDE_SUPERSEDED=1` is incompatible with `search_render=full`
  (v4_3 ships `compact`, so the default combination is fine).

### Useful run controls

```bash
TOTAL_EPOCHS=3 SAVE_FREQ=50 SAVE_BEST=1 SAVE_BEST_METRIC=avg_A_strict   # checkpointing
OUTPUT_ROOT=/cache/train                                                # run dir root
DRY_RUN=1 ... bash uni_mem/scripts/grpo_phased_evnext.sh                # assemble only
SKIP_PREFLIGHT=1 ...                                                    # skip preflight
```

### Mem0 / Qdrant

Each run gets its own `run_id` and (with `COLLECTION_SUFFIX`) its own Qdrant
collection. Keep `EMBED_MODEL_NAME` / `EMBED_DIMS` behind the same suffix —
mixing dims in one collection is rejected by Qdrant at the first write.

## 3. Single-stage entry (reference)

`uni_mem.entry.train_memory_agent` (config `uni_mem/configs/memory_grpo_unified.yaml`)
still runs end-to-end episodes with `commit_mode=episode`, useful as the
ablation point where ECA / stage decoupling are off. The phased entry imports
its helpers, so the two cannot drift.

## 4. Compute

Reported runs: Qwen3-4B policy, 8 GPUs, one frozen answerer/judge endpoint and
one embedder endpoint on the same node, `TRAIN_BATCH=2–4`, `ROLLOUT_N=8`.
The exact wall-clock depends on episode length; keep `MAX_MODEL_LEN=30000` and
`max_prompt_length` below it or long LoCoMo conversations will be masked.
