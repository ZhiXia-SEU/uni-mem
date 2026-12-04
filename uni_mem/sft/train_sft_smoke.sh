#!/usr/bin/env bash
# Single-GPU SFT smoke: validate the Hydra inheritance chain
# (memory_sft_trainer.yaml → agent_sft_trainer → sft_trainer) + the dynamic
# save_freq hook + checkpoint layout, WITHOUT paying for a full 8-GPU run.
#
# It runs 1 epoch on 1 GPU with save_freq forced high (so it saves once at the end),
# then you inspect global_step_*/ to confirm the checkpoint tree (and whether a
# huggingface/ dir was written inline, deciding first-path vs model_merger in the
# J-score sweep).
#
#   SFT_DATA=outputs/sft/sft_r02_train.parquet \
#   MODEL=/path/to/Qwen3-4B-Instruct-2507 \
#     bash uni_mem/sft/train_sft_smoke.sh
#
# Needs a FREE GPU. --nproc_per_node=1 binds local_rank 0, so an RL run or a stale
# vLLM server sitting on GPU 0 makes FSDP's param broadcast OOM even though a 4B
# model with both offloads on needs only a few GB. Check free cards first
# (`nvidia-smi`), then pin an idle one:
#   CUDA_VISIBLE_DEVICES=7 SFT_DATA=... MODEL=... bash <this script>
# The tell is verl's pre-FSDP log line — "memory allocated (GB): 0.00 ... device
# memory used/total (GB): 73.74/79.35" means someone else holds the card, not us.
#
# After it lands:
#   ls outputs/sft/sft_smoke/global_step_*/            # actor/ present?
#   ls outputs/sft/sft_smoke/global_step_*/actor/      # huggingface/ inline? else sweep merges.
#
# STACK NOTE (resolved on the A800, 2026-07-31): train_sft.py drives verl 0.8's
# NATIVE engine SFTTrainer through the RLLMEngineSFTTrainer subclass. It does NOT
# use rllm's AgentSFTTrainer — on rllm-main that is
# AgentSFTTrainer(spec: SFTSpec, backend="tinker") and rejects `config=` outright
# (TypeError). The overrides below (model.path, engine.*, n_gpus_per_node) are the
# ENGINE schema's keys, matching configs/memory_sft_trainer.yaml, which inherits
# verl's `sft_trainer_engine` group (verl 0.8 no longer ships the older
# `sft_trainer` group at all).

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd)"
export PYTHONPATH="${PYTHONPATH:-}:${REPO_ROOT}"
cd "${REPO_ROOT}"

SFT_DATA="${SFT_DATA:-outputs/sft/sft_r02_train.parquet}"
VAL_DATA="${VAL_DATA:-${SFT_DATA}}"
MODEL="${MODEL:?set MODEL=/path/to/Qwen3-4B-Instruct-2507}"

# Smoke doesn't need the dynamic cadence; force a high save_freq via env so the
# launcher's compute keeps it >= steps (it floors at 1 anyway). EVALS_PER_EPOCH=1
# is fine; the run is short.
export EVALS_PER_EPOCH="${EVALS_PER_EPOCH:-1}"
export SWANLAB_MODE="${SWANLAB_MODE:-local}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-outputs/sft/swanlog}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
# Matches train_sft.sh (incl. the per-backend allocator env). Reduces
# fragmentation-induced OOM; it does NOT help when the card is already occupied
# — see the "needs a FREE GPU" note in the header.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

torchrun --standalone --nnodes=1 --nproc_per_node=1 \
    -m uni_mem.sft.train_sft \
    data.train_files="${SFT_DATA}" \
    data.val_files="${VAL_DATA}" \
    model.path="${MODEL}" \
    data.train_batch_size=1 \
    trainer.total_epochs=1 \
    n_gpus_per_node=1 \
    engine.optimizer_offload=true \
    engine.param_offload=true \
    trainer.experiment_name=sft_smoke \
    "$@"
# Smoke fits a 4B model on ONE GPU by keeping memory minimal:
#   - data.train_batch_size=1: process ONE sequence per step. On 1 GPU, batch=8 would
#     pile 8 long-sequence (vocab=151936) logits/activations onto one card (~54GB) → OOM.
#     The real 8-GPU run keeps yaml's batch=8, which becomes 1 seq/GPU (8/dp_size=8) → fine.
#   - optimizer/param_offload=true: 4B params + fp32 AdamW master (~32GB) can't fit 1 GPU;
#     offload to CPU (slow is fine — smoke only validates the pipeline).
# The real 8-GPU run (train_sft.sh) needs NONE of these — FSDP shards across ranks.
