#!/usr/bin/env bash
# Launch SFT training on a single 8-GPU node.
# All Hydra overrides should be passed as positional args (pass-through to train_sft.py).
#
# Required overrides:
#   data.train_files=...        (e.g. outputs/sft/sft_r02_train.parquet)
#   data.val_files=...          (held-out 5% from split_train_val.py)
#   model.path=...              (e.g. /path/to/Qwen3-4B-Instruct-2507; ENGINE schema key
#                                — NOT partial_pretrain, which was the old rllm
#                                agent_sft_trainer schema; see train_sft.py docstring)
#   trainer.experiment_name=...
#
# Cadence / logging env (read by train_sft.py, not Hydra args):
#   EVALS_PER_EPOCH=1           # checkpoints+val-loss points per epoch; resolved to
#                               #   trainer.save_freq/test_freq from the train parquet
#                               #   row count. Exceeding one epoch's step total degrades
#                               #   to every step. sweep_ckpt_select.sh needs this > 1.
#   SWANLAB_MODE=local          # offline swanlab; view with `swanlab watch -l <dir>`
#   SWANLAB_LOG_DIR=outputs/sft/swanlog
#
# Optional Hydra overrides:
#   trainer.total_epochs=3
#   data.train_batch_size=8
#   data.max_length=16336

set -euo pipefail

# Resolve repo root so PYTHONPATH is correct regardless of cwd.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd)"
export PYTHONPATH="${PYTHONPATH:-}:${REPO_ROOT}"

NPROC="${NPROC_PER_NODE:-8}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

# Reduce vLLM/HF tokenizer thrashing during training.
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ "${NNODES}" == "1" ]]; then
    LAUNCH_ARGS=(--standalone --nnodes=1 --nproc_per_node="${NPROC}")
else
    LAUNCH_ARGS=(
        --nnodes="${NNODES}"
        --node_rank="${NODE_RANK}"
        --nproc_per_node="${NPROC}"
        --master_addr="${MASTER_ADDR}"
        --master_port="${MASTER_PORT}"
    )
fi

cd "${REPO_ROOT}"
exec torchrun "${LAUNCH_ARGS[@]}" \
    -m uni_mem.sft.train_sft \
    "$@"
