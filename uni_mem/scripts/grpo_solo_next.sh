#!/usr/bin/env bash
# Single-node GRPO topology wrapper.
# Required: BASE_MODEL and SERVE_HOST.  It configures frozen-service endpoints,
# Mem0 identity, device visibility, and the checkpoint root, then delegates
# shared training settings to lib_grpo_next.sh.  Use a distinct
# COLLECTION_SUFFIX when jobs share Qdrant.
set -euo pipefail

: "${BASE_MODEL:?必须设 BASE_MODEL = policy HF 模型目录}"
: "${SERVE_HOST:?必须设 SERVE_HOST = 服务节点内网 IP(answerer/embedder/qdrant 所在)}"

_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Service endpoints; judge defaults are set by lib_grpo_next.sh.
ANSWERER_PORT="${ANSWERER_PORT:-8300}"
EMBED_PORT="${EMBED_PORT:-8001}"
export ANSWERER_BASE_URL="${ANSWERER_BASE_URL:-http://${SERVE_HOST}:${ANSWERER_PORT}/v1}"
export EMBEDDING_BASE_URL="${EMBEDDING_BASE_URL:-http://${SERVE_HOST}:${EMBED_PORT}/v1}"

# Mem0 settings must match the frozen service.
EMBED_MODEL_NAME="${EMBED_MODEL_NAME:-qwen3-embedding}"
EMBED_DIMS="${EMBED_DIMS:-2560}"
QDRANT_HOST="${QDRANT_HOST:-${SERVE_HOST}}"
# Use the short hostname as the default collection suffix.
COLLECTION_SUFFIX="${COLLECTION_SUFFIX:-${HOSTNAME%%.*}}"
COLLECTION_SUFFIX="${COLLECTION_SUFFIX:-solo}"
COLLECTION_NAME="${COLLECTION_NAME:-rl4mem_d${EMBED_DIMS}_${COLLECTION_SUFFIX}}"

# Single-node topology.
export NNODES=1
export N_GPUS="${N_GPUS:-8}"
_VISIBLE_VAR="CUDA_VISIBLE_DEVICES"
# Generate visibility only when the caller did not set it.
if [[ -z "${!_VISIBLE_VAR:-}" ]]; then
    _csv=""; for ((_i=0;_i<N_GPUS;_i++)); do _csv+="${_i}"; (( _i<N_GPUS-1 )) && _csv+=","; done
    export "${_VISIBLE_VAR}=${_csv}"
fi
VISIBLE_DEVICES="${!_VISIBLE_VAR}"
unset RAY_ADDRESS 2>/dev/null || true

# Output location.
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-grpo_solo_$(date +%Y%m%d-%H%M)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/cache/train}"

TOPO_OVERRIDES=(
  "+rllm.mem0.overrides.embedder.config.model=${EMBED_MODEL_NAME}"
  "+rllm.mem0.overrides.vector_store.config.embedding_model_dims=${EMBED_DIMS}"
  "+rllm.mem0.overrides.vector_store.config.collection_name=${COLLECTION_NAME}"
  "+rllm.mem0.overrides.vector_store.config.host=${QDRANT_HOST}"
  "trainer.default_local_dir=${OUTPUT_ROOT}/grpo_unified/${EXPERIMENT_NAME}"
)

echo "[grpo_solo_next] ${EXPERIMENT_NAME}: serve=${SERVE_HOST} embed=${EMBED_MODEL_NAME}/d${EMBED_DIMS} collection=${COLLECTION_NAME} ${_VISIBLE_VAR}=${VISIBLE_DEVICES} ckpt=${OUTPUT_ROOT}/grpo_unified/${EXPERIMENT_NAME}"
echo "[grpo_solo_next] exec lib_grpo_next.sh ${TOPO_OVERRIDES[*]} $*"
# lib_grpo_next.sh handles DRY_RUN after assembling all overrides.

exec bash "${_HERE}/lib_grpo_next.sh" "${TOPO_OVERRIDES[@]}" "$@"
