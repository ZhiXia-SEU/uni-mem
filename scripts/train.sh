#!/usr/bin/env bash
# Two-stage GRPO with the paper defaults (event-wise credit + update-robust
# attribution both ON). Delegates to uni_mem/scripts/grpo_phased_evnext.sh.
#
# Required env:
#   BASE_MODEL    HF dir of the policy initialisation (Qwen3-4B-Instruct, or the
#                 SFT checkpoint)
#   SERVE_HOST    host running answerer / judge / embedder / Qdrant
# Optional env (defaults shown):
#   TRAIN_BATCH=4  ROLLOUT_N=8  PPO_MINI=1
#   ALT_INGEST_STEPS=1  ALT_QUERY_STEPS=1
#   USE_JUDGE_OUTCOME=1
#   QUERY_REANSWER_GATE=1                 # event-wise credit
#   REANSWER_INCLUDE_SUPERSEDED=1         # update-robust attribution
#   SUPERSEDED_KEEP_N=2
#   EXPERIMENT_NAME=unimem_v43  COLLECTION_SUFFIX=unimem_v43
#
# Any extra args are passed through as Hydra overrides.
set -euo pipefail

: "${BASE_MODEL:?set BASE_MODEL = policy HF model directory}"
: "${SERVE_HOST:?set SERVE_HOST = host serving answerer/judge/embedder/qdrant}"

cd "$(dirname "${BASH_SOURCE[0]}")/.."

export TRAIN_BATCH="${TRAIN_BATCH:-4}"
export ROLLOUT_N="${ROLLOUT_N:-8}"
export PPO_MINI="${PPO_MINI:-1}"
export ALT_INGEST_STEPS="${ALT_INGEST_STEPS:-1}"
export ALT_QUERY_STEPS="${ALT_QUERY_STEPS:-1}"
export USE_JUDGE_OUTCOME="${USE_JUDGE_OUTCOME:-1}"
export QUERY_REANSWER_GATE="${QUERY_REANSWER_GATE:-1}"
export REANSWER_INCLUDE_SUPERSEDED="${REANSWER_INCLUDE_SUPERSEDED:-1}"
export SUPERSEDED_KEEP_N="${SUPERSEDED_KEEP_N:-2}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-unimem_v43}"
export COLLECTION_SUFFIX="${COLLECTION_SUFFIX:-unimem_v43}"

echo "[train] entry=phased-evnext batch=${TRAIN_BATCH}x${ROLLOUT_N} alt=${ALT_INGEST_STEPS}:${ALT_QUERY_STEPS} gate=${QUERY_REANSWER_GATE} superseded=${REANSWER_INCLUDE_SUPERSEDED}/${SUPERSEDED_KEEP_N}"
exec bash uni_mem/scripts/grpo_phased_evnext.sh "$@"
