#!/usr/bin/env bash
# LongMemEval (out-of-distribution) evaluation with the v4_3 harness.
#
# Required env:
#   POLICY_BASE_URL      e.g. http://127.0.0.1:8000/v1   (local vLLM)
#   POLICY_TOKENIZER     HF dir of the served checkpoint
# Optional env (defaults in brackets):
#   POLICY_MODEL [uni_mem]  SPLIT [test]  MAX_TASKS [-1]
#   MEM0_CONFIG [configs/mem0.yaml]  OUTPUT_DIR [outputs/eval/longmemeval_<ts>]
#   ANSWERER_MODEL [gpt-oss-120b]  JUDGE_MODEL [gpt-4o-mini]
#
# LongMemEval is registered as a test-only split; run data prep first
# (python -m uni_mem.data.prepare_longmemeval).
set -euo pipefail

: "${POLICY_BASE_URL:?set POLICY_BASE_URL (vLLM /v1 endpoint)}"
: "${POLICY_TOKENIZER:?set POLICY_TOKENIZER (HF dir of the served model)}"

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="${PYTHONPATH:-}:$PWD"

OUTPUT_DIR="${OUTPUT_DIR:-outputs/eval/longmemeval_$(date +%Y%m%d-%H%M)}"

ARGS=(
  --dataset longmemeval
  --split "${SPLIT:-test}"
  --harness-version v4_3
  --vllm-base-url "${POLICY_BASE_URL}"
  --vllm-model "${POLICY_MODEL:-uni_mem}"
  --tokenizer-path "${POLICY_TOKENIZER}"
  --mem0-config "${MEM0_CONFIG:-configs/mem0.yaml}"
  --external-answerer
  --answerer-model "${ANSWERER_MODEL:-gpt-oss-120b}"
  --judge gpt-4o
  --judge-model "${JUDGE_MODEL:-gpt-4o-mini}"
  --judge-mode with_evidence
  --max-tasks "${MAX_TASKS:--1}"
  --output-dir "${OUTPUT_DIR}"
)
[[ -n "${ANSWERER_BASE_URL:-}" ]] && ARGS+=(--answerer-base-url "${ANSWERER_BASE_URL}")
[[ -n "${ANSWERER_API_KEY:-}" ]] && ARGS+=(--answerer-api-key "${ANSWERER_API_KEY}")
[[ -n "${JUDGE_BASE_URL:-}" ]]   && ARGS+=(--judge-base-url "${JUDGE_BASE_URL}")
[[ -n "${JUDGE_API_KEY:-}" ]]    && ARGS+=(--judge-api-key "${JUDGE_API_KEY}")

echo "[eval_longmemeval] output=${OUTPUT_DIR}"
exec python -m uni_mem.eval.run_eval "${ARGS[@]}" "$@"
