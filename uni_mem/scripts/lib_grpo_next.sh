#!/usr/bin/env bash
# Common launch library for unified GRPO training (rllm-main + verl 0.8).
# Shared config values must use the rllm.* namespace; accelerator-specific
# engine settings remain on the verl-native path. This script runs on training
# nodes only and is normally called by one of the grpo_* wrappers.
set -euo pipefail

# ---- required ----
: "${BASE_MODEL:?set BASE_MODEL=/path/to/Qwen3-4B}"

# Ray workers need the repository on PYTHONPATH; cd also anchors relative config paths.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${PYTHONPATH:-}:${REPO_ROOT}"

# Default to offline mode and direct internal HTTP. Set RL4MEMORY_AIRGAPPED=0
# explicitly when running in a networked development environment.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export RL4MEMORY_AIRGAPPED="${RL4MEMORY_AIRGAPPED:-1}"
# Clear proxy variables as well because httpx honors ALL_PROXY.
export HTTP_PROXY="${HTTP_PROXY:-}" HTTPS_PROXY="${HTTPS_PROXY:-}" ALL_PROXY="${ALL_PROXY:-}"
export http_proxy="${http_proxy:-}" https_proxy="${https_proxy:-}" all_proxy="${all_proxy:-}"
export NO_PROXY="${NO_PROXY:-}" no_proxy="${no_proxy:-}"
# Disable Mem0 telemetry on airgapped training nodes.
export MEM0_TELEMETRY="${MEM0_TELEMETRY:-False}"
# The driver creates one shared Mem0 Ray actor pool and rollout workers only
# attach to it. Keep local spawn pools off: they are unsafe below Ray.
# Sixteen actors is the measured setting for up to 48 concurrent rollouts.
export RL4MEM_MEM0_RAY_ACTORS="${RL4MEM_MEM0_RAY_ACTORS:-16}"
# Local cache for the optional fastembed path.
_hp="${HOME_PATH:-${HOME}}"
export FASTEMBED_CACHE_PATH="${FASTEMBED_CACHE_PATH:-${_hp}/model_zoom/hf_cache}"

# ---- run identity ----
EXPERIMENT_NAME="${EXPERIMENT_NAME:-grpo_unified_$(date +%Y%m%d-%H%M)}"

TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"
TRAIN_BATCH="${TRAIN_BATCH:-4}"
# Updates per step are TRAIN_BATCH // PPO_MINI.
PPO_MINI="${PPO_MINI:-1}"
# Keep sequence parallelism in this variable so the overlong-token guard stays aligned.
ULYSSES_SP="${ULYSSES_SP:-1}"
ROLLOUT_N="${ROLLOUT_N:-8}"
N_PARALLEL="${N_PARALLEL:-32}"
FREE_CACHE_ENGINE="${FREE_CACHE_ENGINE:-true}"
MODEL_DTYPE="${MODEL_DTYPE:-bfloat16}"
NNODES="${NNODES:-1}"
N_GPUS="${N_GPUS:-8}"
SAVE_FREQ="${SAVE_FREQ:-50}"
# save_freq 按固定步频落盘,而 test_freq 验证频繁得多,峰值步往往没存盘。
# SAVE_BEST=1(默认)会在每次"验证创新高"时把当前权重写到 ${EXP_DIR}/best/,
# 覆盖上一个 best;SAVE_BEST=0 则完全不挂这层包装,与改前逐字节一致。
SAVE_BEST="${SAVE_BEST:-1}"
SAVE_BEST_METRIC="${SAVE_BEST_METRIC:-avg_A_strict}"
# best checkpoint 落在哪。留空 = ${EXP_DIR}/best;可填任意路径(含绝对路径),
# 比如 SAVE_BEST_DIR=/cache/ckpt/myrun_best 把它放到大盘上。该目录每次创新高
# 被整体替换,所以给它一个专用路径,别指向已有内容的目录。
# 只在非空时追加 override —— 传 `key=`(空值)在部分 hydra 版本上是解析错误,
# 而 yaml 里的默认空串本来就表示"用 ${EXP_DIR}/best"。
SAVE_BEST_DIR="${SAVE_BEST_DIR:-}"
SAVE_BEST_DIR_OVERRIDE=()
if [[ -n "${SAVE_BEST_DIR}" ]]; then
  SAVE_BEST_DIR_OVERRIDE=( "rllm.checkpoint.save_best_dir=${SAVE_BEST_DIR}" )
fi

# NVIDIA/CUDA only. DEVICE_TYPE stays a single fixed value so the preflight
# probe and `trainer.device` keep one source of truth.
DEVICE_TYPE=cuda

# Keep the default dependency-noise policy identical across GRPO backends.
# RL4MEM_PYTHONWARNINGS is a full override for runs that need different filters.
_default_pythonwarnings="ignore::FutureWarning,ignore::DeprecationWarning"
export PYTHONWARNINGS="${RL4MEM_PYTHONWARNINGS:-${_default_pythonwarnings}}"
DIST_TIMEOUT="${DIST_TIMEOUT:-3600}"

# Engine defaults apply to every wrapper. Set ENFORCE_EAGER=true to diagnose
# graph-path failures.
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-30000}"
ENFORCE_EAGER="${ENFORCE_EAGER:-false}"
USE_TORCH_COMPILE="${USE_TORCH_COMPILE:-true}"

# ---- answerer / judge endpoints (local vLLM on the box) ----
ANSWERER_MODEL="${ANSWERER_MODEL:-qwen3}"
ANSWERER_BASE_URL="${ANSWERER_BASE_URL:-http://127.0.0.1:8300/v1}"
JUDGE_ENABLED="${JUDGE_ENABLED:-true}"
JUDGE_MODEL="${JUDGE_MODEL:-${ANSWERER_MODEL}}"
JUDGE_BASE_URL="${JUDGE_BASE_URL:-${ANSWERER_BASE_URL}}"
JUDGE_MODE="${JUDGE_MODE:-with_evidence}"
case "${JUDGE_MODE}" in
  base|with_evidence|mem0_base) ;;
  *) echo "JUDGE_MODE='${JUDGE_MODE}' unrecognized: only base/with_evidence/mem0_base" >&2; exit 1 ;;
esac

# ---- reward judge ----
# Normalize 1/true/0/false and reject other values.
USE_JUDGE_OUTCOME="${USE_JUDGE_OUTCOME:-true}"
case "${USE_JUDGE_OUTCOME}" in
  1|true|TRUE|True)    USE_JUDGE_OUTCOME=true ;;
  0|false|FALSE|False) USE_JUDGE_OUTCOME=false ;;
  *) echo "USE_JUDGE_OUTCOME='${USE_JUDGE_OUTCOME}' unrecognized: only true/false/1/0" >&2; exit 1 ;;
esac
# Judge-based reward requires the judge endpoint.
if [[ "${USE_JUDGE_OUTCOME}" == "true" ]]; then
  JUDGE_ENABLED=true
fi

EXP_DIR="outputs/grpo_unified/${EXPERIMENT_NAME}"
mkdir -p "${EXP_DIR}/hydra"

# Use a local SwanLab database by default; preflight verifies that it is writable.
export SWANLAB_MODE="${SWANLAB_MODE:-local}"
# Share one log directory across experiments. It must be on a local filesystem
# because SQLite WAL is unsafe on NFS/EFS.
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-outputs/grpo_unified/swanlog}"
if [[ "${SWANLAB_MODE}" == "local" ]]; then
  mkdir -p "${SWANLAB_LOG_DIR}"
  _swanlog_fstype="$(stat -f -c %T "${SWANLAB_LOG_DIR}" 2>/dev/null || echo unknown)"
  case "${_swanlog_fstype}" in
    nfs*|cifs|smb*|fuse*)
      echo "[lib_grpo_next] ⚠ SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR} 在网络文件系统上(${_swanlog_fstype})。SQLite WAL 在 NFS/EFS 上有 SIGBUS 打死训练的前科(2026-07-22);建议传本地盘路径,如 SWANLAB_LOG_DIR=/cache/train/swanlog。" >&2 ;;
  esac
fi

# ---- preflight (set SKIP_PREFLIGHT=1 to skip) ----
preflight() {
  local f
  for f in .env configs/mem0.yaml raw_data/locomo/locomo10.json; do
    [[ -e "${f}" ]] || { echo "[preflight] missing ${f} (cwd=$(pwd))" >&2; exit 1; }
  done

  # .env is loaded by the package import; chat and embedding endpoints are separate.
  python3 - <<'PY' || { echo "[preflight] .env 关键 env 缺失" >&2; exit 1; }
import os
import uni_mem  # noqa: F401  side effect: load .env (+ airgapped sanitize)
required = ["OPENAI_API_KEY", "OPENAI_BASE_URL", "EMBEDDING_API_KEY", "EMBEDDING_BASE_URL"]
missing = [k for k in required if not os.environ.get(k)]
if missing:
    raise SystemExit(f"missing after import uni_mem: {missing}")
PY

  # Print core package versions before constructing Ray workers.
  python3 - <<'PY' || { echo "[preflight] 核心依赖 import 失败 — 见 docs/unified_path_rules.md 末的依赖阶梯" >&2; exit 1; }
for mod in ("rllm", "verl", "vllm", "transformers"):
    m = __import__(mod)
    print(f"[preflight] {mod} {getattr(m, '__version__', '?')}")
PY

  # Verify the CUDA backend before creating the placement group.
  python3 - <<'PY' || { echo "[preflight] 设备后端探针失败 — 见 INSTALL_NVIDIA.md" >&2; exit 1; }
import sys

import torch

if not torch.cuda.is_available():
    print("[preflight] torch.cuda.is_available() 为 False — 检查驱动 / CUDA 12.6 / CUDA_VISIBLE_DEVICES", file=sys.stderr)
    sys.exit(1)
print(f"[preflight] torch {torch.__version__}, CUDA {torch.version.cuda}, device_count = {torch.cuda.device_count()}")
PY

  # Verify that local SwanLab can produce its runs.swanlab database.
  if [[ "${SWANLAB_MODE}" == "local" && "${SKIP_SWANLAB_PROBE:-0}" != "1" ]]; then
    python3 - <<'PY' || { echo "[preflight] swanlab local 探针失败:当前环境在 local 模式产不出 runs.swanlab(swanlab 未装,或缺 swanboard==0.1.10b2 —— pip install 'swanlab[dashboard]')。确认不需要本地看板可 SKIP_SWANLAB_PROBE=1 或 SWANLAB_MODE=offline。" >&2; exit 1; }
import os
import sys
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)  # 任何按 cwd 落盘的旁产物都留在临时目录
    probe_dir = os.path.join(tmp, "swanlog")
    os.environ["SWANLAB_LOG_DIR"] = probe_dir  # 双保险:env 与显式参数同指探针目录
    import swanlab

    swanlab.init(project="preflight_probe", mode="local", logdir=probe_dir)
    swanlab.log({"probe": 1.0})
    swanlab.finish()
    db = os.path.join(probe_dir, "runs.swanlab")
    if not os.path.exists(db):
        print(f"[preflight] swanlab run 建了但没写 db: {db} 不存在(swanboard 缺失/版本不符被静默吞掉)", file=sys.stderr)
        sys.exit(1)
print("[preflight] swanlab local 探针通过(runs.swanlab 可产出)")
PY
  fi

  # The effective rollout batch must divide across all GPUs.
  local total_gpus=$((NNODES * N_GPUS)) real_train=$((TRAIN_BATCH * ROLLOUT_N))
  if (( real_train % total_gpus != 0 )); then
    echo "[preflight] 约束(1)违反: train_batch×rollout.n=${real_train} 不能被 total_gpus=${total_gpus} 整除" >&2
    exit 1
  fi
  if (( TRAIN_BATCH < PPO_MINI )); then
    echo "[preflight] ⚠ TRAIN_BATCH=${TRAIN_BATCH} < PPO_MINI=${PPO_MINI} → updates/step 塌到 1(R-2 新法则)" >&2
  fi

  # Optional local checks.
  if [[ "${SKIP_PYTEST:-1}" != "1" ]]; then
    PYTHONPATH=. python3 -m pytest tests/ uni_mem/tests/ -q --tb=line \
      || { echo "[preflight] pytest 失败" >&2; exit 1; }
  fi
  if [[ "${SKIP_DATA:-1}" != "1" ]]; then
    python3 -m uni_mem.data.prepare_locomo --train-ratio "${TRAIN_RATIO:-0.4}"
    python3 - <<PY || { echo "[preflight] 数据注册回读失败" >&2; exit 1; }
from rllm.data import DatasetRegistry
train = DatasetRegistry.load_dataset("${RL4MEM_TRAIN_DATASET:-locomo}", "train")
val = DatasetRegistry.load_dataset("locomo", "test")
assert train is not None and val is not None, "dataset not registered"
PY
  fi
  echo "[preflight] all checks passed"
}
if [[ "${SKIP_PREFLIGHT:-0}" != "1" && "${DRY_RUN:-0}" != "1" ]]; then
  preflight
elif [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[lib_grpo_next] DRY_RUN=1 — preflight 跳过(只拼命令,不碰依赖/服务)"
else
  echo "[lib_grpo_next] SKIP_PREFLIGHT=1 — preflight skipped"
fi

# ---- truncation diagnostics (default off) ----
DUMP_TRUNCATIONS="${DUMP_TRUNCATIONS:-0}"
TRUNC_DUMP_CAP="${TRUNC_DUMP_CAP:-20}"
if [[ "${DUMP_TRUNCATIONS}" == "1" ]]; then
  export RL4MEM_DUMP_TRUNCATIONS=1
  export RL4MEM_TRUNC_DUMP_DIR="${EXP_DIR}"
  export RL4MEM_TRUNC_DUMP_CAP="${TRUNC_DUMP_CAP}"
  echo "[lib_grpo_next] ⚠ truncation dump: ON -> ${EXP_DIR}/truncations/ (per-step prompt tokenization doubles; diagnostics only)" >&2
else
  unset RL4MEM_DUMP_TRUNCATIONS 2>/dev/null || true
fi

# ---- judge state banner ----
if [[ "${JUDGE_ENABLED}" == "true" ]]; then
  if [[ "${USE_JUDGE_OUTCOME}" == "true" ]]; then
    echo "[lib_grpo_next] ⚠ reward judge: ON + outcome=avg_A_strict (judge-as-reward — 方案 D anchor) mode=${JUDGE_MODE} model=${JUDGE_MODEL} @ ${JUDGE_BASE_URL}" >&2
  else
    echo "[lib_grpo_next] reward judge: ON (monitoring J-score only; reward stays avg_f1) mode=${JUDGE_MODE} model=${JUDGE_MODEL} @ ${JUDGE_BASE_URL}"
  fi
else
  echo "[lib_grpo_next] reward judge: OFF (avg_A stays 0 placeholder, no judge calls)"
fi

# ---- checkpoint banner ----
# save_freq 与 save_best 是两条独立的落盘触发器,读 console.log 时要能一眼分清。
if [[ "${SAVE_BEST}" == "1" || "${SAVE_BEST}" == "true" ]]; then
  echo "[lib_grpo_next] checkpoint: save_freq=${SAVE_FREQ}步 -> ${EXP_DIR}/global_step_N/ | save_best=1 metric=val/*/${SAVE_BEST_METRIC} -> ${SAVE_BEST_DIR:-${EXP_DIR}/best} (每次验证创新高即整体替换)"
else
  echo "[lib_grpo_next] checkpoint: save_freq=${SAVE_FREQ}步 -> ${EXP_DIR}/global_step_N/ | save_best=OFF"
fi

# ---- overlong-episode guard ----
# Keep the guard and packer budgets derived from the same token limit. A ratio
# below one leaves padding headroom; PPO_MAX_TOKEN_LEN=0 disables the guard.
PPO_MAX_TOKEN_LEN="${PPO_MAX_TOKEN_LEN:-35000}"
OVERLONG_BUDGET_RATIO="${OVERLONG_BUDGET_RATIO:-0.95}"
export RL4MEM_OVERLONG_TOKEN_BUDGET=$(python3 -c "print(int(${PPO_MAX_TOKEN_LEN} * ${ULYSSES_SP} * ${OVERLONG_BUDGET_RATIO}))")
echo "[lib_grpo_next] overlong guard budget = ${RL4MEM_OVERLONG_TOKEN_BUDGET} tokens (= ${PPO_MAX_TOKEN_LEN} × SP${ULYSSES_SP} × ${OVERLONG_BUDGET_RATIO})"
# Do not inject the same Hydra key twice; a caller override must agree with the guard.
_cli_ppo_max=""
for _a in "$@"; do
  case "${_a}" in
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=*) _cli_ppo_max="${_a#*=}" ;;
  esac
done
PPO_TOKEN_LEN_OVERRIDE=()
if [[ -n "${_cli_ppo_max}" ]]; then
  if [[ "${_cli_ppo_max}" != "${PPO_MAX_TOKEN_LEN}" ]]; then
    echo "[lib_grpo_next] ✗ CLI 传了 ppo_max_token_len_per_gpu=${_cli_ppo_max},与 PPO_MAX_TOKEN_LEN=${PPO_MAX_TOKEN_LEN} 不一致 → overlong guard 预算与 verl 断言脱钩。二选一:删掉 CLI 里的这个键(推荐,lib 会注入),或 export PPO_MAX_TOKEN_LEN=${_cli_ppo_max} 保持同源。" >&2
    exit 1
  fi
  echo "[lib_grpo_next] ppo_max_token_len_per_gpu=${_cli_ppo_max} 已由 CLI 传入,lib 不再重复注入(值一致 ✓)"
elif [[ "${PPO_MAX_TOKEN_LEN}" != "0" ]]; then
  PPO_TOKEN_LEN_OVERRIDE=("actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN}")
fi

# ---- engine overrides ----
# Caller-supplied Hydra values take precedence.
_cli_has_key() {   # $1=dotted key,其余=CLI args;命中 key= / +key= / ++key= 都算
  local _k="$1"; shift
  local _a
  for _a in "$@"; do
    case "${_a}" in "${_k}="*|"+${_k}="*|"++${_k}="*) return 0 ;; esac
  done
  return 1
}
ENGINE_OVERRIDES=()
_cli_has_key actor_rollout_ref.rollout.gpu_memory_utilization "$@" \
  || ENGINE_OVERRIDES+=("actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL}")
_cli_has_key actor_rollout_ref.rollout.max_model_len "$@" \
  || ENGINE_OVERRIDES+=("actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}")
_cli_has_key actor_rollout_ref.rollout.enforce_eager "$@" \
  || ENGINE_OVERRIDES+=("actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER}")
_cli_has_key actor_rollout_ref.actor.use_torch_compile "$@" \
  || ENGINE_OVERRIDES+=("actor_rollout_ref.actor.use_torch_compile=${USE_TORCH_COMPILE}")

echo "[lib_grpo_next] launching ${EXPERIMENT_NAME} (PPO_MINI=${PPO_MINI} → $((TRAIN_BATCH / PPO_MINI)) updates/step, SP=${ULYSSES_SP})"
echo "[lib_grpo_next] engine: mem_util=${GPU_MEM_UTIL} max_model_len=${MAX_MODEL_LEN} enforce_eager=${ENFORCE_EAGER} torch_compile=${USE_TORCH_COMPILE} free_cache_engine=${FREE_CACHE_ENGINE}"
echo "[lib_grpo_next] mem0: shared_ray_actors=${RL4MEM_MEM0_RAY_ACTORS} (local spawn pools disabled)"

# Build one command so DRY_RUN can print the resolved launch arguments.
LAUNCH_CMD=(
  python3 -m "${ENTRY_MODULE:-uni_mem.entry.train_memory_agent}"
  actor_rollout_ref.model.path="${BASE_MODEL}"
  actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI}"
  actor_rollout_ref.actor.ulysses_sequence_parallel_size="${ULYSSES_SP}"
  ${PPO_TOKEN_LEN_OVERRIDE[@]+"${PPO_TOKEN_LEN_OVERRIDE[@]}"}
  ${ENGINE_OVERRIDES[@]+"${ENGINE_OVERRIDES[@]}"}
  actor_rollout_ref.actor.fsdp_config.model_dtype="${MODEL_DTYPE}"
  actor_rollout_ref.rollout.n="${ROLLOUT_N}"
  actor_rollout_ref.rollout.free_cache_engine="${FREE_CACHE_ENGINE}"
  actor_rollout_ref.nccl_timeout="${DIST_TIMEOUT}"
  trainer.nnodes="${NNODES}"
  trainer.n_gpus_per_node="${N_GPUS}"
  trainer.device="${DEVICE_TYPE}"
  trainer.default_local_dir="${EXP_DIR}"
  rllm.trainer.experiment_name="${EXPERIMENT_NAME}"
  rllm.trainer.total_epochs="${TOTAL_EPOCHS}"
  rllm.trainer.save_freq="${SAVE_FREQ}"
  rllm.checkpoint.save_best="${SAVE_BEST}"
  rllm.checkpoint.save_best_metric="${SAVE_BEST_METRIC}"
  ${SAVE_BEST_DIR_OVERRIDE[@]+"${SAVE_BEST_DIR_OVERRIDE[@]}"}
  rllm.rollout.n="${ROLLOUT_N}"
  rllm.data.train_batch_size="${TRAIN_BATCH}"
  rllm.workflow.n_parallel_tasks="${N_PARALLEL}"
  rllm.external_answerer.model="${ANSWERER_MODEL}"
  rllm.external_answerer.base_url="${ANSWERER_BASE_URL}"
  rllm.reward_judge.enabled="${JUDGE_ENABLED}"
  rllm.reward_judge.model="${JUDGE_MODEL}"
  rllm.reward_judge.base_url="${JUDGE_BASE_URL}"
  rllm.reward_judge.mode="${JUDGE_MODE}"
  rllm.reward.use_judge_outcome="${USE_JUDGE_OUTCOME}"
  hydra.run.dir="${EXP_DIR}/hydra"
  "$@"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[lib_grpo_next] DRY_RUN=1 — 只打印,不启动:"
  printf '  %s\n' "${LAUNCH_CMD[@]}"
  exit 0
fi

"${LAUNCH_CMD[@]}" 2>&1 | tee "${EXP_DIR}/console.log"
