#!/usr/bin/env bash
# 服务节点启动器:uni_mem/scripts/grpo_solo_next.sh 的拓扑封装默认连这里起的端口。
# ============================================================================
# serve_frozen.sh —— 冻结服务启动器(answerer/judge + embedder + qdrant)
# ============================================================================
#
# 把「布局 B 服务节点」要起的三件东西固化成一个可复用、带健康检查、前台阻塞的
# 脚本,把三件服务固化成一个可复用、带健康检查、前台阻塞的启动器:
#
#   ① qdrant           (:6333)         —— 向量库(可选,未设 QDRANT_BIN 则跳过)
#   ② embedder  vLLM   (:8001)         —— qwen3-4b embedding
#   ③ answerer/judge vLLM (:8300 TP×DP)  —— qwen3-30b-a3b(MoE),judge 复用同端点
#
# 全部绑 0.0.0.0;起完轮询各自健康端点;然后前台 `wait` 阻塞 —— 任一服务进程
# 退出即触发脚本退出(让云道平台重拉整个 job)。
#
# ── 卡分配(8×A800 80G;服务节点整节点做服务、不进训练池 → 用满不亏)────────────
#   answerer/judge  GPU 0-5(6 张) = TP2 × DP3   —— MoE 开 EP,单端点 :8300 内部 LB
#   embedder        GPU 6(1 张)   = TP1 × DP1   —— GPU 7 默认保留(见下)
#   → 为什么 TP2×DP3 而非 TP6/TP1×6:吞吐要的是多副本(DP)聚合,不是大 TP;TP2 是
#     30b-a3b「够用的最小 TP」(每卡权重 ~30GB,余 ~40GB 做 KV),DP3 横向扩并发;
#     answerer 端点同时扛 answerer+judge 两路,给 6 卡不算多。
#   → embedder 单次前向、单请求便宜两个数量级,1 卡够喂 rollout;ingest 期若 rollout
#     明显等 embedder,设 EMBED_GPUS=6,7 EMBED_DP=2 加第 2 副本(GPU 7)。
#
# ── 关于「反向代理提并发」──────────────────────────────────────────────────────
#   单个 vLLM 实例靠 continuous batching 自己组批,不需要外部代理;代理只在「多副本
#   要一个稳定端点做 LB」时才需要。本脚本用 vLLM 原生 --data-parallel-size(单端点、
#   内部 LB),不引外部代理。若你的 vLLM 版本上 MoE+DP 有坑,兜底走「多进程 + LiteLLM」:
#   起 3 个 TP=2 独立进程(:8301/2/3,各占 0,1 / 2,3 / 4,5),前面挂 LiteLLM 同名
#   model_list 暴露 :8300(least-busy 路由,比 nginx round-robin 抗长短请求混合)。

#
# ── 两种用法 ──────────────────────────────────────────────────────────────────
#   (A) 云道自动编排:由 grpo_yundao.sh 在服务节点(末尾 rank)自动 exec,无需手动。
#   (B) 手动布局 B:在服务节点上直接跑,再在训练 head 起训练:
#         ANSWERER_MODEL_PATH=/path/Qwen3-8B EMBED_MODEL_PATH=/path/Qwen3-Embedding-0.6B \
#         QDRANT_BIN=~/qdrant/qdrant bash scripts/train/serve_frozen.sh
#
# ── 必填 env ────────────────────────────────────────────────────────────────
#   ANSWERER_MODEL_PATH   answerer/judge 的 HF 模型目录(qwen3-30b-a3b)
#   EMBED_MODEL_PATH      embedder 的 HF 模型目录(qwen3-4b embedding)
#
# ── 常用可选 env(默认见下)──────────────────────────────────────────────────
#   QDRANT_BIN            qdrant 原生二进制路径;不设 = 跳过起 qdrant
#   ANSWERER_PORT/EMBED_PORT/QDRANT_PORT   端口
#   ANSWERER_GPUS (0,1,2,3,4,5)  ANSWERER_TP (2)  ANSWERER_DP (3)   answerer 卡/TP/DP
#   EMBED_GPUS    (6)            EMBED_TP    (1)  EMBED_DP    (1)   embedder 卡/TP/DP
#   ANSWERER_EP   (true)         MoE 开专家并行(qwen3-30b-a3b 需要);稠密模型设 false
#   SERVICE_LOG_MAX_LINES (1000)  每个服务日志保留的最近行数
#   SERVICE_LOG_MAX_BYTES (67108864) 每个日志的字节硬上限(64 MiB)
#   SERVICE_LOG_BOUNDED (1)       0 = 关闭限制、恢复普通文件写入
#   → 卡数硬约束:ANSWERER_GPUS 张数必须 == ANSWERER_TP×ANSWERER_DP(embedder 同理),
#     配错启动前直接炸,不会烧到一半才发现。
# ----------------------------------------------------------------------------
set -euo pipefail

slog()  { printf '\033[1;35m[serve]\033[0m %s\n' "$*"; }
swarn() { printf '\033[1;33m[serve WARN]\033[0m %s\n' "$*" >&2; }
sdie()  { printf '\033[1;31m[serve FATAL]\033[0m %s\n' "$*" >&2; exit 1; }

# —— 必填 ——
: "${ANSWERER_MODEL_PATH:?必须设 ANSWERER_MODEL_PATH = answerer/judge 的 HF 模型目录}"
: "${EMBED_MODEL_PATH:?必须设 EMBED_MODEL_PATH = embedder(qwen3-4b embedding) 目录}"

VISIBLE_VAR="CUDA_VISIBLE_DEVICES"

# —— answerer / judge(qwen3-30b-a3b:TP2 × DP3,MoE 开 EP)——
ANSWERER_SERVED_NAME="${ANSWERER_SERVED_NAME:-qwen3}"   # 必须与训练侧 ANSWERER_MODEL 一致
ANSWERER_PORT="${ANSWERER_PORT:-8300}"
ANSWERER_TP="${ANSWERER_TP:-2}"
ANSWERER_DP="${ANSWERER_DP:-3}"
ANSWERER_GPUS="${ANSWERER_GPUS:-0,1,2,3,4,5}"
ANSWERER_EP="${ANSWERER_EP:-true}"                       # MoE 专家并行;稠密模型设 false
ANSWERER_GPU_UTIL="${ANSWERER_GPU_UTIL:-0.9}"
ANSWERER_MAX_LEN="${ANSWERER_MAX_LEN:-24576}"
ANSWERER_MAX_SEQS="${ANSWERER_MAX_SEQS:-256}"
# 额外 vLLM CLI 透传(性能调优用;按空格切词,JSON 值须写成无空格形式)。例:
#   ANSWERER_EXTRA_ARGS='--compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY"} --max-num-batched-tokens 16384'
# 不设 = 不追加任何参数,行为与旧版逐字相同。
ANSWERER_EXTRA_ARGS="${ANSWERER_EXTRA_ARGS:-}"

# —— embedder(qwen3-4b:单卡单副本;ingest 期不够再 EMBED_GPUS=6,7 EMBED_DP=2)——
EMBED_PORT="${EMBED_PORT:-8001}"
EMBED_TP="${EMBED_TP:-1}"
EMBED_DP="${EMBED_DP:-1}"
EMBED_GPUS="${EMBED_GPUS:-6}"
EMBED_GPU_UTIL="${EMBED_GPU_UTIL:-0.9}"
# embedder 对外 model 名:mem0 按这个名字发 /v1/embeddings 请求,必须与训练侧
# embedder.config.model 一致(否则 vLLM model-not-found、请求被拒、无调用日志)。
# 不设 --served-model-name 时 vLLM 默认用 --model 的完整路径当名字,几乎必对不上。
EMBED_SERVED_NAME="${EMBED_SERVED_NAME:-qwen3-embedding}"
# embedder 侧的同款透传口(见 ANSWERER_EXTRA_ARGS)。
EMBED_EXTRA_ARGS="${EMBED_EXTRA_ARGS:-}"

# —— qdrant(可选)——
QDRANT_BIN="${QDRANT_BIN:-}"
QDRANT_PORT="${QDRANT_PORT:-6333}"
QDRANT_STORAGE="${QDRANT_STORAGE:-/cache/qdrant_storage}"

# —— 通用 ——
BIND_HOST="${BIND_HOST:-0.0.0.0}"
LOG_DIR="${LOG_DIR:-outputs/serve/$(date +%Y%m%d-%H%M)}"
HEALTH_TRIES="${HEALTH_TRIES:-360}"          # ×5s ≈ 30min(大模型加载 + TP 初始化留足)
SERVICE_LOG_BOUNDED="${SERVICE_LOG_BOUNDED:-1}"
SERVICE_LOG_MAX_LINES="${SERVICE_LOG_MAX_LINES:-1000}"
SERVICE_LOG_MAX_BYTES="${SERVICE_LOG_MAX_BYTES:-67108864}"  # 64 MiB
SERVICE_LOG_FLUSH_INTERVAL="${SERVICE_LOG_FLUSH_INTERVAL:-1}"

# —— airgapped 模型解析(serve 不 source lib_grpo.sh,自带一份)——
# 无出口网:不设这些,vLLM 起模型时 huggingface_hub/transformers 会去联网检查 → hang。
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export FASTEMBED_CACHE_PATH="${FASTEMBED_CACHE_PATH:-${HOME_PATH:-${HOME}}/model_zoom/hf_cache}"

mkdir -p "${LOG_DIR}"
SERVE_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BOUNDED_LOG_WRITER="${SERVE_SCRIPT_DIR}/bounded_log.py"
[[ "${SERVICE_LOG_BOUNDED}" == "0" || -f "${BOUNDED_LOG_WRITER}" ]] \
    || sdie "bounded log writer 不存在: ${BOUNDED_LOG_WRITER}"

# 用进程替换做日志中介,外层 $! 仍是服务 PID,不影响下方存活监控。
# bounded writer 会原子替换目标文件,实时观察时用 `tail -F`,不要用 `tail -f`。
service_log_sink() {
    local path="$1"
    if [[ "${SERVICE_LOG_BOUNDED}" == "0" ]]; then
        cat > "${path}"
    else
        python "${BOUNDED_LOG_WRITER}" \
            --path "${path}" \
            --max-lines "${SERVICE_LOG_MAX_LINES}" \
            --max-bytes "${SERVICE_LOG_MAX_BYTES}" \
            --flush-interval "${SERVICE_LOG_FLUSH_INTERVAL}"
    fi
}

PIDS=()
cleanup() {
    swarn "退出,清理服务子进程 ..."
    local p
    for p in "${PIDS[@]:-}"; do [[ -n "${p}" ]] && kill "${p}" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

wait_http() {
    local url="$1" name="$2" i
    for ((i=1;i<=HEALTH_TRIES;i++)); do
        if curl -sf "${url}" >/dev/null 2>&1; then slog "✅ ${name} 健康 (${url})"; return 0; fi
        (( i % 12 == 0 )) && slog "[$i/${HEALTH_TRIES}] 等待 ${name} 就绪 ..."
        sleep 5
    done
    sdie "${name} 健康检查超时(${HEALTH_TRIES}×5s): ${url} —— 见 ${LOG_DIR}/"
}

# 卡数硬约束:CSV 卡列表的张数必须 == TP×DP,否则 vLLM 会以晦涩报错崩在初始化。
# (数 GPU 卡数,校验逻辑不变)
check_gpus() {
    local name="$1" csv="$2" tp="$3" dp="$4"
    local n; n=$(awk -F, '{print NF}' <<<"${csv}")
    local need=$(( tp * dp ))
    (( n == need )) || sdie "${name}: 卡张数(${csv}=${n}) != TP×DP(${tp}×${dp}=${need})。改 ${name^^}_GPUS/TP/DP 使之相等。"
    slog "${name} 卡校验: ${n} 张 = TP${tp}×DP${dp}  (${csv})"
}
check_gpus answerer "${ANSWERER_GPUS}" "${ANSWERER_TP}" "${ANSWERER_DP}"
check_gpus embed    "${EMBED_GPUS}"    "${EMBED_TP}"    "${EMBED_DP}"

# ── 1) qdrant ────────────────────────────────────────────────────────────────
if [[ -n "${QDRANT_BIN}" ]]; then
    [[ -x "${QDRANT_BIN}" ]] || sdie "QDRANT_BIN 不可执行: ${QDRANT_BIN}"
    mkdir -p "${QDRANT_STORAGE}"
    slog "起 qdrant: ${QDRANT_BIN} (:${QDRANT_PORT}, storage=${QDRANT_STORAGE})"
    QDRANT__SERVICE__HTTP_PORT="${QDRANT_PORT}" \
    QDRANT__STORAGE__STORAGE_PATH="${QDRANT_STORAGE}" \
        "${QDRANT_BIN}" > >(service_log_sink "${LOG_DIR}/qdrant.log") 2>&1 &
    PIDS+=("$!")
else
    swarn "未设 QDRANT_BIN → 跳过起 qdrant(假设已在别处运行,或用 file-backed vector store)"
fi

# ── 2) embedder vLLM ─────────────────────────────────────────────────────────
# DP/EP flag 仅在 >1 / 开启时追加:老版本 vLLM 无这些 flag,不传就不碰。
EMBED_DP_FLAG=(); (( EMBED_DP > 1 )) && EMBED_DP_FLAG=(--data-parallel-size "${EMBED_DP}")
EMBED_EXTRA=(); [[ -n "${EMBED_EXTRA_ARGS}" ]] && read -r -a EMBED_EXTRA <<<"${EMBED_EXTRA_ARGS}"
slog "起 embedder vLLM: ${EMBED_MODEL_PATH} (:${EMBED_PORT}, TP${EMBED_TP}×DP${EMBED_DP}, ${EMBED_GPUS})"
env "${VISIBLE_VAR}=${EMBED_GPUS}" python -m vllm.entrypoints.openai.api_server \
    --model "${EMBED_MODEL_PATH}" \
    --served-model-name "${EMBED_SERVED_NAME}" \
    --host "${BIND_HOST}" --port "${EMBED_PORT}" \
    --tensor-parallel-size "${EMBED_TP}" \
    "${EMBED_DP_FLAG[@]}" \
    --gpu-memory-utilization "${EMBED_GPU_UTIL}" \
    "${EMBED_EXTRA[@]}" \
    > >(service_log_sink "${LOG_DIR}/embedder.log") 2>&1 &
PIDS+=("$!")

# ── 3) answerer / judge vLLM ─────────────────────────────────────────────────
ANSWERER_DP_FLAG=(); (( ANSWERER_DP > 1 )) && ANSWERER_DP_FLAG=(--data-parallel-size "${ANSWERER_DP}")
ANSWERER_EP_FLAG=(); [[ "${ANSWERER_EP}" == "true" ]] && ANSWERER_EP_FLAG=(--enable-expert-parallel)
ANSWERER_EXTRA=(); [[ -n "${ANSWERER_EXTRA_ARGS}" ]] && read -r -a ANSWERER_EXTRA <<<"${ANSWERER_EXTRA_ARGS}"
slog "起 answerer/judge vLLM: ${ANSWERER_MODEL_PATH} (:${ANSWERER_PORT}, TP${ANSWERER_TP}×DP${ANSWERER_DP}, EP=${ANSWERER_EP}, ${ANSWERER_GPUS})"
[[ -n "${ANSWERER_EXTRA_ARGS}" ]] && slog "  answerer 追加参数: ${ANSWERER_EXTRA_ARGS}"
env "${VISIBLE_VAR}=${ANSWERER_GPUS}" python -m vllm.entrypoints.openai.api_server \
    --model "${ANSWERER_MODEL_PATH}" \
    --served-model-name "${ANSWERER_SERVED_NAME}" \
    --host "${BIND_HOST}" --port "${ANSWERER_PORT}" \
    --tensor-parallel-size "${ANSWERER_TP}" \
    "${ANSWERER_DP_FLAG[@]}" \
    "${ANSWERER_EP_FLAG[@]}" \
    --gpu-memory-utilization "${ANSWERER_GPU_UTIL}" \
    --max-model-len "${ANSWERER_MAX_LEN}" \
    --max-num-seqs "${ANSWERER_MAX_SEQS}" \
    "${ANSWERER_EXTRA[@]}" \
    > >(service_log_sink "${LOG_DIR}/answerer.log") 2>&1 &
PIDS+=("$!")

# ── 健康检查(全部本机 127.0.0.1;训练节点通过节点 DNS 访问)──────────────────
[[ -n "${QDRANT_BIN}" ]] && wait_http "http://127.0.0.1:${QDRANT_PORT}/collections" "qdrant"
wait_http "http://127.0.0.1:${EMBED_PORT}/v1/models"    "embedder"
wait_http "http://127.0.0.1:${ANSWERER_PORT}/v1/models" "answerer/judge"

slog "════════════ 冻结服务全部就绪 ════════════"
slog "  answerer/judge : :${ANSWERER_PORT}/v1  (name=${ANSWERER_SERVED_NAME}, TP${ANSWERER_TP}×DP${ANSWERER_DP}, EP=${ANSWERER_EP})"
slog "  embedder       : :${EMBED_PORT}/v1  (name=${EMBED_SERVED_NAME}, TP${EMBED_TP}×DP${EMBED_DP})"
[[ -n "${QDRANT_BIN}" ]] && slog "  qdrant         : :${QDRANT_PORT}"
if [[ "${SERVICE_LOG_BOUNDED}" == "0" ]]; then
    slog "  日志           : ${LOG_DIR}/{answerer,embedder,qdrant}.log (不限大小)"
else
    slog "  日志           : ${LOG_DIR}/{answerer,embedder,qdrant}.log (最近 ${SERVICE_LOG_MAX_LINES} 行, 最大 ${SERVICE_LOG_MAX_BYTES} bytes)"
fi
slog "前台阻塞中 —— 任一服务进程退出即回收整个脚本"

# 轮询 PID 存活(比 `wait -n` 可移植:bash<4.3 无 wait -n)。任一服务死 → 退出让平台重拉。
while :; do
    for p in "${PIDS[@]}"; do
        if ! kill -0 "${p}" 2>/dev/null; then
            sdie "服务进程 pid=${p} 已退出(见 ${LOG_DIR}/*.log) —— 触发脚本退出"
        fi
    done
    sleep 10
done
