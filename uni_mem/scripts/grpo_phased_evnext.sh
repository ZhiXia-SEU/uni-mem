#!/usr/bin/env bash
# ============================================================================
# grpo_phased_evnext.sh —— 分阶段 GRPO 训练(交替 ingest / query),ingest 阶段用
# "证据 id 索引"打分(而非问题文本语义检索) —— 隔离版,与原 grpo_phased_next 并存
# ============================================================================
#
# 与本栈 stock phased 入口(train_phased.py)的唯一区别:ingest(stage A)的
# fixed-query 打分,从
# "拿问题原文做 memory.search" 改成 "拿问题的证据 id → 倒排索引(chunk_lineage)
# → 取相关记忆 → answerer 作答 → judge 打分(答对1/答错0)"。
#
# 隔离原理:
#   1) ENTRY_MODULE 指向 uni_mem.entry.train_phased_evnext —— 它复用
#      train_phased.run_training_phased,仅把 env_class 换成 PhasedEvIndexEnv;
#   2) train_phased.py / phased_memory_env.py / phased_workflow.py 一个字节未改;
#   3) 回退:直接跑 uni_mem.entry.train_phased 即回 stock 行为。
#
# ── 用法(与原 phased 几乎一致,只换脚本名)────────────────────────────────────
#   SERVE_HOST=... BASE_MODEL=... USE_JUDGE_OUTCOME=1 TRAIN_BATCH=4 ROLLOUT_N=8 \
#   ALT_INGEST_STEPS=1 ALT_QUERY_STEPS=1 EXPERIMENT_NAME=e31_evindex_1_1 \
#   COLLECTION_SUFFIX=e31_ev bash uni_mem/scripts/grpo_phased_evnext.sh <其余 override...>
#
# 注:与 phased 相同,要求 rllm.credit.commit_mode=per_event_judge +
#     use_judge_outcome=true;后者由 USE_JUDGE_OUTCOME=1 传入,前者本脚本已钉。
# ----------------------------------------------------------------------------
set -euo pipefail

: "${BASE_MODEL:?必须设 BASE_MODEL = policy HF 模型目录}"
: "${SERVE_HOST:?必须设 SERVE_HOST = 服务节点内网 IP}"

_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── 切到 evindex 入口(lib 的入口行读这个;默认仍是旧入口 → 不影响原命令)——
export ENTRY_MODULE="${ENTRY_MODULE:-uni_mem.entry.train_phased_evnext}"

# ── phased 旋钮默认值(与原脚本一致)——
REPORT_AGENTIC_QUERY="${REPORT_AGENTIC_QUERY:-false}"
ALT_INGEST_STEPS="${ALT_INGEST_STEPS:-1}"
ALT_QUERY_STEPS="${ALT_QUERY_STEPS:-1}"
POOL_PREFIX="${POOL_PREFIX:-pool}"

# phased override 前置,"$@" 后置 → 调用方仍可逐次覆盖(与原脚本一致)。
QUERY_REANSER_GATE="${QUERY_REANSER_GATE:-true}"   # 可关:设为 false 则 query 走旧分档
QUERY_REANSWER_GATE="${QUERY_REANSWER_GATE:-${QUERY_REANSER_GATE:-true}}"
# update 覆写会让"曾经写对的记忆"从证据索引召回里消失(倒排取回的永远是最新文本)。
# 开启后,update_memory 把被覆盖的旧版本留在记忆自己的 payload metadata 上,stage A
# 证据索引打分与 stage B 重答都会把旧版本一并交给 answerer。默认关 → 行为与改前一致。
REANSWER_INCLUDE_SUPERSEDED="${REANSWER_INCLUDE_SUPERSEDED:-false}"
SUPERSEDED_KEEP_N="${SUPERSEDED_KEEP_N:-2}"
PHASED_OVERRIDES=(
  "+rllm.phased.report_agentic_query=${REPORT_AGENTIC_QUERY}"
  "+rllm.phased.alt_ingest_steps=${ALT_INGEST_STEPS}"
  "+rllm.phased.alt_query_steps=${ALT_QUERY_STEPS}"
  "+rllm.phased.pool_run_id_prefix=${POOL_PREFIX}"
  "rllm.credit.commit_mode=per_event_judge"
  "rllm.credit.query_reanswer_gate=${QUERY_REANSWER_GATE}"
  "rllm.credit.reanswer_localize=false"
  "rllm.credit.reanswer_include_superseded=${REANSWER_INCLUDE_SUPERSEDED}"
  "rllm.credit.superseded_keep_n=${SUPERSEDED_KEEP_N}"
)

echo "[grpo_phased_evnext] entry=${ENTRY_MODULE} ratio=${ALT_INGEST_STEPS}:${ALT_QUERY_STEPS} report_agentic_query=${REPORT_AGENTIC_QUERY} pool_prefix=${POOL_PREFIX} query_reanswer_gate=${QUERY_REANSWER_GATE} include_superseded=${REANSWER_INCLUDE_SUPERSEDED} keep_n=${SUPERSEDED_KEEP_N}"

# 复用 solo 拓扑封装(命令 / banner / console.log 与 phased 一致)。
exec bash "${_HERE}/grpo_solo_next.sh" "${PHASED_OVERRIDES[@]}" "$@"
