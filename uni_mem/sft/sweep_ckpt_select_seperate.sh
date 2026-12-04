#!/usr/bin/env bash
# ============================================================================
# SPLIT-ENV VARIANT of sweep_ckpt_select.sh — identical logic, ONE difference:
# the vLLM server child is launched through a DIFFERENT interpreter, so this
# shell never has to activate the serving environment.
#
# WHY THIS EXISTS
#   On this box the two halves of a sweep need mutually exclusive envs:
#     * serving vLLM  → the uv venv  (source .../uv_venvs/rl4memory/bin/activate);
#                       the conda env's vLLM cannot start.
#     * everything else (preflight / verl.model_merger / entropy_probe /
#                       run_eval / toolformat_rate / aggregate_pass_at_k)
#                     → conda env `rllm`, because the preflight imports
#                       rllm.engine.OpenAIEngine and the merger imports verl.
#   `conda activate` and `source activate` only rewrite PATH/CONDA_PREFIX/
#   VIRTUAL_ENV, so activating both in one shell is impossible by construction
#   (PATH is single-valued — the second activate silently evicts the first).
#   But an interpreter can be called by ABSOLUTE PATH with no activation at all:
#   a venv's `python` finds its own site-packages from its own location and does
#   not read VIRTUAL_ENV. So: keep this shell in conda `rllm` and let ONLY the
#   vLLM child step out of it via "${SERVE_PYTHON}". No dual activation, no
#   second terminal, and bare `python` below stays unambiguously the conda one.
#
# THE ENV SCRUB (do not remove — this is the part that bites)
#   The child inherits this shell's environment by default, which means the uv
#   venv's vLLM would see conda's PYTHONPATH/CONDA_PREFIX and resolve imports
#   and shared libs against BOTH envs. The failure mode is a torch/CUDA version
#   mismatch or a half-imported module whose traceback points somewhere
#   unrelated. So the spawn path strips exactly the four vars that pin an env:
#   PYTHONPATH / VIRTUAL_ENV / CONDA_PREFIX / CONDA_DEFAULT_ENV, and gives PATH
#   a clean value. Everything else is deliberately PASSED THROUGH —
#   OPENAI_* + EMBEDDING_* (the relays), CUDA_VISIBLE_DEVICES/${VISIBLE_VAR},
#   HF_*, RAY_*, VLLM_* ... which is why this is `env -u <list>` and not
#   `env -i` (a full clean would wash out the API keys and relay addresses).
#
# SERVE_MODE=spawn|attach  (default spawn)
#   spawn  — one fresh vLLM per checkpoint, killed after its K evals. Exactly
#            the upstream behavior. Self-contained.
#   attach — first probe ${SERVE_PORT}/v1/models; if a server is already there,
#            reuse it and never start or kill anything. Lets a long-lived
#            server (started by hand in another tmux pane / by an earlier run)
#            be shared across the whole sweep, saving one model load per
#            checkpoint. CAVEAT: a reused server's MAX_MODEL_LEN / TP / DP /
#            --served-model-name may differ from this script's table header, and
#            the table would then record one configuration while the numbers came
#            from another. Verify the server's flags match before trusting a row.
#
# UPSTREAM DRIFT GUARD
#   This file is a byte copy of sweep_ckpt_select.sh except for this header, the
#   SERVE_* knobs, and the launch/teardown of the server child. UPSTREAM_SHA256
#   below is the hash of the file as copied; on each run the script re-hashes it
#   and WARNS (never fails) if upstream has moved on, i.e. if this copy is
#   stale. To resync: re-copy and re-apply the three edits — do NOT hand-merge.
#
#   to resync: cp sweep_ckpt_select.sh sweep_ckpt_select_seperate.sh, then
#              re-apply: this header / SERVE_* block / _serve_up+_serve_down.
# ============================================================================
# RL-readiness checkpoint sweep — copy of sweep_jscore.sh, re-aimed at the
# SFT-checkpoint-selection brief. Instead of picking the highest greedy J-score
# (which the brief warns systematically selects the WORST RL init — rank
# inversion), this scores every checkpoint on EXPLORATION metrics under the RL
# sampling temperature (T=1.0), and leaves the pick to a documented multi-signal
# rule (it does NOT auto-pick a single best).
#
# Per checkpoint (one vLLM serve, reused for all probes):
#   1. entropy_probe.py  → mean token entropy @ T=1.0 (higher = more headroom)
#   2. run_eval × K (T=1.0, --dump-trajectories) → K records.json
#   3. toolformat_rate.py (GATE) ← run0's trajectory dump: step-level toolformat%,
#        + finish-bundled + block-level parse-fail diagnostics
#   4. aggregate_pass_at_k.py ← the K records.json → pass@1 / pass@K / gap
#
# Output table columns:
#   checkpoint | toolformat% | pass@1 | pass@K | gap | mean_entropy | finish_bundled
# (val-loss flare-up is a SEPARATE signal from the SFT trainer's swanlog, not
#  computable here — read it from `swanlab watch` and cross-reference by step.)
#
# Selection rule (printed at the end, applied by a human — see brief §5):
#   gate: drop toolformat% < ~95% (RL can't earn reward through malformed calls)
#   rank survivors by HIGH mean_entropy + LARGE gap / high pass@K (NOT pass@1)
#   tie-break: prefer the earlier (under-trained, ~1-2 epoch) checkpoint whose
#   val-loss hasn't flared up. Keep ALL intermediate ckpts for comparison.
#
# This file touches ZERO existing code: it only CALLS run_eval + the three new
# sft/*.py aggregators. Shadow bug from sweep_jscore.sh (search 20/50) is fixed
# to v2_2's 10/20 here.
#
# Required env:
#   RUN_DIR       outputs/sft/<experiment_name>       (holds global_step_*/)
#   TOKENIZER     /path/to/Qwen3-4B-Instruct-2507     (--tokenizer-path)
#   VAL_PARQUET   outputs/sft/sft_r02_val.parquet     (entropy probe prompts)
# Optional env:
#   INCLUDE_BASE=1  BASE_MODEL=$TOKENIZER             (pre-SFT floor reference)
#   K=8                                               (pass@K samples per ckpt; COST = K× full eval)
#   TEMPERATURE=1.0                                   (RL sampling temperature)
#   ENTROPY_PROMPTS=64  ENTROPY_MAX_TOKENS=128  ENTROPY_TOPLOGPROBS=20
#   VLLM_PORT=9001  VLLM_MODEL=qwen3-4b  GPUS=0,1,2,3  MAX_MODEL_LEN=136000
#   TP=1  DP=1  PARALLEL=10  VLLM_WAIT_TRIES=90        (vLLM tensor/data parallel;
#                                                       PARALLEL=n_parallel_agents; LoCoMo test=10 tasks so >10 wasted)
#   STEPS="100 200" or "global_step_100,..."           (subset of checkpoints; empty=all)
#   TAG=g1                                             (writes sweep_ckpt_select_g1.md; to split across parallel
#                                                       tmux terminals give each a DISJOINT STEPS + own VLLM_PORT + own TAG)
#   HARNESS_VERSION=v4_3  MEM0_CONFIG=configs/mem0.yaml  EXCLUDE_CATEGORIES=5
#   HARNESS_VERSION=v4_3 JUDGE_MODE=mem0_base          (explicit equivalent)
#   JUDGE_MODE=with_evidence                          (base / with_evidence / mem0_base)
#   JUDGE_MODEL=gpt-4o-2024-05-13  JUDGE_CONCURRENCY=16   (external answerer + judge use OPENAI_* env)
#   ANSWERER_MODEL=gpt-4o-2024-05-13                      (external answerer; bare "gpt-4o" alias 503s on this relay)
#
# Split-env knobs (this variant only — see the big header above):
#   SERVE_PYTHON=/home/ma-user/work/xzq/local_envs/uv_venvs/rl4memory/bin/python
#                                                         (interpreter that starts vLLM; MUST be the uv venv)
#   SERVE_MODE=spawn|attach                               (spawn: fresh server per ckpt, upstream behavior.
#                                                          attach: reuse a server already listening on
#                                                          VLLM_PORT — verify its flags match this table!)
#   SERVE_ENV_SCRUB=1                                     (strip PYTHONPATH/VIRTUAL_ENV/CONDA_PREFIX from the
#                                                          vLLM child; 0 only for debugging env bleed)
#
# Prereq: OPENAI_API_KEY/OPENAI_BASE_URL (answerer+judge) + EMBEDDING_* (mem0),
#         qdrant up. Same infra as run_eval. Merges FSDP shards on demand.
#         THIS SHELL must already be in conda `rllm` (verified below).

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd)"
export PYTHONPATH="${PYTHONPATH:-}:${REPO_ROOT}"
cd "${REPO_ROOT}"

# --- upstream drift guard (warn only — must never block a running sweep) ------
# Hash of sweep_ckpt_select.sh at the moment this variant was copied. A mismatch
# means upstream has changed since; this copy is stale, not broken.
UPSTREAM_SH="$(dirname "${BASH_SOURCE[0]}")/sweep_ckpt_select.sh"
UPSTREAM_SHA256="30945cbddbda7982"
if [[ -f "${UPSTREAM_SH}" ]]; then
    if command -v sha256sum >/dev/null 2>&1; then
        _up_now="$(sha256sum "${UPSTREAM_SH}" | cut -c1-16)"
    else
        _up_now="$(shasum -a 256 "${UPSTREAM_SH}" | cut -c1-16)"
    fi
    if [[ "${_up_now}" != "${UPSTREAM_SHA256}" ]]; then
        echo "[sweep] WARN: ${UPSTREAM_SH} changed since this variant was copied" >&2
        echo "[sweep]       (recorded ${UPSTREAM_SHA256}, now ${_up_now})." >&2
        echo "[sweep]       This copy may be missing upstream fixes; re-sync per the header." >&2
    fi
fi

# --- split-env: which interpreter serves, and how -----------------------------
# Absolute path on purpose: no activation needed, and the ambient conda `rllm`
# env (which the rest of this script needs) stays untouched. See the header.
SERVE_PYTHON="${SERVE_PYTHON:-/home/ma-user/work/xzq/local_envs/uv_venvs/rl4memory/bin/python}"
SERVE_MODE="${SERVE_MODE:-spawn}"
SERVE_ENV_SCRUB="${SERVE_ENV_SCRUB:-1}"
case "${SERVE_MODE}" in
    spawn|attach) ;;
    *) echo "[sweep] invalid SERVE_MODE='${SERVE_MODE}': expected spawn/attach" >&2; exit 1 ;;
esac
if [[ ! -x "${SERVE_PYTHON}" ]]; then
    echo "[sweep] FATAL: SERVE_PYTHON not executable: ${SERVE_PYTHON}" >&2
    echo "[sweep]        vLLM must start from the uv venv, not the conda env." >&2
    exit 1
fi

: "${RUN_DIR:?set RUN_DIR=outputs/sft/<experiment_name>}"
: "${TOKENIZER:?set TOKENIZER=/path/to/Qwen3-4B-Instruct-2507}"
: "${VAL_PARQUET:?set VAL_PARQUET=outputs/sft/<val>.parquet (entropy probe prompts)}"
INCLUDE_BASE="${INCLUDE_BASE:-1}"
BASE_MODEL="${BASE_MODEL:-$TOKENIZER}"
K="${K:-8}"
TEMPERATURE="${TEMPERATURE:-1.0}"
ENTROPY_PROMPTS="${ENTROPY_PROMPTS:-64}"
ENTROPY_MAX_TOKENS="${ENTROPY_MAX_TOKENS:-128}"
ENTROPY_TOPLOGPROBS="${ENTROPY_TOPLOGPROBS:-20}"
# Serve port. NOTE: capture the value then `unset VLLM_PORT` — VLLM_PORT is a
# RESERVED vLLM env var used as the BASE for its internal (ZMQ / DP-coordinator /
# engine-core) ports. Invoking as `VLLM_PORT=9001 bash sweep.sh` exports it into
# the vLLM child, which then probes internal ports starting at 9001, collides
# with --port 9001, and loops "Port 9001 is already in use, trying port 9002"
# forever (worse under DP>1, where several internal services each re-probe from
# the same base). A bare foreground launch has no VLLM_PORT set, so it works —
# hence unset it here and pass the value only via --port. User interface is
# unchanged (still `VLLM_PORT=9001`).
SERVE_PORT="${VLLM_PORT:-9001}"
unset VLLM_PORT
VLLM_MODEL="${VLLM_MODEL:-qwen3-4b}"
GPUS="${GPUS:-0,1,2,3}"
VISIBLE_VAR="CUDA_VISIBLE_DEVICES"
# vLLM parallelism. TP=tensor-parallel (split one model across cards), DP=data-
# parallel (independent replicas, round-robined by the server). DP defaults to 1
# (single card, backward-compatible with the pre-knob behavior); raise it to fill
# the cards in GPUS. TP*DP must not exceed the card count in GPUS (warn only;
# under-using cards, e.g. default DP=1 on a 4-card GPUS, is a valid choice).
TP="${TP:-1}"
DP="${DP:-1}"
_NGPUS="$(awk -F, '{print NF}' <<< "${GPUS}")"
if [[ $(( TP * DP )) -gt "${_NGPUS}" ]]; then
    echo "[sweep] WARN: TP*DP=$(( TP * DP )) > ${_NGPUS} cards in GPUS=${GPUS}; vLLM won't have enough cards for all replicas" >&2
fi
# n_parallel_agents for run_eval (concurrent conversations). LoCoMo test has 10
# tasks, so >10 is wasted. Was hardcoded 2.
PARALLEL="${PARALLEL:-10}"
# Subset of checkpoints to sweep (bare step number or global_step_* name, comma/
# space separated). Empty = all global_step_* under RUN_DIR. Give parallel tmux
# terminals DISJOINT subsets so their per-checkpoint out_dirs never collide.
STEPS="${STEPS:-}"
# Output-md suffix so parallel terminals don't clobber one shared file. Empty =
# plain sweep_ckpt_select.md; TAG=g1 -> sweep_ckpt_select_g1.md.
TAG="${TAG:-}"
# vLLM health-check attempts (×5s). DP cold-start spins up multiple replicas and
# is slower than a single one, so this is looser than the old fixed 60.
VLLM_WAIT_TRIES="${VLLM_WAIT_TRIES:-90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-136000}"
HARNESS_VERSION="${HARNESS_VERSION:-v4_3}"
MEM0_CONFIG="${MEM0_CONFIG:-configs/mem0.yaml}"
EXCLUDE_CATEGORIES="${EXCLUDE_CATEGORIES:-5}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4o-2024-05-13}"
JUDGE_MODE="${JUDGE_MODE:-with_evidence}"
case "${JUDGE_MODE}" in
    base|with_evidence|mem0_base) ;;
    *) echo "[sweep] invalid JUDGE_MODE='${JUDGE_MODE}': expected base/with_evidence/mem0_base" >&2; exit 1 ;;
esac
# external answerer model. MUST be a concrete version the relay can route — a
# bare "gpt-4o" alias gets resolved to gpt-4o-2024-08-06, which has no channel
# under group default (503 model_not_found). Default to the same pinned version
# as the judge so both sides use a model the relay actually serves.
ANSWERER_MODEL="${ANSWERER_MODEL:-gpt-4o-2024-05-13}"
JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-16}"   # judge calls run concurrently; raise if the OPENAI_* relay
                                              # tolerates it, lower if you hit 429 rate-limits.

# Keep the run_eval invocation aligned with the ordinary v4_3 evaluation command.
# TEMPERATURE intentionally remains 1.0 for sweep pass@K exploration.
MAX_TASKS="${MAX_TASKS:-10}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-128000}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-4096}"
MAX_EVENT_STEPS="${MAX_EVENT_STEPS:-24}"
AGENTIC_SEARCH_LIMIT="${AGENTIC_SEARCH_LIMIT:-10}"
AGENTIC_QUERY_SEARCH_LIMIT="${AGENTIC_QUERY_SEARCH_LIMIT:-20}"
SEARCH_LIMIT_MODE="${SEARCH_LIMIT_MODE:-floor}"
MAX_SEARCHES_PER_EVENT="${MAX_SEARCHES_PER_EVENT:-8}"
RECENT_DIALOGUE="${RECENT_DIALOGUE:-window}"
RECENT_DIALOGUE_K="${RECENT_DIALOGUE_K:-10}"
INGESTION_CHUNK_SIZE="${INGESTION_CHUNK_SIZE:-2}"
MAX_STEPS="${MAX_STEPS:-300000}"
MEM0_ALIGNED_TOP_K="${MEM0_ALIGNED_TOP_K:-50}"
EMBEDDER_MODEL="${EMBEDDER_MODEL:-qwen3-embedding}"
EMBEDDER_DIMS="${EMBEDDER_DIMS:-2560}"
COLLECTION_NAME="${COLLECTION_NAME:-tmp2_d0041}"

case "${SEARCH_LIMIT_MODE}" in
    floor|cap_only) ;;
    *) echo "[sweep] invalid SEARCH_LIMIT_MODE='${SEARCH_LIMIT_MODE}': expected floor/cap_only" >&2; exit 1 ;;
esac
case "${RECENT_DIALOGUE}" in
    off|window|tool) ;;
    *) echo "[sweep] invalid RECENT_DIALOGUE='${RECENT_DIALOGUE}': expected off/window/tool" >&2; exit 1 ;;
esac

# --- env split banner + assertions --------------------------------------------
# The conda env is the one this shell must already be in; the uv venv is only
# ever reached through SERVE_PYTHON. Print both so a mismatched run is obvious in
# the scrollback rather than only in a stack trace halfway through.
_CONDA_NOW="${CONDA_DEFAULT_ENV:-<no conda env active>}"
echo "[sweep] shell env  : ${_CONDA_NOW}   (this script's preflight/merger/run_eval/aggregators run here)"
echo "[sweep] serve env  : ${SERVE_PYTHON}   (mode=${SERVE_MODE} scrub=${SERVE_ENV_SCRUB}; vLLM child only)"
if [[ "${_CONDA_NOW}" == "<no conda env active>" ]]; then
    echo "[sweep] WARN: no conda env active — bare \`python\` below is whatever is on PATH." >&2
fi

# Check the selected harness and new rllm API before merging or serving models.
# Runs in THIS shell's env on purpose: it is the conda half, and this is the exact
# failure the split exists to keep out of the serving env (and vice versa).
python - "${HARNESS_VERSION}" <<'PY'
import sys
from uni_mem.harness import registry
registry.get_spec(sys.argv[1])
try:
    from rllm.engine import OpenAIEngine
    from rllm.engine.unified_workflow_engine import UnifiedWorkflowEngine
except ImportError as exc:
    raise SystemExit(
        "[sweep] uni_mem requires an rllm environment with OpenAIEngine "
        "and UnifiedWorkflowEngine; activate a compatible environment. " + str(exc)
    ) from exc
PY
echo "[sweep] eval_entry=uni_mem.eval.run_eval harness=${HARNESS_VERSION} judge_mode=${JUDGE_MODE} judge_model=${JUDGE_MODEL}"

SWEEP_OUT="${RUN_DIR%/}/sweep_ckpt_select_seperate${TAG:+_${TAG}}.md"
mkdir -p "$(dirname "${SWEEP_OUT}")"

# Read one scalar field out of a tool's --json stdout (written to a temp file).
json_field() { python -c "import json,sys;v=json.load(open(sys.argv[1])).get(sys.argv[2]);print('' if v is None else v)" "$1" "$2"; }
fmt() { python -c "import sys;x=sys.argv[1];print(f'{float(x):.4f}' if x not in ('','None') else 'NA')" "$1"; }

# --- minimal vLLM cleanup on Ctrl+C / exit ------------------------------------
# Deliberately minimal (the earlier setsid / process-group / process-tree variants
# were removed — setsid broke the DP port handshake, and neither is needed once
# VLLM_PORT no longer leaks into the child). vLLM runs as a plain background job
# in this script's own process group; on INT/TERM/EXIT we just SIGTERM the
# recorded api_server pid. NOTE: this does NOT chase DP worker children — under
# DP>1 an interrupt may still leave workers to reap by hand (ps + kill). That is
# an accepted trade-off for a launch that starts cleanly; it is not the cause of
# the port loop.
CURRENT_VLLM_PID=""
# Set when SERVE_MODE=attach reuses a server this script did NOT start. The pid
# stays empty in that case, so _cleanup_vllm is a no-op and we never kill someone
# else's server on exit.
_cleanup_vllm() {
    [[ -n "${CURRENT_VLLM_PID}" ]] && kill "${CURRENT_VLLM_PID}" 2>/dev/null || true
    CURRENT_VLLM_PID=""
}
trap '_cleanup_vllm; exit 130' INT TERM
trap _cleanup_vllm EXIT

# --- vLLM child: split-env launch / teardown ----------------------------------
# Returns 0 if a server is reachable on SERVE_PORT afterwards, 1 otherwise.
# Health probe is shared by spawn (poll until it answers) and attach (probe once).
_serve_healthy() {
    curl -sf "http://localhost:${SERVE_PORT}/v1/models" >/dev/null 2>&1
}

# Start vLLM through "${SERVE_PYTHON}" (the uv venv), scrubbing the vars that
# would otherwise bleed this shell's conda env into the child. See the header.
_serve_up() {
    local model_dir="$1" log_file="$2"
    local -a launcher=(env)
    if [[ "${SERVE_ENV_SCRUB}" == "1" ]]; then
        launcher+=(-u PYTHONPATH -u VIRTUAL_ENV -u CONDA_PREFIX -u CONDA_DEFAULT_ENV)
        # A clean PATH: system dirs + the interpreter's own bin. Without this the
        # child would search conda's bin first and can pick up conda's helpers.
        launcher+=("PATH=/usr/local/bin:/usr/bin:/bin:$(dirname "${SERVE_PYTHON}")")
    fi
    launcher+=("${VISIBLE_VAR}=${GPUS}")
    "${launcher[@]}" "${SERVE_PYTHON}" -m vllm.entrypoints.openai.api_server \
        --model "${model_dir}" --served-model-name "${VLLM_MODEL}" \
        --port "${SERVE_PORT}" --max-model-len "${MAX_MODEL_LEN}" \
        --dtype bfloat16 --gpu-memory-utilization 0.85 \
        --tensor-parallel-size "${TP}" --data-parallel-size "${DP}" \
        --enable-prefix-caching \
        > "${log_file}" 2>&1 &
    CURRENT_VLLM_PID=$!
}

# Stop the server, but only if this script started it (attach mode leaves
# CURRENT_VLLM_PID empty, so this returns immediately).
_serve_down() {
    local pid="${CURRENT_VLLM_PID}"
    [[ -z "${pid}" ]] && return 0
    _cleanup_vllm
    wait "${pid}" 2>/dev/null || true
}

# --- FSDP shard → servable HF weights (same as sweep_jscore.sh) ---------------
resolve_hf_dir() {
    local step_dir="$1"
    local merged="${step_dir}/merged_hf"
    if [[ -f "${merged}/config.json" ]] && ls "${merged}"/*.safetensors >/dev/null 2>&1; then
        echo "${merged}"; return 0
    fi
    if ! ls "${step_dir}"/model_world_size_*_rank_*.pt >/dev/null 2>&1; then
        echo "[sweep] no FSDP model shards under ${step_dir}; skipping" >&2; return 1
    fi
    echo "[sweep] merging sharded FSDP checkpoint → ${merged}" >&2
    python -m verl.model_merger merge --backend fsdp \
        --local_dir "${step_dir}" --target_dir "${merged}" >&2
    if [[ -f "${merged}/config.json" ]] && ls "${merged}"/*.safetensors >/dev/null 2>&1; then
        echo "${merged}"; return 0
    fi
    echo "[sweep] merge produced no weights under ${merged}; skipping" >&2; return 1
}

# --- Serve one model, run all probes, append a table row ----------------------
#
# SERVE_MODE=attach: if a server is already listening on SERVE_PORT, every
# checkpoint is evaluated against it and this function neither starts nor stops
# anything. The table then records THIS script's flags while the numbers come from
# THAT server — check they agree (see the header) or the rows are not comparable
# across runs. In attach mode the per-checkpoint --model is ignored, so the caller
# still merges shards and passes HF_DIR, but nothing new is loaded.
eval_model() {
    local label="$1" model_dir="$2" out_dir="$3"
    mkdir -p "${out_dir}"
    echo "==================== ${label} ===================="
    if [[ "${SERVE_MODE}" == "attach" ]] && _serve_healthy; then
        echo "[sweep] attach: reusing the server already on :${SERVE_PORT} for ${label}"
    else
        if [[ "${SERVE_MODE}" == "attach" ]]; then
            echo "[sweep] attach: nothing on :${SERVE_PORT} yet; starting ${model_dir}"
        fi
        echo "[sweep] serving ${model_dir} on :${SERVE_PORT} via ${SERVE_PYTHON}"
        _serve_up "${model_dir}" "${out_dir}/vllm_serve.log"
    fi

    local ok=0
    for _ in $(seq 1 "${VLLM_WAIT_TRIES}"); do
        if _serve_healthy; then ok=1; break; fi
        # Under attach the pid is empty (no child of ours), so a liveness check
        # would read as "died"; only poll the pid when we own it.
        if [[ -n "${CURRENT_VLLM_PID}" ]] && ! kill -0 "${CURRENT_VLLM_PID}" 2>/dev/null; then break; fi
        sleep 5
    done
    if [[ "${ok}" != "1" ]]; then
        echo "[sweep] vLLM failed to come up for ${label} (see ${out_dir}/vllm_serve.log)" >&2
        _serve_down
        echo "| ${label} | NA | NA | NA | NA | NA | NA | NA | (vLLM did not start) |" >> "${SWEEP_OUT}"
        return
    fi

    # (1) entropy probe (once) ------------------------------------------------
    local entropy="NA"
    set +e
    python -m uni_mem.sft.entropy_probe \
        --base-url "http://localhost:${SERVE_PORT}/v1" --model "${VLLM_MODEL}" \
        --prompts-parquet "${VAL_PARQUET}" \
        --num-prompts "${ENTROPY_PROMPTS}" --max-tokens "${ENTROPY_MAX_TOKENS}" \
        --temperature "${TEMPERATURE}" --top-logprobs "${ENTROPY_TOPLOGPROBS}" \
        --json > "${out_dir}/entropy.json" 2>"${out_dir}/entropy.err"
    set -e
    [[ -s "${out_dir}/entropy.json" ]] && entropy="$(fmt "$(json_field "${out_dir}/entropy.json" mean_entropy)")"

    # (2) run_eval × K at T=1.0 with trajectory dump --------------------------
    local records=()
    local r
    for r in $(seq 0 $((K - 1))); do
        local eval_out="${out_dir}/eval_run${r}"
        set +e
        PYTHONPATH=. python -m uni_mem.eval.run_eval \
            --dataset locomo --split test \
            --harness-version "${HARNESS_VERSION}" --tokenizer-path "${TOKENIZER}" \
            --vllm-base-url "http://localhost:${SERVE_PORT}/v1" --vllm-model "${VLLM_MODEL}" \
            --max-tasks "${MAX_TASKS}" --max-prompt-length "${MAX_PROMPT_LENGTH}" \
            --max-response-length "${MAX_RESPONSE_LENGTH}" \
            --mem0-config "${MEM0_CONFIG}" --parallel "${PARALLEL}" --external-answerer \
            --answerer-model "${ANSWERER_MODEL}" \
            --embedder-model "${EMBEDDER_MODEL}" --embedder-dims "${EMBEDDER_DIMS}" \
            --collection-name "${COLLECTION_NAME}" \
            --max-event-steps "${MAX_EVENT_STEPS}" \
            --agentic-search-limit "${AGENTIC_SEARCH_LIMIT}" \
            --agentic-query-search-limit "${AGENTIC_QUERY_SEARCH_LIMIT}" \
            --search-limit-mode "${SEARCH_LIMIT_MODE}" \
            --max-searches-per-event "${MAX_SEARCHES_PER_EVENT}" \
            --recent-dialogue "${RECENT_DIALOGUE}" \
            --ingestion-chunk-size "${INGESTION_CHUNK_SIZE}" \
            --recent-dialogue-k "${RECENT_DIALOGUE_K}" \
            --max-steps "${MAX_STEPS}" \
            --temperature "${TEMPERATURE}" --dump-trajectories \
            --mem0-aligned-pass --mem0-aligned-top-k "${MEM0_ALIGNED_TOP_K}" \
            --judge gpt-4o --judge-model "${JUDGE_MODEL}" --judge-mode "${JUDGE_MODE}" \
            --judge-concurrency "${JUDGE_CONCURRENCY}" \
            --exclude-categories "${EXCLUDE_CATEGORIES}" \
            --output-dir "${eval_out}"
        set -e
        # --mem0-aligned-pass makes run_eval write into subdirs (agentic_policy/
        # + mem0_aligned/), NOT a bare records.json. pass@k ranks the agent's OWN
        # policy retrieval, so collect agentic_policy/records.json.
        local rec_json="${eval_out}/agentic_policy/records.json"
        [[ -f "${rec_json}" ]] || rec_json="${eval_out}/records.json"  # non-aligned fallback
        [[ -f "${rec_json}" ]] && records+=("${rec_json}")
    done

    # No-op in attach mode (CURRENT_VLLM_PID empty) — the shared server stays up
    # for the next checkpoint and for whatever else is using it.
    _serve_down

    if [[ ${#records[@]} -eq 0 ]]; then
        echo "[sweep] all ${K} run_eval runs failed for ${label}" >&2
        echo "| ${label} | NA | NA | NA | NA | NA | ${entropy} | NA | (run_eval failed) |" >> "${SWEEP_OUT}"
        return
    fi

    # (3) toolformat gate (from run0's dump) ----------------------------------
    local toolfmt="NA" bundled="NA"
    if python -m uni_mem.sft.toolformat_rate "${out_dir}/eval_run0" --json > "${out_dir}/toolformat.json" 2>/dev/null; then
        toolfmt="$(fmt "$(json_field "${out_dir}/toolformat.json" toolformat_pct)")"
        bundled="$(json_field "${out_dir}/toolformat.json" finish_bundled_turns)"
    fi

    # (4) pass@K aggregation --------------------------------------------------
    local pass1="NA" passk="NA" gap="NA" meanf1="NA"
    if python -m uni_mem.sft.aggregate_pass_at_k "${records[@]}" \
        --exclude-categories "${EXCLUDE_CATEGORIES}" --json > "${out_dir}/passk.json" 2>/dev/null; then
        pass1="$(fmt "$(json_field "${out_dir}/passk.json" pass_1)")"
        passk="$(fmt "$(json_field "${out_dir}/passk.json" pass_k)")"
        gap="$(fmt "$(json_field "${out_dir}/passk.json" gap)")"
        meanf1="$(fmt "$(json_field "${out_dir}/passk.json" mean_f1)")"
    fi

    echo "[sweep] ${label}: toolfmt=${toolfmt} pass@1=${pass1} pass@${K}=${passk} gap=${gap} f1=${meanf1} H=${entropy} bundled=${bundled}"
    echo "| ${label} | ${toolfmt} | ${pass1} | ${passk} | ${gap} | ${meanf1} | ${entropy} | ${bundled} |" >> "${SWEEP_OUT}"
}

# --- table header ------------------------------------------------------------
{
    echo "# SFT checkpoint RL-readiness sweep — ${RUN_DIR}"
    echo ""
    echo "harness=${HARNESS_VERSION} T=${TEMPERATURE} K(pass@k)=${K} judge=${JUDGE_MODEL} judge_mode=${JUDGE_MODE} max_tasks=${MAX_TASKS} max_prompt=${MAX_PROMPT_LENGTH} max_event_steps=${MAX_EVENT_STEPS} search=${AGENTIC_SEARCH_LIMIT}/${AGENTIC_QUERY_SEARCH_LIMIT}/${SEARCH_LIMIT_MODE} max_searches=${MAX_SEARCHES_PER_EVENT} recent=${RECENT_DIALOGUE}/${RECENT_DIALOGUE_K} chunk=${INGESTION_CHUNK_SIZE} max_steps=${MAX_STEPS} aligned_top_k=${MEM0_ALIGNED_TOP_K} answerer=${ANSWERER_MODEL} embedder=${EMBEDDER_MODEL}/${EMBEDDER_DIMS} collection=${COLLECTION_NAME} exclude_cat=${EXCLUDE_CATEGORIES} split=test"
    echo ""
    echo "| checkpoint | toolformat%(gate) | pass@1 | pass@${K} | gap | f1 | mean_entropy | finish_bundled |"
    echo "|---|---|---|---|---|---|---|---|"
} > "${SWEEP_OUT}"

if [[ "${INCLUDE_BASE}" == "1" ]]; then
    eval_model "base(pre-SFT)" "${BASE_MODEL}" "${RUN_DIR%/}/base_pre_sft"
fi

if [[ -n "${STEPS}" ]]; then
    # Explicit subset: bare step number (100) or full name (global_step_100),
    # comma or space separated. Lets parallel terminals split the sweep by
    # DISJOINT checkpoint sets so their per-step out_dirs never collide.
    STEP_DIRS=()
    for tok in ${STEPS//,/ }; do
        case "${tok}" in
            global_step_*) name="${tok}" ;;
            *)             name="global_step_${tok}" ;;
        esac
        d="${RUN_DIR%/}/${name}"
        if [[ -d "${d}" ]]; then
            STEP_DIRS+=("${d}")
        else
            echo "[sweep] STEPS: ${d} does not exist, skipping" >&2
        fi
    done
else
    shopt -s nullglob
    STEP_DIRS=( "${RUN_DIR%/}"/global_step_* )
    shopt -u nullglob
fi
if [[ ${#STEP_DIRS[@]} -eq 0 ]]; then
    echo "[sweep] no checkpoints selected under ${RUN_DIR} (STEPS='${STEPS}')" >&2
    [[ "${INCLUDE_BASE}" != "1" ]] && exit 1
fi

for step_dir in "${STEP_DIRS[@]}"; do
    step_name="$(basename "${step_dir}")"
    if ! HF_DIR="$(resolve_hf_dir "${step_dir}")"; then
        echo "==================== ${step_name} ===================="
        echo "| ${step_name} | NA | NA | NA | NA | NA | NA | NA | (no servable weights) |" >> "${SWEEP_OUT}"
        continue
    fi
    eval_model "${step_name}" "${HF_DIR}" "${step_dir}"
done

{
    echo ""
    echo "## Selection rule (apply by hand — do NOT just pick max pass@1)"
    echo "1. **Gate**: drop any checkpoint with toolformat% < ~95% (RL can't earn reward through malformed tool calls)."
    echo "2. **Rank survivors** by HIGH mean_entropy + LARGE gap / high pass@${K} — NOT by pass@1 (greedy peak = rank-inversion trap)."
    echo "3. **Tie-break**: prefer the earlier (~1-2 epoch, under-trained) checkpoint whose val-loss (from swanlog) hasn't flared up."
    echo "4. Keep ALL intermediate checkpoints for comparison; verify the epoch-monotonicity direction on THIS task (brief warns of counter-examples)."
    echo ""
    echo "> finish_bundled = create+finish-style bundles (env-rejected); high = sloppy act/finish separation."
    echo "> val-loss flare-up is NOT in this table — read it from \`swanlab watch -l <SWANLAB_LOG_DIR>\` and cross-reference by global_step."
} >> "${SWEEP_OUT}"

echo ""
echo "==================== sweep done ===================="
echo "[sweep] table → ${SWEEP_OUT}"
