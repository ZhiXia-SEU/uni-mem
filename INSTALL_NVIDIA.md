# NVIDIA (CUDA) installation

Everything here targets a single NVIDIA node (tested on 8×A800 80GB, driver
capped at CUDA 12.6). The training stack is rllm (`main`) + veRL 0.8.0 + vLLM.

## 0. Pieces and why the versions are pinned

| component | version used | note |
|---|---|---|
| Python | 3.11 / 3.12 | |
| torch | 2.10.0+cu126 | must match the driver (cu126 wheels) |
| vLLM | 0.17.0 | verl 0.8.0 accepts 0.17.0–0.22.x; 0.17.0 is the tested one |
| transformers | 4.55.x | vLLM 0.17.0 needs 4.x; rllm `main` prefers 5.x — pin explicitly |
| veRL | 0.8.0 | pulled by rllm's `[verl]` extra |
| rllm | `main` | **path install only** (has an editable path dep) |

Newer rllm checkouts request `vllm==0.22.1` + `transformers>=5.5.3`, which in
turn wants a newer driver. If your driver already supports it, that path works
too — but the combination above is the one this code was run with.

## 1. System prerequisites

```bash
nvidia-smi                                   # driver sanity + CUDA cap
nvcc --version                               # 12.6 (or a matching toolkit)
# Qdrant (either binary or docker), listening on 6333
```

## 2. Python environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U pip

# torch first, from the cu126 index, so the resolver cannot pull cu13x wheels
pip install torch==2.10.0+cu126 torchvision==0.25.0+cu126 torchaudio==2.10.0+cu126 \
  --index-url https://download.pytorch.org/whl/cu126
```

## 3. rllm + verl

```bash
git clone https://github.com/rllm-org/rllm.git
cd rllm
pip install -e ./rllm-model-gateway
pip install -e .[verl]                       # brings verl 0.8.0
pip install vllm==0.17.0 "transformers>=4.55,<5"
cd ..
```

`pip install -e .[verl]` may try to upgrade vLLM/transformers again; re-pin
afterwards and check with `pip show vllm transformers`.

## 4. flash-attn

```bash
nvidia-smi --query-gpu=compute_cap --format=csv,noheader   # A800 -> 8.0
export MAX_JOBS=32 FLASH_ATTN_CUDA_ARCHS=80
pip install flash-attn==2.8.3 --no-build-isolation
```

## 5. This repository

```bash
pip install -r requirements/base.txt
PYTHONPATH=. python -c "from uni_mem.harness import build_harness; print(build_harness('v4_3', mode='rl').manifest()['spec_hash'][:8])"
# expected: 3198fc1a
```

## 6. Serving the three frozen roles

Training and evaluation need three independent OpenAI-compatible services plus
Qdrant. `scripts/serve_services.sh` starts the embedder and the answerer/judge
on one node:

```bash
ANSWERER_MODEL_PATH=/models/Qwen3-30B-A3B-Instruct \
EMBED_MODEL_PATH=/models/Qwen3-Embedding-4B \
QDRANT_BIN=$HOME/qdrant/qdrant \
bash scripts/serve_services.sh
```

For the quick single-node setup used in the paper's small runs:

```bash
# policy (the checkpoint under evaluation)
vllm serve /models/Qwen3-4B-Instruct --served-model-name uni_mem --port 8000 \
  --max-model-len 30000

# embedder (must match configs/mem0.yaml / the training overrides)
vllm serve /models/Qwen3-Embedding-0.6B --task embed \
  --served-model-name qwen3-embedding --port 8001
```

### Endpoint environment variables

Chat and embedding are **two independent pairs**; there is no fallback between
them (mixing them fails silently):

```bash
export OPENAI_API_KEY=...   OPENAI_BASE_URL=http://127.0.0.1:8300/v1     # chat (answerer/judge)
export EMBEDDING_API_KEY=... EMBEDDING_BASE_URL=http://127.0.0.1:8001/v1 # embeddings
```

The training wrappers additionally accept `ANSWERER_BASE_URL/ANSWERER_MODEL`
and `JUDGE_BASE_URL/JUDGE_MODEL` to split answerer from judge.

## 7. Sanity checks

```bash
# services reachable
curl -s http://127.0.0.1:8000/v1/models | head
curl -s http://127.0.0.1:6333/collections | head

# training path assembles without touching the GPU
DRY_RUN=1 BASE_MODEL=/models/Qwen3-4B-Instruct SERVE_HOST=127.0.0.1 \
  bash uni_mem/scripts/grpo_phased_evnext.sh
```

`lib_grpo_next.sh` runs a preflight before Ray starts: imports rllm/verl/vllm,
checks `torch.cuda`, checks the rollout batch divides across GPUs, and (unless
`SKIP_DATA=1`) re-registers the datasets. `SKIP_PREFLIGHT=1` skips all of it.

## 8. Known footguns

- **Shared config keys.** rllm mirrors ~30 keys between `rllm.*` and the
  verl-native tree; the rllm-side yaml default silently wins. Put shared keys
  only under `rllm.*` (the shipped hydra config already does).
- **Model path.** `actor_rollout_ref.model.path` must be an HF directory; the
  launcher fills it from `BASE_MODEL`.
- **Mem0 embedder name/dim.** `EMBED_MODEL_NAME` / `EMBED_DIMS` in
  `grpo_solo_next.sh` override `configs/mem0.yaml`; both must match the served
  embedder or retrieval fails with `model-not-found` at the first search.
- **Qdrant collections.** Use a distinct `COLLECTION_SUFFIX` per run when jobs
  share one Qdrant; leftover collections with a different dim are rejected.
