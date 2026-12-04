# Uni-Mem

Reference implementation of **Uni-Mem: Learning a Long-Horizon Agentic Memory
Manager with Unified Online Policy Optimization**.

**Paper:** [arXiv:2610.29671](https://arxiv.org/abs/2610.29671) · [PDF](https://arxiv.org/pdf/2610.29671)

A single tool-using policy (Qwen3-4B-Instruct) manages an external memory bank
end to end: it reads a stream of dialogue chunks and queries, decides what to
create / update / delete / skip, gathers evidence with multi-step search, and
answers through a frozen external answerer. Training is online RL over the
whole stream, with two mechanisms that make the long-horizon signal usable:

- **Stage-Decoupled GRPO** — construction rollouts (empty bank, scored by
  evidence-indexed recall) and retrieval rollouts (shared frozen bank) are
  optimized alternately, so each stage's contribution is not confounded inside
  one rollout group.
- **Event-Wise Credit Assignment (ECA)** — outcome feedback is localized to the
  events responsible for it and broadcast to the tool calls inside each event,
  with credit traced along memory update lineages (update-robust attribution).

Shipped harness version: `v4_3` (see `uni_mem/harness/versions/REGISTRY.md`).

## Repository layout

```text
configs/                    mem0 backend + SFT/GRPO hydra configs
  mem0.yaml                 embedding + Qdrant settings (standalone eval default)
  memory_sft_trainer.yaml   verl SFT config
raw_data/                   downloaded datasets (not committed)
scripts/                    thin wrappers: serve services, eval, train
uni_mem/
  harness/                  versioned spec (prompt + tools + env/reward defaults)
    versions/v4_3/          the shipped version (+ _golden snapshots)
  environments/             event-driven agentic env (single-stage + phased)
  tools/                    policy tool schemas, Mem0 plumbing, mock backend
  prompts/                  default prompt bundle + external answerer prompts
  rewards/                  F1/EM reward with format bonus
  eval/                     inference drivers + judge + report
  entry/                    GRPO entries (single-stage / phased / phased-evindex)
  workflow/                 rollout orchestration and episode commit modes
  trainer/                  rllm/verl launcher, backend extensions, pool manager
  rl/credit/                per-event credit policies
  sft/                      teacher rollout, SFT data generation, verl SFT wrapper
  data/                     LoCoMo / LongMemEval normalizers
  utils/                    answerer, reward judge, mem0 config, preflight, retries
  configs/                  GRPO hydra config (memory_grpo_unified.yaml)
tests/                      cross-cutting unit tests
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/dev.txt        # CPU-only: tests, data prep, eval CLI

PYTHONPATH=. pytest -q                     # 1500+ tests, no GPU required
```

Memory backends need a running embedder and Qdrant; the policy needs a vLLM
server (or any OpenAI-compatible endpoint). GPU stack:
[INSTALL_NVIDIA.md](INSTALL_NVIDIA.md). Datasets: [docs/data.md](docs/data.md).

## Inference

Two drivers share one scoring path:

| driver | policy transport | use when |
|---|---|---|
| `uni_mem.eval.run_eval` | local vLLM `/v1/completions` + local tokenizer | you serve the checkpoint with vLLM |
| `uni_mem.eval.run_eval_api` | OpenAI-compatible `/v1/chat/completions` | the policy lives behind a relay |

```bash
# LoCoMo test split, local vLLM policy, external answerer + judge
python -m uni_mem.eval.run_eval \
  --dataset locomo --split test --harness-version v4_3 \
  --vllm-base-url http://127.0.0.1:8000/v1 --vllm-model uni_mem \
  --tokenizer-path /models/Qwen3-4B-Instruct \
  --mem0-config configs/mem0.yaml --external-answerer \
  --answerer-model gpt-oss-120b --answerer-base-url "$ANSWERER_BASE_URL" \
  --judge gpt-4o --judge-model gpt-4o-mini --judge-mode with_evidence
```

Details and the LongMemEval command: [docs/eval.md](docs/eval.md).
The Mem0 baseline (`uni_mem.eval.run_mem0_baseline`) uses the same judge path.

## Training

Two-stage GRPO over construction and retrieval, entry
`uni_mem.entry.train_phased_evnext`:

```bash
BASE_MODEL=/models/Qwen3-4B-Instruct SERVE_HOST=127.0.0.1 \
USE_JUDGE_OUTCOME=1 QUERY_REANSWER_GATE=1 \
REANSWER_INCLUDE_SUPERSEDED=1 SUPERSEDED_KEEP_N=2 \
ALT_INGEST_STEPS=1 ALT_QUERY_STEPS=1 \
EXPERIMENT_NAME=unimem_v43 bash uni_mem/scripts/grpo_phased_evnext.sh
```

- `QUERY_REANSWER_GATE=1` — event-wise credit: a wrong answer is re-answered over
  the memory whose provenance intersects the query's gold evidence; the verdict
  decides whether the query event learns (memory existed, retrieval missed) or
  is masked (memory missing → construction's fault).
- `REANSWER_INCLUDE_SUPERSEDED=1` — update-robust attribution: versions
  overwritten by `update_memory` are kept on the record and shown to the
  answerer, so a correct memory that was later superseded is not scored as a
  write miss.

Full flag table and the SFT cold-start path: [docs/training.md](docs/training.md)
and [docs/switches.md](docs/switches.md).

## Citation

```bibtex
@article{xia2026unimem,
  title={Uni-Mem: Learning a Long-Horizon Agentic Memory Manager with Unified Online Policy Optimization},
  author={Xia, Zhiqian and Tang, Jielong and Zeng, Ling-An and Kai, Shixiong and Yao, Rong and Kong, Hao and Dong, Xiao and Wang, Wei and Yuan, Mingxuan and Xia, Siyu and Xia, Haifeng},
  journal={arXiv preprint arXiv:2610.29671},
  year={2026}
}
```
