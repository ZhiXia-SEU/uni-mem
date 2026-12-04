# Evaluation

All drivers share one scoring path (`uni_mem/eval/legacy_runner.py`): dataset
load → per-conversation episode → memory bank → external answerer → LLM judge →
`EvalRecord` → report. Only the policy transport differs.

## Roles

| role | what it is | where it is configured |
|---|---|---|
| policy | the memory manager (trained checkpoint or base model) | `--vllm-*` / `--policy-*` |
| answerer | frozen model that answers from retrieved memories | `--answerer-*` |
| judge | frozen model that labels the answer CORRECT/WRONG | `--judge*` |
| embedder | Mem0 embedding service | `--embedder-*` or `configs/mem0.yaml` |
| vector store | Qdrant | `configs/mem0.yaml` |

**Metric.** `J` = LLM-as-a-judge accuracy in `with_evidence` mode (the judge
sees the dataset's ground-truth evidence transcript, not the agent's retrieved
memories), excluding category 5 (adversarial, no gold). F1/EM are recorded as a
diagnostic only — token overlap is unreliable on free-form gold.

## Local vLLM policy — `run_eval`

```bash
python -m uni_mem.eval.run_eval \
  --dataset locomo --split test \
  --harness-version v4_3 \
  --vllm-base-url http://127.0.0.1:8000/v1 \
  --vllm-model uni_mem \
  --tokenizer-path /models/Qwen3-4B-Instruct \
  --mem0-config configs/mem0.yaml \
  --external-answerer \
  --answerer-model gpt-oss-120b \
  --answerer-base-url "$ANSWERER_BASE_URL" --answerer-api-key "$ANSWERER_API_KEY" \
  --judge gpt-4o --judge-model gpt-4o-mini --judge-mode with_evidence \
  --output-dir outputs/eval/locomo_v43
```

- `--tokenizer-path` is required: the engine routes generation through
  `/v1/completions` and parses the verbatim decode (`<tool_call>` blocks must
  survive).
- `--max-tasks 1` gives a one-conversation smoke run.
- `--skip-preflight` exists, but leaving the preflight on is cheaper than
  debugging `APIConnectionError` tool errors mid-rollout.
- `--mem0-aligned-pass` additionally scores a Mem0-native baseline on the same
  split with the same judge.

LongMemEval is the same command with `--dataset longmemeval`.

## Relay policy — `run_eval_api`

When the policy is only reachable over `/v1/chat/completions` (no local
tokenizer, no `/completions`):

```bash
python -m uni_mem.eval.run_eval_api \
  --policy-transport openai_chat \
  --policy-base-url https://relay/v1 --policy-model qwen3-4b --policy-api-key "$KEY" \
  --dataset longmemeval --split test --harness-version v4_3 \
  --mem0-config configs/mem0.yaml \
  --answerer-model gpt-oss-120b --answerer-base-url "$ANSWERER_BASE_URL" \
  --judge gpt-4o --judge-model gpt-4o-mini
```

Endpoint arguments are mandatory unless `--allow-env-fallback` is passed: an
answerer or judge silently pointed at the wrong host zeroes the score without
crashing.

## Mem0 baseline — `run_mem0_baseline`

Inference-only reference numbers. Same embedder, same judge, no learned policy:

```bash
python -m uni_mem.eval.run_mem0_baseline \
  --dataset locomo --split test \
  --mem0-config configs/mem0.yaml \
  --answerer-base-url "$ANSWERER_BASE_URL" --answerer-model gpt-oss-120b \
  --judge gpt-4o --judge-model gpt-4o-mini
```

## Judge modes

| `--judge-mode` | prompt |
|---|---|
| `with_evidence` (default) | question + gold + prediction + gold evidence transcript |
| `base` | question + gold + prediction |
| `mem0_base` | Mem0's screenshot template: question + gold + prediction |
| `mem_r2` | Memory-R2's concise template, same-topic/date generous grading |

Judge prompts differ enough to move absolute scores by ~10 points, so only
compare runs that share the mode (and, ideally, the judge model).

## Outputs

Each run writes to `--output-dir`:

```text
report.md                   aggregates (overall + per category)
records.json                one EvalRecord per QA (pred, gold, judge label, F1/EM)
harness.json                harness version + spec_hash + bake params
run_config.json             resolved CLI config (endpoints, limits, flags)
```
