"""Phase 5 — eval CLI. Drives ``AgentExecutionEngine`` over a registered split,
optionally runs the GPT-4o judge, then writes ``records.json`` + ``report.md``.

Critical design points (cross-ref the plan in
``status-md-planv1-md-phase-0-4-iterative-muffin.md``):

* **External vLLM**: this script does not start vLLM. The user spins up
  ``python -m vllm.entrypoints.openai.api_server --model <ckpt> --port 8000``
  in another terminal, then we point the engine at its OpenAI-compatible
  endpoint via ``--vllm-base-url``.

* **``qa_sample_size=10**9``**: forces ``MemoryEnv._sample_qa`` (memory_env.py:150)
  to bypass sampling, guaranteeing ``sampled_qa == task["qa_pairs"]`` in order.
  Position alignment is what lets ``report.build_eval_records`` join
  ``per_qa_f1[i] ↔ task["qa_pairs"][i]["category"]``.

* **``temperature=0.0`` in sampling_params**: deterministic eval, no GRPO group sampling.

* **``reward_fn`` injected via ``env_args``**: same pattern as RL training entry
  (rl/train_memory_agent.py:91-97). The engine doesn't take a top-level reward_fn.

* **Smoke path**: ``--use-mock-mem0 --judge none`` lets the CLI front-end be
  exercised locally; the engine itself will fail at first chat-completion
  because vllm isn't running, which is the expected smoke endpoint.
"""
from __future__ import annotations

# MIGRATION NOTE (2026-07-18): copied from rl4memory/eval/run_eval.py with imports
# repointed to uni_mem. The old-engine-only blocks (_build_engine, main,
# _tolerant_parse_qwen_tool_calls, _harden_rllm_tool_parser, __main__ tail) are
# removed — the new-stack CLI is uni_mem/eval/run_eval.py, which imports
# this module as ``legacy``. Full original: rl4memory/eval/run_eval.py (frozen
# reference).

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)


_AGENTIC_DIAGNOSTIC_KEYS = (
    "agentic_ingest_retrieval_tool_calls",
    "agentic_query_retrieval_tool_calls",
    "agentic_ingest_events_with_observed_retrieval",
    "agentic_query_events_with_observed_retrieval",
    "agentic_ingest_write_tool_calls",
    # Per-op write counters (success-only, like the aggregate above). The v2_3
    # acceptance gate reads these off an eval run BEFORE any GRPO spend:
    # update/delete > 0 = the descriptive write policy unlocked the actions;
    # final_memory_count < create calls = the store is actually managed, not
    # append-only (e21 §4a: under v2_2 the two were exactly equal every step).
    "agentic_ingest_create_memory_tool_calls",
    "agentic_ingest_update_memory_tool_calls",
    "agentic_ingest_delete_memory_tool_calls",
    "agentic_query_answer_tool_calls",
    "agentic_ingest_write_without_observed_retrieval_turns",
    "agentic_query_answer_without_observed_retrieval_turns",
    "agentic_finish_bundled_turns",
    "agentic_read_recent_dialogue_calls",
    # Gate/format risk companions: invalid_action_steps is the format-stability
    # gate (a wording change that degrades it gets rolled back);
    # tool_error_calls captures attempted-but-errored ops (hallucinated/stale
    # memory_id on update/delete) that the success-only counters above miss.
    # final_memory_count is a live store snapshot (absent on snapshot failure →
    # counted as 0 here; compare against create calls only when nonzero).
    "agentic_invalid_action_steps",
    "agentic_tool_error_calls",
    "agentic_final_memory_count",
)


_ABNORMAL_EVENT_REASON_FLAGS = (
    ("max_consecutive_invalid", "forced_advance_on_invalid"),
    ("max_consecutive_duplicate_search", "forced_advance_on_duplicate_search"),
    ("max_event_output_tokens", "event_output_budget_exceeded"),
    ("max_event_steps", "event_truncated"),
)


def _step_info(step: Any) -> dict[str, Any]:
    info = getattr(step, "info", None) or {}
    return info if isinstance(info, dict) else {}


def _trajectory_conversation_id(traj: Any) -> str:
    task = getattr(traj, "task", None) or {}
    if isinstance(task, dict):
        return str(task.get("conversation_id", "") or "")
    return ""


def _abnormal_event_end_reasons(info: dict[str, Any]) -> list[str]:
    return [reason for reason, flag in _ABNORMAL_EVENT_REASON_FLAGS if info.get(flag) is True]


def _abnormal_event_type(info: dict[str, Any]) -> str:
    event_type = (
        info.get("stalled_event_type")
        or info.get("truncated_event_type")
        or info.get("event_type")
    )
    if event_type:
        return str(event_type)
    if str(info.get("event", "") or "") in {
        "query_event_advance",
        "query_event_timeout_advance",
    }:
        return "query"
    return "unknown"


def _is_query_event_end(info: dict[str, Any]) -> bool:
    event = str(info.get("event", "") or "")
    return (
        event in {"query_event_advance", "query_event_timeout_advance"}
        or bool(info.get("reason"))
    )


def _agentic_abnormal_event_stats(trajectories: list[Any]) -> dict[str, Any]:
    """Scan all trajectory steps for env-side abnormal event endings.

    These flags are emitted on the step that force-advances the event. They are
    often mid-trajectory, so terminal-step-only aggregation misses them.
    """
    summary: dict[str, Any] = {
        "total": 0,
        "affected_trajectories": 0,
        "by_reason": {},
        "by_event_type": {},
        "by_reason_event_type": {},
        "per_conversation": {},
        "per_query": {},
    }

    for traj in trajectories:
        conv_id = _trajectory_conversation_id(traj)
        qa_index = 0
        affected = False
        steps = getattr(traj, "steps", None) or []
        for step in steps:
            info = _step_info(step)
            reasons = _abnormal_event_end_reasons(info)
            event_type = _abnormal_event_type(info)
            if reasons:
                affected = True
                for reason in reasons:
                    summary["total"] += 1
                    summary["by_reason"][reason] = summary["by_reason"].get(reason, 0) + 1
                    summary["by_event_type"][event_type] = (
                        summary["by_event_type"].get(event_type, 0) + 1
                    )
                    reason_event = f"{reason}_{event_type}"
                    summary["by_reason_event_type"][reason_event] = (
                        summary["by_reason_event_type"].get(reason_event, 0) + 1
                    )
                    if conv_id:
                        conv_counts = summary["per_conversation"].setdefault(conv_id, {})
                        conv_counts[reason] = conv_counts.get(reason, 0) + 1
                        if event_type == "query":
                            query_key = (conv_id, qa_index)
                            summary["per_query"].setdefault(query_key, []).append(reason)

            if event_type == "query" and _is_query_event_end(info):
                qa_index += 1
        if affected:
            summary["affected_trajectories"] += 1
    return summary


def _abnormal_event_metadata(summary: dict[str, Any]) -> dict[str, int]:
    metadata: dict[str, int] = {
        "agentic_abnormal_event_end_total": int(summary.get("total", 0) or 0),
        "agentic_abnormal_event_end_affected_trajectories": int(
            summary.get("affected_trajectories", 0) or 0
        ),
    }
    for reason, count in sorted((summary.get("by_reason") or {}).items()):
        metadata[f"agentic_abnormal_event_end_{reason}"] = int(count)
    for event_type, count in sorted((summary.get("by_event_type") or {}).items()):
        metadata[f"agentic_abnormal_event_end_{event_type}"] = int(count)
    for reason_event, count in sorted((summary.get("by_reason_event_type") or {}).items()):
        metadata[f"agentic_abnormal_event_end_{reason_event}"] = int(count)
    return metadata


def _annotate_records_with_abnormal_events(
    records: list[Any], summary: dict[str, Any]
) -> list[Any]:
    per_conv = summary.get("per_conversation") or {}
    per_query = summary.get("per_query") or {}
    for record in records:
        conv_id = str(getattr(record, "conversation_id", "") or "")
        qa_index = int(getattr(record, "qa_index", -1))
        if hasattr(record, "conversation_abnormal_event_end_counts"):
            record.conversation_abnormal_event_end_counts = dict(per_conv.get(conv_id, {}))
        if hasattr(record, "query_abnormal_event_end_reasons"):
            record.query_abnormal_event_end_reasons = list(per_query.get((conv_id, qa_index), []))
    return records


# ---------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    """Return the fully-populated eval ArgumentParser.

    Split out of ``parse_args`` so a sibling entry can EXTEND this parser
    instead of copying its ~60 flags (the drift hazard that made
    ``run_eval_teacher`` fall behind on ``--search-limit-mode`` /
    ``--max-searches-per-event``). Same pattern as
    ``sft/generate_sft_data.build_parser`` → ``generate_sft_data_api``.
    ``parse_args`` below is unchanged in behavior — it just calls this.
    """
    p = argparse.ArgumentParser(description="Run Phase 5 evaluation on a registered dataset split.")
    p.add_argument("--dataset", default="longmemeval",
                   help="Registered DatasetRegistry name. Stock names: 'locomo', 'longmemeval'; "
                        "any other registered name works too — e.g. 'locomo_prefix_k4' "
                        "(prepare_locomo --prefix-k 4) for error attribution on the prefix "
                        "train rows.")
    p.add_argument("--split", choices=["train", "test"], default="test")

    p.add_argument("--harness-version", default="v4_3",
                   help="Agentic harness version to build the agent/env wiring from "
                        "(uni_mem/harness/versions/). Bakes into the eval harness.json "
                        "version stamp and every EvalRecord.harness_version.")

    p.add_argument("--vllm-base-url", default="http://localhost:8000/v1",
                   help="OpenAI-compatible endpoint serving the SFT/GRPO checkpoint.")
    p.add_argument("--vllm-model", default="uni_mem",
                   help="Model name to send in chat-completions; vLLM ignores it but sampling_params forwards it.")
    p.add_argument("--vllm-api-key", default="dummy",
                   help="vLLM doesn't validate; any string works.")
    p.add_argument("--tokenizer-path", default=None,
                   help="HF tokenizer path. Defaults to --vllm-model. Required by ChatTemplateParser.")

    p.add_argument("--mem0-config", type=Path, default=None,
                   help="YAML mem0 config (embedder + vector store). If omitted with --use-mock-mem0, uses MockMemory.")
    p.add_argument("--use-mock-mem0", action="store_true",
                   help="Bypass real Mem0 + Qdrant; in-memory dict only. For smoke / dev.")

    from ..utils.mem0_config import add_mem0_override_args
    add_mem0_override_args(p)

    p.add_argument("--skip-preflight", action="store_true",
                   help="Skip the startup connectivity preflight (policy vLLM, "
                        "answerer/judge relay, embedder, qdrant). By default a dead "
                        "service fails the run in seconds instead of surfacing as "
                        "APIConnectionError tool errors mid-rollout.")
    p.add_argument("--preflight-timeout", type=float, default=20.0,
                   help="Per-service timeout (seconds) for the startup preflight.")

    p.add_argument("--judge", choices=["gpt-4o", "none"], default="gpt-4o",
                   help="Run LLM-as-judge after F1/EM. ``gpt-4o`` calls OpenAI; ``none`` skips.")
    p.add_argument("--judge-model", default="gpt-4o-2024-11-20")
    p.add_argument("--judge-mode", choices=["with_evidence", "base", "mem0_base", "mem_r2"], default="with_evidence",
                   help="mem0-aligned prompt variant. ``with_evidence`` (default) injects "
                        "the resolved LoCoMo evidence transcript into the judge prompt; "
                        "``base`` uses only (question, gold, pred); "
                        "``mem0_base`` opts into the separate Mem0 screenshot template "
                        "with question, gold answer, and generated answer only (no evidence); "
                        "``mem_r2`` uses the concise screenshot template with generous "
                        "same-topic/date grading and a JSON label (no evidence).")
    p.add_argument("--judge-concurrency", type=int, default=4)
    p.add_argument("--judge-skip-em-one", action="store_true",
                   help="Skip judge call for records with EM=1.0 (saves API budget).")
    p.add_argument("--judge-base-url", default=None,
                   help="OpenAI-compatible relay for judge. Defaults to $OPENAI_BASE_URL.")
    p.add_argument("--judge-api-key", default=None,
                   help="API key for judge. Defaults to $OPENAI_API_KEY.")

    p.add_argument("--max-tasks", type=int, default=-1, help="-1 for all tasks in split.")
    p.add_argument("--max-steps", type=int, default=30000)
    p.add_argument("--max-event-steps", type=int, default=12,
                   help="Agentic env per-event step cap. <=0 disables event timeout.")
    p.add_argument("--max-consecutive-invalid", type=int, default=3,
                   help="Force-advance an agentic event after this many CONSECUTIVE "
                        "invalid actions (empty / unparseable tool call / rllm `finish` "
                        "fallback). Breaks temperature=0 malformed-tool-call loops that "
                        "would otherwise spin until --max-event-steps. <=0 disables.")
    p.add_argument("--max-consecutive-duplicate-search", type=int, default=3,
                   help="Force-advance an agentic event after this many CONSECUTIVE "
                        "duplicate memory_search calls (same normalized query + same "
                        "effective limit within one event). A duplicate is short-"
                        "circuited (no mem0 hit, no prompt growth); this caps how long "
                        "a base policy can re-ask the same thing. <=0 disables.")
    p.add_argument("--max-event-output-tokens", type=int, default=-1,
                   help="Per-event soft budget on cumulative tool-output tokens "
                        "(env-side estimate). When exceeded, the env force-finishes the "
                        "event BEFORE its prompt would trip --max-prompt-length and let "
                        "rllm hard-break the trajectory (losing all later QAs in the "
                        "conversation). -1 (default) derives a conservative value from "
                        "--max-prompt-length; 0 disables the gate.")
    p.add_argument("--agentic-search-limit", type=int, default=10,
                   help="Agentic ingest/default memory_search result floor and schema default.")
    p.add_argument("--agentic-query-search-limit", type=int, default=20,
                   help="Agentic query memory_search result floor; use larger values for LoCoMo list/multi-hop questions.")
    p.add_argument("--agentic-search-max-limit", type=int, default=200,
                   help="Agentic memory_search hard cap after applying event-specific floors.")
    p.add_argument("--no-strict-agentic-protocol", action="store_true",
                   help="Disable agentic hard protocol gates for compatibility/debugging.")
    p.add_argument("--search-limit-mode", choices=["floor", "cap_only"], default=None,
                   help="Override the harness version's search_limit_mode: 'floor' raises a "
                        "smaller agent limit up to the event default; 'cap_only' respects the "
                        "agent's explicit limit (min 1, ceiling --agentic-search-max-limit). "
                        "Default None = use the spec value (HASHED — overriding moves spec_hash).")
    p.add_argument("--max-searches-per-event", type=int, default=None,
                   help="Override the harness version's per-event executed-search budget. After "
                        "this many searches the env returns a 'budget exhausted, use existing "
                        "results' hint (no forced advance). 0 = unlimited. Default None = spec value.")
    p.add_argument("--memory-id-alias", action=argparse.BooleanOptionalAction, default=True,
                   help="Show memory ids to the model as short episode-local aliases "
                        "(m1, m2, ...) instead of 36-char UUIDs, and translate them back "
                        "before update/delete/get. Also trims result timestamps to dates "
                        "and renders search results as compact lines instead of JSON — "
                        "saves prompt tokens without changing the answerer's evidence "
                        "(cache keeps full UUID + timestamp). DEFAULT ON. NOTE: changes "
                        "what the policy observes, so it bakes into SFT — must match the "
                        "mode the SFT parquet was generated with (CLAUDE.md §4). Pass "
                        "--no-memory-id-alias for the legacy full-UUID JSON rendering.")
    p.add_argument("--recent-dialogue", choices=["off", "window", "tool"], default="off",
                   help=("Recent-dialogue context for chunked ingest: 'off' (none; default), "
                         "'window' (pre-inject the last k same-session turns), or 'tool' "
                         "(expose a read_recent_dialogue tool the agent pulls on demand). "
                         "Helps resolve pronouns/back-references when --ingestion-chunk-size is small."))
    p.add_argument("--recent-dialogue-k", type=int, default=8,
                   help="Number of preceding same-session turns for --recent-dialogue (window size / tool default).")
    p.add_argument("--parallel", type=int, default=5, help="Parallel episode workers (n_parallel_tasks for the workflow engine).")
    p.add_argument("--max-prompt-length", type=int, default=32768)
    p.add_argument("--max-response-length", type=int, default=4096,
                   help="With enforce_max_prompt_length=True this is the PER-CALL "
                        "generation cap (max_tokens) for one turn, NOT a whole-"
                        "trajectory budget. Keep it to a single <think>+<tool_call> "
                        "turn (~3-4K). Must satisfy vLLM --max-model-len >= "
                        "max_prompt_length + max_response_length.")
    p.add_argument("--max-pred-len", type=int, default=200,
                   help="Cap on extract_answer output length (passed to memory_reward_fn).")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="Sampling temperature; 0.0 = deterministic eval.")
    p.add_argument("--policy-config", type=Path, default=None,
                   help="可选：读 rllm.disable_thinking 作 Qwen3 思考开关默认值（与训练同键）。"
                        "不传（默认）→ eval 不注入 <think></think>，对 4B/instruct 等非 thinking "
                        "模型开箱即用。要复刻训练侧注入：显式 --policy-config "
                        "uni_mem/configs/memory_grpo_unified.yaml 或 --no-enable-thinking。")
    p.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=None,
                   help="开/关 Qwen3 慢思考；不传则用 --policy-config 的 rllm.disable_thinking 取反"
                        "（无 policy-config 时默认不注入）。"
                        "--enable-thinking 强制不注入，--no-enable-thinking 强制注入。")
    p.add_argument("--external-answerer", action=argparse.BooleanOptionalAction, default=True,
                   help="Use the frozen external answerer path (DEFAULT ON, mirrors "
                        "training yaml external_answerer.enabled: true). The policy only "
                        "retrieves memories and calls finish_event. "
                        "Pass --no-external-answerer for the self-answer ablation, where "
                        "the agent calls answer_query itself.")
    # Pinned snapshot (2026-07-18): the relay repoints/retires the floating
    # "gpt-4o" alias over time (the 07-13 sweep's answerer snapshot is already
    # gone), which silently moves J-score. Same snapshot as the judge default.
    p.add_argument("--answerer-model", default="gpt-4o-2024-11-20")
    p.add_argument("--answerer-base-url", default=None,
                   help="OpenAI-compatible relay for the external answerer. Defaults to $OPENAI_BASE_URL.")
    p.add_argument("--answerer-api-key", default=None,
                   help="API key for the external answerer. Defaults to $OPENAI_API_KEY.")
    p.add_argument("--answerer-max-retries", type=int, default=10)
    p.add_argument("--answerer-timeout", type=float, default=60.0)
    p.add_argument("--answerer-backoff-initial", type=float, default=1.0,
                   help="Initial backoff (s) before the answerer's first retry; "
                        "doubles each attempt up to --answerer-backoff-max.")
    p.add_argument("--answerer-backoff-max", type=float, default=60.0,
                   help="Cap (s) on the answerer's exponential backoff between "
                        "retries. With 10 retries the sleeps are 1,2,4,8,16,32,"
                        "60,60,60 ≈ 243s total — enough to ride out a transient "
                        "429/5xx burst on the relay instead of crashing the run.")
    p.add_argument("--answerer-max-tokens", type=int, default=512,
                   help="max_tokens for the frozen external answerer. Default 512 "
                        "to match the mem0 baseline (run_mem0_baseline.py uses the "
                        "ExternalAnswerer default of 512); applies to both the main "
                        "agentic answerer and the --mem0-aligned-pass answerer. "
                        "NOTE: --answerer-prompt longmemeval wants ~4096 (mem0's "
                        "own default) because that prompt mandates a long "
                        "<mem_thinking> block; 512 can truncate mid-reasoning.")
    p.add_argument("--answerer-prompt",
                   choices=["default", "longmemeval", "mem_r2", "our_pro_v1", "our_pro_v2", "our_pro_v3",
                            "our_pro_v11", "our_pro_v12", "our_pro_v13", "our_pro_v14"],
                   default="default",
                   help="Which frozen answerer system prompt to use. 'default' is "
                        "the LoCoMo-aligned prompt (unchanged historical behaviour, "
                        "also used by RL and the full-context baseline). "
                        "'longmemeval' is the port of mem0's LongMemEval answerer "
                        "(see prompts/answerer.py for the deviations); pair it with "
                        "--answerer-max-tokens 4096. 'mem_r2' adapts Memory-R2's "
                        "GPT answer prompt to the existing shared memory list, "
                        "without per-user grouping or the speaker-attribution rule. "
                        "'our_pro_v1' adds a short-answer rule to default; "
                        "'our_pro_v2' also adds memory-timestamp date conversion; "
                        "'our_pro_v3' additionally instructs ignoring the reference "
                        "while answering. 'our_pro_v11/v12/v13/v14' change only v1's "
                        "answer limit to less than 8/12/16/20 words respectively.")
    p.add_argument("--answerer-strict-unknown-fallback", action="store_true")
    from ..utils.external_answerer import DEFAULT_CONTENT_FILTER_MAX_RETRIES
    p.add_argument("--answerer-content-filter-retries", type=int,
                   default=DEFAULT_CONTENT_FILTER_MAX_RETRIES,
                   help="Dedicated retry budget for upstream content_filter "
                        "rejections (flat ~3s spacing, decoupled from "
                        "--answerer-max-retries; relay routing decides pass/fail, "
                        "so more rolls genuinely help). After the budget the "
                        "answerer returns the deterministic fallback 'unknown' "
                        "for that QA instead of crashing the run.")
    p.add_argument("--ingestion-chunk-size", type=int, default=1,
                   help="Within each session, split user/assistant turns into "
                        "chunks of this size (default 1 = one turn per ingest "
                        "event). -1 or 0 = single-decision legacy mode (whole "
                        "conversation in one prompt). Set to 2 to mirror mem0 "
                        "benchmark's per-turn-pair granularity.")
    p.add_argument("--fewshot-examples", action=argparse.BooleanOptionalAction, default=False,
                   help="Agentic path only: append the built-in AGENTIC_FEWSHOT_EXAMPLES "
                        "block to the system prompt. Intended for the untrained prompt-only "
                        "baseline so a weak instruct model has worked examples of the "
                        "writing standard (distill, no pleasantries, no redundant "
                        "memory_get, no fabrication). EVAL-ONLY: it does not touch the "
                        "shared system-prompt constant or any tool schema, so it cannot "
                        "drift SFT/GRPO. Default OFF.")
    p.add_argument("--exclude-categories", default="5",
                   help="Comma-separated LoCoMo categories to skip (default 5 = "
                        "adversarial, mirroring mem0 benchmark). Empty string "
                        "keeps all categories.")

    # --- mem0-aligned retrieval pass (P0) — fully opt-in; default off = agent-only ---
    p.add_argument("--mem0-aligned-pass", action="store_true",
                   help="After the agent builds its store, run a SECOND eval pass over the "
                        "SAME store using the mem0-baseline recipe: search the ORIGINAL "
                        "question at --mem0-aligned-top-k and answer via a frozen external "
                        "answerer. Emits agentic_policy/ + mem0_aligned/ reports so the J/F1 "
                        "delta isolates memory-store quality from retrieval policy. Default "
                        "OFF: behavior is byte-for-byte the current agent-only eval.")
    p.add_argument("--mem0-aligned-top-k", type=int, default=200,
                   help="top_k for the mem0-aligned retrieval pass (mem0 baseline default 200).")
    p.add_argument("--mem0-aligned-concurrency", type=int, default=4,
                   help="Per-conversation QA-loop width for the mem0-aligned pass "
                        "(ThreadPoolExecutor; mirrors run_mem0_baseline --qa-concurrency). "
                        "Search is read-only and concurrent on one store is safe; "
                        "records stay sorted by qa_index. 1 = serial. Distinct from "
                        "--parallel, which is the rollout engine's n_parallel_agents.")
    p.add_argument("--keep-store", action="store_true",
                   help="With --mem0-aligned-pass: skip final store teardown and write "
                        "run_manifest.json (conversation_id->run_id) so a standalone "
                        "re-eval / top_k sweep can reuse the persisted qdrant + history.db.")

    p.add_argument("--output-dir", type=Path, default=None,
                   help="Where to write records.json + report.md. "
                        "Defaults to ``outputs/eval/{dataset}_{split}_{timestamp}/``.")

    p.add_argument("--dump-trajectories", action="store_true",
                   help="Persist per-task LLM chat trajectories under "
                        "<output-dir>/trajectories/by_conv/ as pretty JSON plus a manifest. "
                        "Off by default.")

    p.add_argument("--dump-truncations", action=argparse.BooleanOptionalAction, default=True,
                   help="Live PROMPT_TRUNCATION probe (DEFAULT ON). The moment an "
                        "event's prompt would exceed --max-prompt-length, dump that "
                        "event's full message list to <output-dir>/truncations/ and log "
                        "a warning — without waiting for the whole split to finish. "
                        "Negligible cost (writes only when a prompt is over budget). "
                        "Pass --no-dump-truncations to disable.")

    p.add_argument("--progress-interval", type=float, default=60.0,
                   help="During the parallel rollout, log ONE consolidated progress "
                        "line every N seconds (tasks done/running, events in-flight, "
                        "elapsed, ETA). 0 disables. Default 60.")

    p.add_argument("--debug-tool-parse", action="store_true",
                   help="Surface the vendored tool-parser's failed payloads. By "
                        "default they are hidden (logged truncated at DEBUG) so a "
                        "thinking model's reasoning doesn't flood the terminal; with "
                        "this flag the FULL failed tool-call text is logged at INFO.")

    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


# ---------------------------------------------------------- engine wiring


def _parse_exclude_categories(spec: str) -> list[int]:
    """Parse ``"5"`` / ``"5,4"`` / ``""`` into a list of ints."""
    out: list[int] = []
    if not spec or not spec.strip():
        return out
    for tok in spec.split(","):
        tok = tok.strip()
        if tok:
            out.append(int(tok))
    return out


def _partition_records_for_judge(
    records: list[Any], exclude_categories: Iterable[Any]
) -> tuple[list[Any], list[Any]]:
    """Split eval records into (to_judge, skipped) by category.

    Excluded categories (default cat=5 adversarial) have no gold and are dropped
    from the J-score aggregation anyway (report.aggregate_by_category). Skipping
    them BEFORE the judge call means we never spend a judge call on an unscorable
    record nor leave a stale CORRECT/WRONG label on it. Comparison is on the
    string form of ``category`` since EvalRecord.category is a str.
    """
    excluded = {str(c) for c in exclude_categories}
    to_judge = [r for r in records if str(r.category) not in excluded]
    skipped = [r for r in records if str(r.category) in excluded]
    return to_judge, skipped


def _quiet_rllm_tool_parser(max_len: int = 200, debug: bool = False) -> None:
    """Reroute the vendored tool-parser's bare ``print`` to our logger.

    ``rllm/parser/tool_parser.py:243`` does
    ``print(f"Error parsing tool call: {json_content}")`` on every
    ``JSONDecodeError``. With a thinking model (e.g. Qwen3-*-Thinking) the
    ``<tool_call>`` body is a wall of reasoning text, so each failed parse dumps
    a huge block straight to the terminal. We must not edit vendored code
    (CLAUDE.md), but the module resolves ``print`` as an ordinary global, so we
    rebind it to a shim. Recoverable parse failures are expected (non-SFT /
    thinking models routinely miss the tool-call format), so by default the shim
    logs truncated at DEBUG (hidden). With ``debug=True`` (``--debug-tool-parse``)
    it logs the FULL message at INFO so you can inspect what failed to parse.
    """
    try:
        from rllm.parser import tool_parser  # type: ignore
    except Exception:  # noqa: BLE001 — best-effort; never block the run over noise control
        return
    plog = logging.getLogger("rllm.parser.tool_parser")

    def _shim(*args: Any, **_kwargs: Any) -> None:
        msg = " ".join(str(a) for a in args)
        if debug:
            plog.info(msg)  # full, visible at default INFO level
            return
        if len(msg) > max_len:
            msg = msg[:max_len] + f"... [+{len(msg) - max_len} chars]"
        plog.debug(msg)

    tool_parser.print = _shim  # type: ignore[attr-defined]


def _resolve_disable_thinking(args: argparse.Namespace) -> bool:
    """Qwen3 思考开关：CLI 显式 > --policy-config 的 rllm.disable_thinking > 默认不注入(False)。

    disable_thinking=True 时 rllm 的 QwenChatTemplateParser 会在 assistant 生成前缀注入空
    <think></think> 块（复刻 Qwen3-8B 官方 enable_thinking=False 模板）。该前缀对 4B/instruct
    等非 thinking 模型是 OOD、会破坏 tool-call 生成，故 eval 默认不注入。要复刻训练侧注入：显式
    --policy-config <写了 rllm.disable_thinking: true 的 yaml> 或 --no-enable-thinking。
    与训练共用 ``rllm.disable_thinking`` 这一个 config 键（uni_mem/configs/memory_grpo_unified.yaml）。
    --enable-thinking 三态：None=读 yaml（无则不注入），True=强制不注入，False=强制注入。
    纯 Python，无 rllm 依赖，本地可单测。
    """
    if getattr(args, "enable_thinking", None) is not None:
        return not args.enable_thinking
    cfg = getattr(args, "policy_config", None)
    if cfg is not None and Path(cfg).exists():
        try:
            import yaml

            data = yaml.safe_load(Path(cfg).read_text()) or {}
            return bool(data.get("rllm", {}).get("disable_thinking", False))
        except Exception as e:  # 损坏/无法解析的 yaml 不应炸掉 eval
            logger.warning("读 %s 的 rllm.disable_thinking 失败: %s；默认不注入", cfg, e)
    return False


# Tokens reserved for everything OUTSIDE the current event's tool outputs when
# deriving --max-event-output-tokens from --max-prompt-length. Kept as a module
# alias of the shared constant so existing references stay valid; the derivation
# itself lives in utils.event_budget so eval and RL never drift.
from ..utils.event_budget import EVENT_OUTPUT_BUDGET_RESERVE_TOKENS as _EVENT_OUTPUT_BUDGET_RESERVE_TOKENS


def _resolve_max_event_output_tokens(args: argparse.Namespace) -> int:
    """Concrete per-event output-token budget passed to the env.

    ``--max-event-output-tokens`` is three-state: -1 = derive a conservative
    value from --max-prompt-length (``max_prompt_length - reserve``, floored at
    2000 so a tiny prompt budget can't disable the guard outright); 0 = disable
    the gate; any positive value is used verbatim. Delegates to the shared
    ``utils.event_budget`` derivation (same one the RL entry uses).
    """
    from ..utils.event_budget import derive_event_output_budget

    return derive_event_output_budget(
        int(getattr(args, "max_event_output_tokens", -1)),
        int(args.max_prompt_length),
    )


def _agentic_diagnostics_metadata(trajectories: list[Any]) -> dict[str, float | int]:
    totals = {key: 0 for key in _AGENTIC_DIAGNOSTIC_KEYS}
    for traj in trajectories:
        steps = getattr(traj, "steps", None) or []
        if not steps:
            continue
        info = getattr(steps[-1], "info", None) or {}
        if not isinstance(info, dict):
            continue
        for key in _AGENTIC_DIAGNOSTIC_KEYS:
            value = info.get(key, 0)
            if isinstance(value, (int, float)):
                totals[key] += int(value)

    write_calls = totals["agentic_ingest_write_tool_calls"]
    answer_calls = totals["agentic_query_answer_tool_calls"]
    diagnostics: dict[str, float | int] = dict(totals)
    diagnostics["agentic_ingest_write_without_observed_retrieval_rate"] = (
        totals["agentic_ingest_write_without_observed_retrieval_turns"] / write_calls
        if write_calls
        else 0.0
    )
    diagnostics["agentic_query_answer_without_observed_retrieval_rate"] = (
        totals["agentic_query_answer_without_observed_retrieval_turns"] / answer_calls
        if answer_calls
        else 0.0
    )
    return diagnostics


def _load_tasks(dataset: str, split: str, max_tasks: int) -> list[dict]:
    from rllm.data import DatasetRegistry  # type: ignore

    ds = DatasetRegistry.load_dataset(dataset, split)
    if ds is None:
        raise RuntimeError(
            f"Dataset {dataset!r}/{split!r} not registered. Run the matching prepare "
            f"script first (e.g. `python -m uni_mem.data.prepare_locomo`; for "
            f"'locomo_prefix_k{{k}}' add `--prefix-k {{k}}` and the same --train-ratio/--seed)."
        )
    tasks = list(ds.get_data())
    if max_tasks > 0 and max_tasks < len(tasks):
        tasks = tasks[:max_tasks]
    return tasks


# ---------------------------------------------------------- mem0-aligned pass


def _run_ids_from_trajectories(trajectories: list[Any]) -> list[str | None]:
    """Recover each episode's mem0 run_id, positionally aligned to input tasks.

    MemoryEnv._finish stamps run_id into the terminal step's info["metadata"]
    (and top-level info as a fallback). Returns None for trajectories that have
    no recoverable run_id (those tasks are skipped by the mem0-aligned pass).
    """
    out: list[str | None] = []
    for traj in trajectories:
        steps = getattr(traj, "steps", None) or []
        rid: str | None = None
        if steps:
            info = getattr(steps[-1], "info", None) or {}
            if isinstance(info, dict):
                md = info.get("metadata")
                if isinstance(md, dict) and md.get("run_id"):
                    rid = str(md["run_id"])
                elif info.get("run_id"):
                    rid = str(info["run_id"])
        out.append(rid)
    return out


def _mem0_aligned_records(
    tasks: list[dict],
    run_ids: list[str | None],
    *,
    answerer: Any,
    top_k: int,
    exclude_categories: list[int],
    max_pred_len: int,
    qa_concurrency: int = 1,
) -> tuple[list[Any], int]:
    """Re-evaluate each agent-built store with the mem0 baseline recipe.

    For every (task, run_id) it searches the ORIGINAL question at ``top_k`` over
    the still-alive store and synthesizes via ``answerer`` — reusing
    ``run_mem0_baseline._process_one_qa`` verbatim (search → synthesize → score →
    EvalRecord, no ingest). Excluded categories are skipped (mirroring the
    baseline) while the original qa_index is preserved so records align with the
    agentic set by (conversation_id, qa_index). Returns (records, answerer_failures).

    The per-task QA loop is parallelised via a ``ThreadPoolExecutor`` of width
    ``qa_concurrency`` — mirroring ``run_mem0_baseline._process_task`` (search is
    a read-only path, concurrent on one Memory instance is safe in practice).
    Results are re-sorted by qa_index so ordering stays identical to the serial
    path regardless of completion order. Tasks stay serial: each opens its own
    deferred store; no cleanup happens here (cleanup_all runs in main's finally).
    """
    from concurrent.futures import ThreadPoolExecutor

    from ..tools.mem0_factory import Mem0Factory
    from .run_mem0_baseline import _process_one_qa

    excluded = set(exclude_categories or ())
    records: list[Any] = []
    failures = 0
    # Phase-2 progress: this runs AFTER the rollout heartbeat has stopped, so it
    # gets its own house-style per-task lines (QA-only, no ingest events). Count
    # the tasks that actually have a recoverable store up front for the [i/total].
    n_total = sum(1 for r in run_ids if r)
    logger.info("mem0-aligned pass: re-evaluating %d stores (top_k=%d)", n_total, top_k)
    ti = 0
    for task, run_id in zip(tasks, run_ids):
        if not run_id:
            continue
        ti += 1
        conv_id = str(task.get("conversation_id", ""))
        reference_date = str(task.get("reference_date") or "")
        try:
            memory = Mem0Factory.get_or_create(run_id)
        except Exception as e:  # noqa: BLE001
            logger.warning("mem0-aligned: cannot open store for run_id=%s: %s", run_id, e)
            continue

        kept: list[tuple[int, dict]] = []
        for qi, qa in enumerate(task.get("qa_pairs") or []):
            try:
                cat_int = int(qa.get("category", 0))
            except (TypeError, ValueError):
                cat_int = 0
            if cat_int in excluded:
                continue
            kept.append((qi, qa))

        def _run(qi: int, qa: dict) -> tuple[Any, int]:
            return _process_one_qa(
                qi, qa,
                conv_id=conv_id, run_id=run_id, memory=memory,
                answerer=answerer, search_limit=top_k,
                reference_date=reference_date, max_pred_len=max_pred_len,
                retry_max_retries=10, retry_backoff_initial=1.0, retry_backoff_max=60.0,
            )

        if qa_concurrency <= 1 or len(kept) <= 1:
            for qi, qa in kept:
                rec, fd = _run(qi, qa)
                records.append(rec)
                failures += fd
        else:
            results: list[tuple[int, Any, int]] = []
            with ThreadPoolExecutor(max_workers=qa_concurrency) as pool:
                fut_to_qi = {pool.submit(_run, qi, qa): qi for qi, qa in kept}
                for fut in fut_to_qi:
                    rec, fd = fut.result()
                    results.append((fut_to_qi[fut], rec, fd))
            results.sort(key=lambda t: t[0])
            for _, rec, fd in results:
                records.append(rec)
                failures += fd
        logger.info(
            "[mem0-aligned %d/%d] conv=%s: %d QA re-evaluated (%d records total)",
            ti, n_total, conv_id, len(kept), len(records),
        )
    logger.info(
        "mem0-aligned pass done: %d records, %d answerer failures",
        len(records), failures,
    )
    return records, failures


def _write_run_manifest(
    output_dir: Path, tasks: list[dict], run_ids: list[str | None], args: argparse.Namespace
) -> Path:
    """Persist {conversation_id -> run_id} so a standalone mem0-aligned re-eval
    can reuse the kept stores without re-running the GPU rollout."""
    import json

    entries = [
        {"conversation_id": str(task.get("conversation_id", "")), "run_id": run_id}
        for task, run_id in zip(tasks, run_ids)
        if run_id
    ]
    path = Path(output_dir) / "run_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "split": args.split,
                "mem0_config": str(args.mem0_config) if args.mem0_config else None,
                "collection_name": getattr(args, "collection_name", None),
                "mem0_aligned_top_k": args.mem0_aligned_top_k,
                "entries": entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def _write_run_config(output_dir: Path, args: argparse.Namespace, argv: list[str] | None) -> Path:
    """Persist the launch command + all parsed args for reproducibility.

    Written early (before the rollout) so a mid-run crash still leaves the exact
    invocation on disk. API-key arg VALUES are redacted; command_line records
    sys.orig_argv verbatim (keys passed on the CLI would appear there — prefer
    the OPENAI_API_KEY / EMBEDDING_API_KEY env vars).
    """
    import json
    import shlex

    # sys.orig_argv includes the interpreter + `-m uni_mem.eval.run_eval`.
    command_line = list(getattr(sys, "orig_argv", sys.argv))
    params = dict(vars(args))
    for k in ("vllm_api_key", "judge_api_key", "answerer_api_key"):
        v = params.get(k)
        if v not in (None, "", "dummy"):
            params[k] = "***"

    path = Path(output_dir) / "run_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "command_line": command_line,
                "command": " ".join(shlex.quote(a) for a in command_line),
                "argv": argv,  # None for real CLI runs; set when main() is called programmatically
                "args": params,
                "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            },
            indent=2,
            default=str,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------- output dir default


def _default_output_dir(args: argparse.Namespace) -> Path:
    ts = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    return Path("outputs/eval") / f"{args.dataset}_{args.split}_{ts}"
