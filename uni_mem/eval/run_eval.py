"""New-stack agentic eval CLI — the rllm-main port of ``rl4memory/eval/run_eval.py``.

The OLD eval drove ``AgentExecutionEngine`` over ``MemoryAgent`` + ``AgenticMemoryEnv``.
Both are gone on rllm main. This driver reproduces the legacy ``main()`` spine but
swaps exactly TWO rllm touchpoints:

  1. engine construction — ``AgentExecutionEngine`` → ``OpenAIEngine`` +
     ``UnifiedWorkflowEngine`` driving ``MemoryAgentWorkflow`` (``_build_workflow_engine``);
  2. rollout — ``engine.execute_tasks(tasks)`` → ``UnifiedWorkflowEngine.execute_tasks``
     returning ``list[Episode]``, flattened to trajectory-shaped objects with
     ``.task`` attached (``_run_rollout`` / ``_episodes_to_trajectories``).

Everything else — arg parsing, mem0 setup, preflight, dataset load, record
building, abnormal-event diagnostics, the mem0-aligned pass, the LLM judge, report
writing, run-config/manifest dumps — is **imported unchanged** from the migrated legacy
module (``uni_mem.eval.legacy_runner`` — rllm-free at import time, so importing
it on the new env is safe). The downstream scoring path only ever reads ``traj.task`` and
``traj.steps[-1].info["metadata"]``, a contract the workflow's committed trajectory
already satisfies (the env's reward_fn flattens per-QA F1/EM/judge onto the terminal
step, ``memory_env.py:498-511``).

Why ``UnifiedWorkflowEngine`` and not ``AgentWorkflowEngine``: only the unified engine
calls ``workflow.reset(task, uid)`` before each run (``MemoryAgentWorkflow.run`` does
not self-reset), passes ``store``, and honors ``is_validation`` (which selects the
full QA pool via the workflow's ``_stamp_qa_fields``). Eval passes ``is_validation=True``.

Run: ``python -m uni_mem.eval.run_eval --dataset locomo --split test \
  --vllm-base-url ... --vllm-model ... [--external-answerer] [--judge gpt-4o]``.

MAINTENANCE: ``_build_workflow_engine``'s ``runtime_overrides`` block and ``main()``'s
spine are controlled copies of legacy ``run_eval.py`` (``rl4memory/`` must stay
untouched — the same "new entry, reuse helpers by import" pattern as
``uni_mem/entry/train_memory_agent.py``). Keep both in sync if the legacy
``_build_engine`` overrides or ``main()`` flow change.
"""
from __future__ import annotations

import asyncio
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# Migrated legacy eval helpers — rllm-free at import time (the only rllm imports are
# lazy, inside _load_tasks / _quiet_rllm_tool_parser), so importing it here is safe
# on the new env. We reuse its pure helpers by reference rather than copying them.
from uni_mem.eval import legacy_runner as legacy
from uni_mem.utils.logging_setup import configure_eval_logging

logger = logging.getLogger(__name__)


def _answerer_from_args(args: Any, *, memory_time_field: str) -> Any:
    """Frozen ExternalAnswerer from CLI args (T=0), shared by the agentic and the
    mem0-aligned passes. ``memory_time_field`` is required and load-bearing —
    "updated_at" for the agentic pass (agent stores expose updated_at on search
    dicts), "created_at" for the mem0-aligned pass; everything else is identical.
    """
    from uni_mem.utils.external_answerer import ExternalAnswerer

    return ExternalAnswerer(
        model=args.answerer_model,
        api_key=args.answerer_api_key,
        base_url=args.answerer_base_url,
        temperature=0.0,
        max_retries=args.answerer_max_retries,
        backoff_initial=args.answerer_backoff_initial,
        backoff_max=args.answerer_backoff_max,
        timeout=args.answerer_timeout,
        max_tokens=args.answerer_max_tokens,
        strict_unknown_fallback=args.answerer_strict_unknown_fallback,
        memory_time_field=memory_time_field,
        answerer_prompt=getattr(args, "answerer_prompt", "default"),
        content_filter_max_retries=args.answerer_content_filter_retries,
    )


# ------------------------------------------------------------------ engine build


def _build_workflow_engine(
    args: Any,
    output_dir: Path | None = None,
    *,
    env_overrides: dict | None = None,
    env_class: Any = None,
) -> tuple[Any, Any]:
    """Construct the unified workflow inference engine + the BuiltHarness.

    Replaces legacy ``_build_engine``. Lazy rllm imports so ``--help`` and the local
    smoke path make it past import on a machine without rllm.

    ``env_overrides`` is a POST-``build_harness`` patch of the projected env kwargs,
    for diagnostic knobs that must not touch ``spec_hash`` (they are not spec
    fields, so no version fork / golden regeneration is needed). Used by the
    sibling entry ``run_eval_search_quality.py`` to arm ``stash_raw_retrieval``.
    Default None → the projection is byte-identical to before.
    ``env_class`` optionally selects an environment subclass for a sibling eval
    entry. It does not change the workflow, harness, or ordinary eval defaults.
    """
    from transformers import AutoTokenizer  # type: ignore

    from rllm.engine import OpenAIEngine  # type: ignore
    from rllm.engine.unified_workflow_engine import UnifiedWorkflowEngine  # type: ignore
    from rllm.parser import ChatTemplateParser  # type: ignore

    from uni_mem.harness.builder import build_harness
    from uni_mem.workflow.build_args import build_workflow_args
    from uni_mem.workflow.memory_workflow import MemoryAgentWorkflow

    # Silence the vendored Qwen tool parser's bare print() noise (thinking models
    # flood the terminal on each failed parse). The tolerant-arguments hardening
    # (R-3: missing "arguments" key must not KeyError at T=0) is already armed by
    # importing MemoryAgentWorkflow above — its module runs ``parser_fix.apply()``.
    legacy._quiet_rllm_tool_parser(debug=getattr(args, "debug_tool_parse", False))

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path or args.vllm_model)
    disable_thinking = legacy._resolve_disable_thinking(args)
    exclude_categories = legacy._parse_exclude_categories(args.exclude_categories)

    # External answerer (default ON) — identical wiring to legacy _build_engine.
    answerer = (
        _answerer_from_args(args, memory_time_field="updated_at")
        if args.external_answerer
        else None
    )

    # runtime_overrides — controlled copy of legacy _build_engine (rl4memory/ frozen).
    # Field-by-field translations verified against the legacy env_args (A2 audit):
    # strict_agentic_protocol is the INVERTED flag; max_event_output_tokens is the
    # DERIVED value; ingestion_chunk_size applies the <=0 -> None mapping; max_steps
    # is runtime-only.
    runtime_overrides = {
        "max_steps": args.max_steps,
        "ingestion_chunk_size": None if args.ingestion_chunk_size <= 0 else args.ingestion_chunk_size,
        "max_event_steps": args.max_event_steps,
        "max_consecutive_invalid_actions": args.max_consecutive_invalid,
        "max_consecutive_duplicate_search": args.max_consecutive_duplicate_search,
        "max_event_output_tokens": legacy._resolve_max_event_output_tokens(args),
        "agentic_search_limit": args.agentic_search_limit,
        "agentic_query_search_limit": args.agentic_query_search_limit,
        "agentic_search_max_limit": args.agentic_search_max_limit,
        "strict_agentic_protocol": not args.no_strict_agentic_protocol,
        "recent_dialogue_mode": args.recent_dialogue,
        "recent_dialogue_k": args.recent_dialogue_k,
        "memory_id_alias": getattr(args, "memory_id_alias", True),
    }
    # Newer optional knobs (v2_2+): thread only when explicitly passed so the spec
    # value holds otherwise (avoids clobbering with a baseline default).
    if getattr(args, "search_limit_mode", None) is not None:
        runtime_overrides["search_limit_mode"] = args.search_limit_mode
    if getattr(args, "max_searches_per_event", None) is not None:
        runtime_overrides["max_searches_per_event"] = int(args.max_searches_per_event)

    built = build_harness(
        args.harness_version,
        mode="eval",
        answerer=answerer,
        fewshot=getattr(args, "fewshot_examples", False),
        reward_overrides={"exclude_categories": exclude_categories},
        runtime_overrides=runtime_overrides,
    )

    # disable_thinking on the new stack: build the chat parser explicitly and hand it
    # to OpenAIEngine (replaces the old config={"rllm":{"disable_thinking":...}} that
    # AgentExecutionEngine consumed). Only injects an empty <think></think> generation
    # prefix when disable_thinking=True; default False keeps the clean prompt for 4B.
    chat_parser = ChatTemplateParser.get_parser(tokenizer, disable_thinking=disable_thinking)

    # Live PROMPT_TRUNCATION probe (opt-in via --dump-truncations, default ON). Uses
    # the SAME tokenizer + chat parser the engine measures with so its over-budget
    # verdict matches the engine's; per_step_dump_cap=0 → dump every truncation (eval
    # runs once, no per-step disk pressure). The workflow calls it one turn before the
    # engine's own max_prompt_length check.
    truncation_probe = None
    if getattr(args, "dump_truncations", True) and output_dir is not None:
        from uni_mem.eval.truncation_probe import TruncationProbe

        truncation_probe = TruncationProbe(
            output_dir=output_dir,
            max_prompt_length=args.max_prompt_length,
            tokenizer=tokenizer,
            chat_parser=chat_parser,
            per_step_dump_cap=0,
        )

    # workflow_args: project the harness exactly as the RL entry does, then add the
    # eval-only probe. mem0_config=None → the in-process env reuses the class-level
    # Mem0Factory configured in main() (the env skips its own configure when
    # Mem0Factory.is_configured(), agentic_memory_env.py:414); eval is single-process,
    # unlike the Ray-actor training path that must plumb mem0_config through.
    workflow_args = build_workflow_args(built, mem0_config=None, max_steps=args.max_steps)
    workflow_args["truncation_probe"] = truncation_probe
    if env_overrides:
        workflow_args["env_args"] = {**workflow_args["env_args"], **env_overrides}
    if env_class is not None:
        workflow_args["env_class"] = env_class

    # Rollout engine: OpenAIEngine against the policy vLLM OpenAI server. Passing a
    # tokenizer routes it through /v1/completions so ModelOutput.text is the verbatim
    # decode with <tool_call> intact — the surface the workflow parses (it must NOT
    # read the parsed .content, which the chat parser strips). enforce_max_prompt_length
    # defaults True → raises MAX_PROMPT_LENGTH_EXCEEDED past the budget, matching the
    # old eval's enforce_max_prompt_length=True truncation semantics.
    engine = OpenAIEngine(
        model=args.vllm_model,
        tokenizer=tokenizer,
        chat_parser=chat_parser,
        base_url=args.vllm_base_url,
        api_key=args.vllm_api_key,
        max_prompt_length=args.max_prompt_length,
        max_response_length=args.max_response_length,
        sampling_params={"temperature": args.temperature, "top_p": 1.0},
    )

    wfe = UnifiedWorkflowEngine(
        workflow_cls=MemoryAgentWorkflow,
        workflow_args=workflow_args,
        rollout_engine=engine,
        config=None,  # no verl DataProto config on the inference path
        store=None,  # eval has no cross-episode global_step channel
        n_parallel_tasks=args.parallel,
        retry_limit=1,
        # Eval robustness: a single episode that fails permanently must not abort the
        # whole run (the old AgentExecutionEngine skipped bad trajectories too). The
        # workflow catches in-run errors into an ERROR Episode via
        # run_with_termination_handling; this covers anything above that. A failed task
        # yields an ERROR Episode (empty trajectories when it died pre-commit), which
        # _episodes_to_trajectories drops and _aligned_run_ids keeps task-aligned.
        raise_on_error=False,
    )
    return wfe, built


# --------------------------------------------------------------------- rollout


def _episodes_to_trajectories(episodes: list[Any], tasks: list[dict]) -> list[Any]:
    """Flatten ``list[Episode]`` → ``list[Trajectory]`` with ``task`` attached.

    ``UnifiedWorkflowEngine`` sets ``episode.task`` but leaves ``trajectory.task``
    None (``postprocess_episode`` only stamps the episode), while
    ``report.build_eval_records`` + the diagnostics helpers read ``traj.task``.
    ``MemoryAgentWorkflow`` commits exactly one trajectory per episode, so a healthy
    run yields one trajectory per task, positionally aligned to the input tasks
    (execute_tasks pre-allocates results in input order). A FAILED task (with
    ``raise_on_error=False``) returns an ERROR ``Episode`` whose ``collect_trajectories``
    is empty when it died before committing any step — that task contributes zero
    trajectories, so the returned list can be SHORTER than ``tasks``. The primary
    J-score path tolerates this (``build_eval_records`` reads ``traj.task`` per
    trajectory, self-aligned); the run_id-by-position consumers must NOT — see
    ``_aligned_run_ids``. Pure — locally testable with shim Episodes.
    """
    trajectories: list[Any] = []
    for ep, task in zip(episodes, tasks):
        # Defensive: with raise_on_error=False every slot is normally an (possibly
        # ERROR) Episode, never None — but guard anyway so a future engine change that
        # leaves a None slot can't crash the flatten.
        if ep is None:
            logger.warning(
                "No episode for task conversation_id=%s; skipping.",
                task.get("conversation_id"),
            )
            continue
        ep_task = getattr(ep, "task", None) or task
        for tr in getattr(ep, "trajectories", None) or []:
            tr.task = ep_task
            trajectories.append(tr)
    return trajectories


def _aligned_run_ids(trajectories: list[Any], tasks: list[dict]) -> list[str | None]:
    """Recover each task's mem0 run_id, index-aligned to ``tasks`` (one per task).

    The mem0-aligned pass and the run manifest consume run_ids by POSITION
    (``_mem0_aligned_records`` / ``_write_run_manifest`` both ``zip(tasks, run_ids)``),
    so the list must stay ``len(tasks)`` long in task order. A task whose episode
    committed zero trajectories (env.reset failure, or a first-prompt
    MAX_PROMPT_LENGTH_EXCEEDED before any Step) is simply absent from
    ``trajectories`` — a positional ``_run_ids_from_trajectories(trajectories)`` would
    be short + shifted and mis-pair every later task with the wrong conversation's
    store. So recover run_ids per trajectory, then re-project onto ``tasks`` order
    keyed by conversation_id (None for any dropped task, which both positional
    consumers skip via their ``if run_id`` guards).
    """
    rid_by_conv: dict[str, str | None] = {}
    for tr, rid in zip(trajectories, legacy._run_ids_from_trajectories(trajectories)):
        conv = str((getattr(tr, "task", None) or {}).get("conversation_id", ""))
        # First non-None wins (defensive against duplicate conversation_ids); pairing
        # always stays WITHIN the same conversation, never across conversations.
        if conv not in rid_by_conv or (rid and not rid_by_conv[conv]):
            rid_by_conv[conv] = rid
    return [rid_by_conv.get(str(t.get("conversation_id", ""))) for t in tasks]


def _run_rollout(wfe: Any, tasks: list[dict]) -> list[Any]:
    """Drive the workflow engine over all tasks; return trajectory-shaped objects.

    is_validation=True selects the full QA pool (via the workflow's _stamp_qa_fields),
    preserving the legacy eval contract that ``sampled_qa == qa_pairs`` in order so the
    per-QA metadata stays index-aligned with ``task["qa_pairs"]``.
    """
    task_ids = [str(t.get("conversation_id", i)) for i, t in enumerate(tasks)]
    episodes = asyncio.run(wfe.execute_tasks(tasks, task_ids=task_ids, is_validation=True))
    return _episodes_to_trajectories(episodes, tasks)


# ------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    configure_eval_logging()
    args = legacy.parse_args(argv)

    from uni_mem.utils.mem0_config import reject_shared_mem0_pool_in_standalone_eval

    reject_shared_mem0_pool_in_standalone_eval("uni_mem.eval.run_eval")

    from uni_mem.eval.llm_judge import JudgeClient, run_judge
    from uni_mem.eval.report import build_eval_records, write_outputs
    from uni_mem.eval.trajectory_dump import dump_trajectories
    from uni_mem.tools.mem0_factory import Mem0Factory
    from uni_mem.utils import progress
    from uni_mem.utils.mem0_config import configure_mem0, overrides_from_args

    # 1. Mem0 setup — class-level state; must happen before any env construction (the
    # in-process workflow envs read it via Mem0Factory.is_configured()).
    configure_mem0(
        use_mock=args.use_mock_mem0,
        config_yaml_path=args.mem0_config,
        overrides=overrides_from_args(args),
    )

    # 1b. Connectivity preflight — probe every external service (policy vLLM,
    # answerer/judge relay, embedder, qdrant) BEFORE the engine spins up.
    if not args.skip_preflight:
        from uni_mem.utils.preflight import run_eval_preflight

        if not run_eval_preflight(args, logger=logger):
            logger.error(
                "Preflight failed — fix the dead service(s) above, or pass "
                "--skip-preflight to run anyway."
            )
            return 2

    # 2. Tasks.
    tasks = legacy._load_tasks(args.dataset, args.split, args.max_tasks)
    logger.info("Loaded %d tasks from %s/%s", len(tasks), args.dataset, args.split)

    # 3. Engine + execute. output_dir is resolved BEFORE the engine so the live
    # truncation probe knows where to dump over-budget events as they happen.
    output_dir = args.output_dir or legacy._default_output_dir(args)
    cfg_path = legacy._write_run_config(output_dir, args, argv)
    logger.info("Wrote run config to %s", cfg_path)
    wfe, built = _build_workflow_engine(args, output_dir=output_dir)

    # Version stamp: drop the harness manifest (version + spec_hash + bake params)
    # next to the eval outputs so every J-score traces back to a harness version.
    from uni_mem.harness import manifest as harness_manifest

    manifest_path = harness_manifest.write_manifest(output_dir, built.manifest())
    logger.info("Wrote harness manifest to %s", manifest_path)

    # Defer per-episode store teardown so the mem0-aligned pass can re-search each
    # agent-built store after the rollout. The workflow's own per-episode _safe_cleanup
    # becomes a no-op while deferred (Mem0Factory.cleanup respects _defer_cleanup);
    # cleanup_all() runs in finally.
    if args.mem0_aligned_pass:
        Mem0Factory.set_defer_cleanup(True)

    exclude_for_report = legacy._parse_exclude_categories(args.exclude_categories)

    # Live progress: arm the shared tracker (the envs feed it during the rollout) and
    # start a daemon heartbeat that logs one consolidated line per interval.
    prog_stop = None
    if args.progress_interval > 0:
        progress.enable(len(tasks))
        try:
            from uni_mem.environments import agentic_memory_env as _aenv

            if _aenv.progress is not progress:
                logger.warning(
                    "[progress] env and run_eval use DIFFERENT progress modules -- "
                    "heartbeat will show 0 running. Check for a duplicate rl4memory "
                    "on sys.path / stale install."
                )
        except Exception as _e:  # noqa: BLE001 — diagnostics must never break the run
            logger.info("[progress] singleton identity check skipped: %r", _e)
        prog_stop = progress.start_heartbeat(args.progress_interval, logger)

    try:
        trajectories = _run_rollout(wfe, tasks)
        logger.info("Got %d trajectories", len(trajectories))
        if args.progress_interval > 0:
            logger.info("Rollout complete — %s", progress.format_line())
        if prog_stop is not None:
            prog_stop()

        # Optional trajectory dump lands in the same output dir.
        if args.dump_trajectories:
            traj_dir = output_dir / "trajectories"
            dump_trajectories(trajectories, traj_dir)
            logger.info("Wrote trajectory dump to %s", traj_dir)

        # 4. Agentic-policy records (full-agent behavior).
        records = build_eval_records(trajectories)
        for r in records:
            r.harness_version = args.harness_version
        abnormal_event_summary: dict[str, Any] = legacy._agentic_abnormal_event_stats(trajectories)
        legacy._annotate_records_with_abnormal_events(records, abnormal_event_summary)
        logger.info(
            "Agentic abnormal event ends: total=%d affected_trajectories=%d by_reason=%s",
            abnormal_event_summary.get("total", 0),
            abnormal_event_summary.get("affected_trajectories", 0),
            abnormal_event_summary.get("by_reason", {}),
        )
        logger.info("Built %d eval records (flattened across tasks)", len(records))

        # 4b. Optional mem0-aligned records (memory-store quality) over the same store.
        mem0_records: list[Any] = []
        mem0_failures = 0
        run_ids: list[str | None] = []
        if args.mem0_aligned_pass:
            run_ids = _aligned_run_ids(trajectories, tasks)
            logger.info(
                "mem0-aligned pass: recovered %d/%d run_ids",
                sum(1 for r in run_ids if r), len(run_ids),
            )
            mem0_answerer = _answerer_from_args(args, memory_time_field="created_at")
            mem0_records, mem0_failures = legacy._mem0_aligned_records(
                tasks, run_ids,
                answerer=mem0_answerer,
                top_k=args.mem0_aligned_top_k,
                exclude_categories=exclude_for_report,
                max_pred_len=args.max_pred_len,
                qa_concurrency=args.mem0_aligned_concurrency,
            )
            for r in mem0_records:
                r.harness_version = args.harness_version
            logger.info(
                "mem0-aligned pass built %d records (answerer_failures=%d)",
                len(mem0_records), mem0_failures,
            )

        # 5. Optional LLM-judge — applied to whichever record sets exist.
        judge = None
        if args.judge == "gpt-4o":
            judge = JudgeClient(
                model=args.judge_model,
                concurrency=args.judge_concurrency,
                base_url=args.judge_base_url,
                api_key=args.judge_api_key,
                mode=args.judge_mode,
            )

        excluded_cats = {str(c) for c in exclude_for_report}

        def _maybe_judge(recs: list[Any], label: str) -> list[Any]:
            if judge is None or not recs:
                return recs
            to_judge, skipped = legacy._partition_records_for_judge(recs, excluded_cats)
            for r in skipped:
                r.is_correct_judge = None
                r.judge_text = "skipped: excluded category"
            if to_judge:
                asyncio.run(run_judge(to_judge, judge, skip_em_one=args.judge_skip_em_one))
            judged = sum(1 for r in recs if r.is_correct_judge is not None)
            logger.info(
                "Judged %d/%d %s records with %s (mode=%s; skipped %d excluded-cat)",
                judged, len(recs), label, args.judge_model, args.judge_mode, len(skipped),
            )
            return recs

        records = _maybe_judge(records, "agentic")
        if args.mem0_aligned_pass:
            mem0_records = _maybe_judge(mem0_records, "mem0-aligned")

        # 6. Output.
        base_metadata = {
            "dataset": args.dataset,
            "split": args.split,
            "model": args.vllm_model,
            "judge": args.judge,
            "disable_thinking": legacy._resolve_disable_thinking(args),
            "n_tasks": len(tasks),
            "excluded_categories": sorted(exclude_for_report),
            "harness_version": args.harness_version,
            "retrieval_mode": "policy",
            "answerer": "external" if args.external_answerer else "self",
            "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            # Provenance: this run was produced by the rllm-main unified inference path.
            "framework": "rllm-main",
        }
        base_metadata.update(legacy._agentic_diagnostics_metadata(trajectories))
        base_metadata.update(legacy._abnormal_event_metadata(abnormal_event_summary))

        if args.mem0_aligned_pass:
            ap_paths = write_outputs(
                records, output_dir / "agentic_policy",
                title=f"{args.dataset}/{args.split} — agentic policy retrieval",
                metadata={**base_metadata, "source": "agentic_policy", "n_records": len(records)},
                exclude_categories=[str(c) for c in exclude_for_report],
            )
            logger.info("Wrote %s and %s", *ap_paths)
            ma_paths = write_outputs(
                mem0_records, output_dir / "mem0_aligned",
                title=f"{args.dataset}/{args.split} — mem0-aligned retrieval (top_k={args.mem0_aligned_top_k})",
                metadata={
                    **base_metadata,
                    "source": "mem0_aligned",
                    "retrieval": "original_question_topk",
                    "top_k": args.mem0_aligned_top_k,
                    "answerer_model": args.answerer_model,
                    "answerer_time_field": "created_at",
                    "n_records": len(mem0_records),
                    "n_answerer_failures": mem0_failures,
                },
                exclude_categories=[str(c) for c in exclude_for_report],
            )
            logger.info("Wrote %s and %s", *ma_paths)
            if args.keep_store:
                manifest_path = legacy._write_run_manifest(output_dir, tasks, run_ids, args)
                logger.info("Wrote %s; stores kept (no cleanup).", manifest_path)
        else:
            paths = write_outputs(
                records, output_dir,
                title=f"{args.dataset}/{args.split} evaluation",
                metadata={**base_metadata, "n_records": len(records)},
                exclude_categories=[str(c) for c in exclude_for_report],
            )
            logger.info("Wrote %s and %s", *paths)
    finally:
        if prog_stop is not None:
            prog_stop()  # idempotent — ensures the heartbeat dies even on exception.
        if args.mem0_aligned_pass:
            Mem0Factory.set_defer_cleanup(False)
            if not args.keep_store:
                Mem0Factory.cleanup_all()
                logger.info("Cleaned up all deferred run_id stores.")

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
