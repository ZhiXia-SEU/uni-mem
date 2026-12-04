"""LoCoMo Mem0 baseline — no training, no rllm agent, no MemoryEnv.

Pipeline:
  1. Load ``locomo/test`` from DatasetRegistry (prepared by ``prepare_locomo``).
  2. For each conversation row:
       * fresh run_id
       * ``Mem0Factory.get_or_create(run_id)`` → real mem0.Memory (or MockMemory)
       * ingest: group turns by session_id → ``memory.add(messages=..., infer=True,
         run_id=..., metadata={"session_id", "session_date", "session_epoch"})``
         — chunked by ``--chunk-size`` turns, never crossing session boundaries
       * QA loop: filter out ``--exclude-categories`` (default cat=5), then
         ``memory.search(query=question, top_k=search_limit)`` → feed ``results``
         to ``ExternalAnswerer.synthesize(question, memories, reference_date)``
       * cleanup via ``Mem0Factory.cleanup(run_id)``
  3. Build ``EvalRecord`` per QA (reusing ``uni_mem/eval/report.py``), then run
     the mem0-aligned GPT-4o judge, write ``records.json`` + ``report.md``.

Defaults are aligned with mem0/memory-benchmarks/benchmarks/locomo/run.py:
chunk_size=1 (per-turn ingestion), top_k=200, exclude cat=5 (adversarial).
The headline metric is judge accuracy (J-score). F1/EM stay as auxiliary
columns for diagnostics.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..utils.logging_setup import configure_eval_logging
from ..utils.retry import retry_call

logger = logging.getLogger(__name__)

# System turns from prepare_locomo are rendered as "[Session N date: DATESTR]".
# Strip the wrapper so the raw date goes into mem0's metadata.
_SESSION_DATE_RE = re.compile(r"\[Session\s+\d+\s+date:\s*(?P<date>[^\]]+)\]", re.IGNORECASE)


def _parse_exclude_categories(spec: str) -> set[int]:
    """Parse ``"5"`` / ``"5,4"`` / ``""`` into a set of ints."""
    if not spec or not spec.strip():
        return set()
    out: set[int] = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            out.add(int(tok))
        except ValueError as e:
            raise ValueError(
                f"--exclude-categories expects comma-separated ints, got {tok!r}"
            ) from e
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoCoMo Mem0 baseline (no training).")
    p.add_argument("--dataset", choices=["locomo"], default="locomo")
    p.add_argument("--split", choices=["train", "test"], default="test")

    p.add_argument("--mem0-config", type=Path, default=None,
                   help="YAML mem0 config. Omit with --use-mock-mem0 for MockMemory.")
    p.add_argument("--use-mock-mem0", action="store_true",
                   help="Bypass real Mem0 + Qdrant; in-memory dict only. Smoke / dev.")

    from ..utils.mem0_config import add_mem0_override_args
    add_mem0_override_args(p)

    p.add_argument("--answerer-model", default="gpt-4o-mini",
                   help="OpenAI-compatible chat model used to synthesize final answers "
                        "(ANSWERER_SYSTEM_PROMPT, temperature=0).")
    p.add_argument("--answerer-base-url", default=None,
                   help="Defaults to $OPENAI_BASE_URL.")
    p.add_argument("--answerer-api-key", default=None,
                   help="Defaults to $OPENAI_API_KEY.")
    p.add_argument("--search-limit", type=int, default=200,
                   help="Top-k for memory.search per QA (mem0 official default 200).")
    p.add_argument("--chunk-size", type=int, default=1,
                   help="How many turns per memory.add call. 1 = per-turn (mem0 official "
                        "default); 2 = turn-pair; large (e.g. 100) = one add per session.")
    p.add_argument("--exclude-categories", default="5",
                   help="Comma-separated LoCoMo categories to drop (mem0 paper excludes "
                        "category 5 = adversarial). Empty string keeps all categories.")

    p.add_argument("--judge", choices=["gpt-4o", "none"], default="none",
                   help="Headline metric is judge accuracy — pass `gpt-4o` to compute it.")
    p.add_argument("--judge-model", default="gpt-4o-2024-11-20")
    p.add_argument("--judge-mode", choices=["with_evidence", "base"], default="with_evidence")
    p.add_argument("--judge-concurrency", type=int, default=8)
    p.add_argument("--judge-skip-em-one", action="store_true")
    p.add_argument("--judge-base-url", default=None)
    p.add_argument("--judge-api-key", default=None)

    p.add_argument("--max-tasks", type=int, default=-1, help="-1 for all tasks.")
    p.add_argument("--output-dir", type=Path, default=None)

    p.add_argument("--task-concurrency", type=int, default=4,
                   help="并发处理的 conversation 数。不同 run_id 之间独立（独立 Memory "
                        "实例 + 独立 SQLite history.db），并行安全。")
    p.add_argument("--qa-concurrency", type=int, default=4,
                   help="单 conversation 内并发执行 search+answerer 的 QA 数。同一 "
                        "Memory 实例只走只读 search 路径（embedding + qdrant 客户端 "
                        "均线程安全），与串行版本结果一致。若上机出现 race，把该值降到 1。")

    # Retry knobs for transient API errors (mem0 add/search and judge calls).
    # ExternalAnswerer keeps its own internal retry (5 / 30s) and is unaffected.
    p.add_argument("--retry-max-retries", type=int, default=10,
                   help="Retry budget for memory.add / memory.search / judge calls.")
    p.add_argument("--retry-backoff-initial", type=float, default=1.0)
    p.add_argument("--retry-backoff-max", type=float, default=60.0)
    return p.parse_args(argv)


def _default_output_dir(args: argparse.Namespace) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return Path("outputs/eval") / f"mem0_{args.dataset}_{args.split}_{ts}"


def _session_epoch(date_str: str) -> int | None:
    """Parse a LoCoMo session_N_date_time into Unix seconds (UTC).

    Returns None when the date can't be parsed — caller falls back to
    storing the raw string so the answerer can still rank by date.
    """
    if not date_str:
        return None
    from ..data.conversation_utils import parse_session_date

    parsed = parse_session_date(date_str)
    if parsed is None:
        return None
    return int(parsed.replace(tzinfo=timezone.utc).timestamp())


def _group_turns_by_session(
    conversation: list[dict],
) -> list[tuple[int, str, int | None, list[dict]]]:
    """Regroup flattened turns by session_id.

    Returns ``[(session_id, date_str, epoch_or_None, messages)]``. The new
    prepare_locomo / prepare_longmemeval shape carries ``date`` on every turn
    as a structured field — we read it directly. As a legacy fallback, if a
    ``role=="system"`` turn appears (older registered datasets), we parse its
    ``[Session N date: ...]`` content via ``_SESSION_DATE_RE`` and apply that
    date to subsequent turns lacking a ``date`` field.

    User/assistant turns are emitted as mem0 chat messages with a
    ``"<speaker>: <text>"`` content prefix (mirrors mem0/run.py:session_to_chunks).
    """
    sessions: dict[int, dict[str, Any]] = {}
    legacy_date: str = ""
    for turn in conversation:
        role = turn.get("role")
        content = turn.get("content", "")
        if role == "system":
            # Legacy fallback path: extract date from system marker content.
            m = _SESSION_DATE_RE.search(str(content))
            legacy_date = m.group("date").strip() if m else str(content).strip()
            continue
        sid = turn.get("session_id")
        if sid is None:
            continue
        sid = int(sid)
        date_str = str(turn.get("date") or legacy_date).strip()
        if sid not in sessions:
            sessions[sid] = {"date": date_str, "messages": []}
        elif not sessions[sid]["date"] and date_str:
            # First non-empty date wins (handles mixed turns where only some carry date).
            sessions[sid]["date"] = date_str
        speaker = (turn.get("speaker") or "").strip()
        text = str(content)
        prefixed = f"{speaker}: {text}" if speaker else text
        sessions[sid]["messages"].append({"role": role, "content": prefixed})
    return [
        (sid, sessions[sid]["date"], _session_epoch(sessions[sid]["date"]),
         sessions[sid]["messages"])
        for sid in sorted(sessions.keys())
    ]


def _ingest_conversation(
    memory: Any, run_id: str, conversation: list[dict], chunk_size: int = 1,
    *,
    retry_max_retries: int = 10,
    retry_backoff_initial: float = 1.0,
    retry_backoff_max: float = 60.0,
) -> int:
    """Push a LoCoMo conversation into mem0 in fixed-size chunks. Returns #add calls.

    Mem0's official memory-benchmarks/benchmarks/locomo/run.py chunks the
    conversation into per-turn messages by default (CHUNK_SIZE=1) so that
    ``infer=True``'s fact-extraction + add/update/noop dedup LLM runs once per
    chunk. Larger chunks = fewer but more-contextual adds; smaller chunks =
    more add calls but more granular dedup.

    Chunks never span sessions (each session starts a fresh chunk), so the
    ``metadata={session_id, session_date, created_at}`` stays 1-1 with chunk
    membership.

    The session epoch is injected into ``metadata["created_at"]`` as an
    ISO-8601 string so mem0ai's per-memory ``created_at`` (see
    ``mem0/memory/main.py:812-813``: "if created_at not in mem_metadata:
    mem_metadata[created_at] = datetime.now(...)") becomes the session date
    instead of the ingestion wall-clock. Without this, every memory in a
    conversation gets stamped with the same ingestion-time date and cat=2
    (temporal) questions go from ~0.7 J-score to ~0.15. The reference
    implementation (memory-benchmarks/benchmarks/locomo/run.py:340) uses
    ``timestamp=session_epoch``, but that's their HTTP client
    ``Mem0Client.add`` translating to a payload field — mem0ai 2.x's local
    ``Memory.add`` is keyword-only and does NOT accept ``timestamp=``, so
    metadata is the only viable channel.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    n = 0
    for sid, date_str, epoch, messages in _group_turns_by_session(conversation):
        if not messages:
            continue
        metadata: dict[str, Any] = {"session_id": sid, "session_date": date_str}
        if epoch is not None:
            metadata["created_at"] = datetime.fromtimestamp(
                epoch, tz=timezone.utc
            ).isoformat()
        for start in range(0, len(messages), chunk_size):
            chunk = messages[start:start + chunk_size]
            add_kwargs: dict[str, Any] = {
                "messages": chunk,
                "run_id": run_id,
                "infer": True,
                "metadata": dict(metadata),
            }
            try:
                retry_call(
                    lambda kwargs=add_kwargs: memory.add(**kwargs),
                    max_retries=retry_max_retries,
                    backoff_initial=retry_backoff_initial,
                    backoff_max=retry_backoff_max,
                    logger=logger,
                    what=f"memory.add run_id={run_id} session={sid} chunk={start // chunk_size}",
                )
                n += 1
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "memory.add failed on run_id=%s session=%d chunk=%d after %d retries: %s",
                    run_id, sid, start // chunk_size, retry_max_retries, e,
                )
    return n


def _extract_results_list(search_output: Any) -> list[dict]:
    """Normalize mem0 search output to a plain list of {id, memory, score} dicts."""
    if isinstance(search_output, dict):
        results = search_output.get("results", [])
    elif isinstance(search_output, list):
        results = search_output
    else:
        results = []
    return [m for m in results if isinstance(m, dict)]


_MEMORY_RECORD_FIELDS = ("id", "memory", "score", "metadata")


def _compact_memory_for_records(m: dict) -> dict:
    """Keep only the fields useful for offline debugging of retrieval."""
    return {k: m[k] for k in _MEMORY_RECORD_FIELDS if k in m}


def _process_one_qa(
    qi: int,
    qa: dict,
    *,
    conv_id: str,
    run_id: str,
    memory: Any,
    answerer: Any,
    search_limit: int,
    reference_date: str,
    max_pred_len: int,
    retry_max_retries: int,
    retry_backoff_initial: float,
    retry_backoff_max: float,
) -> tuple[Any, int]:
    """Run one QA: search + synthesize + score. Returns (EvalRecord, failures_delta).

    ``failures_delta`` is 1 when the answerer raised after retries, else 0.
    """
    from .report import EvalRecord
    from ..utils.metrics import best_score, exact_match, f1_score

    question = str(qa.get("question", ""))
    qa_ref_date = str(qa.get("reference_date") or reference_date)
    try:
        cat_int = int(qa.get("category", 0))
    except (TypeError, ValueError):
        cat_int = 0
    try:
        search_out = retry_call(
            lambda: memory.search(
                query=question, filters={"run_id": run_id}, top_k=search_limit,
            ),
            max_retries=retry_max_retries,
            backoff_initial=retry_backoff_initial,
            backoff_max=retry_backoff_max,
            logger=logger,
            what=f"memory.search conv={conv_id} q#{qi}",
        )
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "memory.search failed on %s q#%d after %d retries: %s",
            conv_id, qi, retry_max_retries, e,
        )
        search_out = {"results": []}
    memories = _extract_results_list(search_out)
    failures_delta = 0
    try:
        raw_pred = answerer.synthesize(question, memories, reference_date=qa_ref_date)
    except Exception as e:  # noqa: BLE001
        logger.error(
            "answerer failed on %s q#%d (retries exhausted, F1 will be 0): %s",
            conv_id, qi, e,
        )
        failures_delta = 1
        raw_pred = ""
    extracted = (raw_pred or "")[:max_pred_len]
    gold_list = [str(a) for a in (qa.get("answer") or [])]
    f1 = best_score(extracted, gold_list, scorer=f1_score)
    em = best_score(extracted, gold_list, scorer=exact_match)
    record = EvalRecord(
        conversation_id=conv_id,
        qa_index=qi,
        category=str(cat_int),
        question=question,
        reference=gold_list,
        pred_extracted=extracted,
        pred_raw=str(raw_pred),
        f1=float(f1),
        em=float(em),
        evidence_text=str(qa.get("evidence_text", "") or ""),
        retrieved_memories=[_compact_memory_for_records(m) for m in memories],
    )
    return record, failures_delta


def _process_task(
    ti: int,
    total: int,
    task: dict,
    *,
    search_limit: int,
    answerer: Any,
    max_pred_len: int,
    chunk_size: int,
    exclude_categories: set[int],
    qa_concurrency: int,
    retry_max_retries: int,
    retry_backoff_initial: float,
    retry_backoff_max: float,
) -> tuple[list[Any], int]:
    """Process one conversation end-to-end. Returns (records_in_qa_order, failures).

    Ingest stays serial inside this function (mem0's add/update/noop dedup is
    not safe under concurrent ``add(infer=True)`` on the same Memory instance).
    The QA loop is parallelised via a per-task ``ThreadPoolExecutor`` — search
    is a read-only path and concurrent on the same Memory is safe in practice.
    """
    from ..tools.mem0_factory import Mem0Factory
    from concurrent.futures import ThreadPoolExecutor

    conv_id = str(task.get("conversation_id", ""))
    run_id = (
        f"baseline_{datetime.now(timezone.utc).strftime('%y%m%d_%H%M%S')}_"
        f"{ti}_{uuid.uuid4().hex[:12]}"
    )
    records: list[Any] = []
    failures = 0
    memory = Mem0Factory.get_or_create(run_id)
    try:
        logger.info("[%d/%d] conv=%s run_id=%s: ingesting (chunk_size=%d)...",
                    ti + 1, total, conv_id, run_id, chunk_size)
        n_adds = _ingest_conversation(
            memory, run_id, task.get("conversation", []), chunk_size=chunk_size,
            retry_max_retries=retry_max_retries,
            retry_backoff_initial=retry_backoff_initial,
            retry_backoff_max=retry_backoff_max,
        )
        logger.info("[%d/%d] conv=%s: %d memory.add calls", ti + 1, total, conv_id, n_adds)

        qa_pairs = task.get("qa_pairs") or []
        reference_date = str(task.get("reference_date") or "")
        kept: list[tuple[int, dict]] = []
        for qi, qa in enumerate(qa_pairs):
            try:
                cat_int = int(qa.get("category", 0))
            except (TypeError, ValueError):
                cat_int = 0
            if cat_int in exclude_categories:
                continue
            kept.append((qi, qa))

        if qa_concurrency <= 1 or len(kept) <= 1:
            for qi, qa in kept:
                rec, fd = _process_one_qa(
                    qi, qa,
                    conv_id=conv_id, run_id=run_id, memory=memory,
                    answerer=answerer, search_limit=search_limit,
                    reference_date=reference_date, max_pred_len=max_pred_len,
                    retry_max_retries=retry_max_retries,
                    retry_backoff_initial=retry_backoff_initial,
                    retry_backoff_max=retry_backoff_max,
                )
                records.append(rec)
                failures += fd
        else:
            qa_results: list[tuple[int, Any, int]] = []
            with ThreadPoolExecutor(max_workers=qa_concurrency) as qa_pool:
                fut_to_qi = {
                    qa_pool.submit(
                        _process_one_qa, qi, qa,
                        conv_id=conv_id, run_id=run_id, memory=memory,
                        answerer=answerer, search_limit=search_limit,
                        reference_date=reference_date, max_pred_len=max_pred_len,
                        retry_max_retries=retry_max_retries,
                        retry_backoff_initial=retry_backoff_initial,
                        retry_backoff_max=retry_backoff_max,
                    ): qi
                    for qi, qa in kept
                }
                for fut in fut_to_qi:
                    qi = fut_to_qi[fut]
                    rec, fd = fut.result()
                    qa_results.append((qi, rec, fd))
            qa_results.sort(key=lambda t: t[0])
            for _, rec, fd in qa_results:
                records.append(rec)
                failures += fd

        logger.info("[%d/%d] conv=%s: kept %d / %d QAs after category filter",
                    ti + 1, total, conv_id, len(kept), len(qa_pairs))
    finally:
        try:
            Mem0Factory.cleanup(run_id)
        except Exception as e:  # noqa: BLE001
            logger.warning("cleanup failed on run_id=%s: %s", run_id, e)
    return records, failures


def _run_inference(
    tasks: list[dict], search_limit: int, answerer: Any, max_pred_len: int,
    chunk_size: int = 1,
    exclude_categories: set[int] | None = None,
    *,
    task_concurrency: int = 1,
    qa_concurrency: int = 1,
    retry_max_retries: int = 10,
    retry_backoff_initial: float = 1.0,
    retry_backoff_max: float = 60.0,
) -> tuple[list[Any], int]:
    """Walk tasks in parallel and produce flat ``[EvalRecord]`` in (ti, qi) order.

    Per-task pipeline (ingest → QA loop → cleanup) lives in ``_process_task``;
    each task uses an isolated ``run_id`` so concurrent tasks share no mem0
    state. ``task_concurrency`` controls the outer pool, ``qa_concurrency``
    controls the inner per-task QA pool. Both default to 1 for caller-driven
    serial mode.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    excluded = exclude_categories or set()
    total = len(tasks)

    if task_concurrency <= 1 or total <= 1:
        records: list[Any] = []
        failures = 0
        for ti, task in enumerate(tasks):
            local, lf = _process_task(
                ti, total, task,
                search_limit=search_limit, answerer=answerer,
                max_pred_len=max_pred_len, chunk_size=chunk_size,
                exclude_categories=excluded, qa_concurrency=qa_concurrency,
                retry_max_retries=retry_max_retries,
                retry_backoff_initial=retry_backoff_initial,
                retry_backoff_max=retry_backoff_max,
            )
            records.extend(local)
            failures += lf
        return records, failures

    results_by_ti: dict[int, list[Any]] = {}
    failures = 0
    with ThreadPoolExecutor(max_workers=task_concurrency) as pool:
        futures = {
            pool.submit(
                _process_task, ti, total, task,
                search_limit=search_limit, answerer=answerer,
                max_pred_len=max_pred_len, chunk_size=chunk_size,
                exclude_categories=excluded, qa_concurrency=qa_concurrency,
                retry_max_retries=retry_max_retries,
                retry_backoff_initial=retry_backoff_initial,
                retry_backoff_max=retry_backoff_max,
            ): ti
            for ti, task in enumerate(tasks)
        }
        for fut in as_completed(futures):
            ti = futures[fut]
            local_records, lf = fut.result()
            results_by_ti[ti] = local_records
            failures += lf
    records = [r for ti in sorted(results_by_ti) for r in results_by_ti[ti]]
    return records, failures


def main(argv: list[str] | None = None) -> int:
    configure_eval_logging()
    args = parse_args(argv)

    from ..utils.mem0_config import reject_shared_mem0_pool_in_standalone_eval

    reject_shared_mem0_pool_in_standalone_eval("uni_mem.eval.run_mem0_baseline")

    from rllm.data import DatasetRegistry  # type: ignore

    from ..utils.external_answerer import ExternalAnswerer
    from ..utils.mem0_config import configure_mem0, overrides_from_args
    from .llm_judge import JudgeClient, run_judge
    from .report import write_outputs

    configure_mem0(
        use_mock=args.use_mock_mem0,
        config_yaml_path=args.mem0_config,
        overrides=overrides_from_args(args),
    )

    ds = DatasetRegistry.load_dataset(args.dataset, args.split)
    if ds is None:
        raise RuntimeError(
            f"Dataset {args.dataset!r}/{args.split!r} not registered. "
            f"Run `python -m uni_mem.data.prepare_{args.dataset}` first."
        )
    tasks = list(ds.get_data())
    if args.max_tasks > 0 and args.max_tasks < len(tasks):
        tasks = tasks[: args.max_tasks]
    logger.info("Loaded %d tasks from %s/%s", len(tasks), args.dataset, args.split)

    answerer = ExternalAnswerer(
        model=args.answerer_model,
        api_key=args.answerer_api_key,
        base_url=args.answerer_base_url,
    )

    exclude_categories = _parse_exclude_categories(args.exclude_categories)

    records, answerer_failures = _run_inference(
        tasks, args.search_limit, answerer, max_pred_len=200, chunk_size=args.chunk_size,
        exclude_categories=exclude_categories,
        task_concurrency=args.task_concurrency,
        qa_concurrency=args.qa_concurrency,
        retry_max_retries=args.retry_max_retries,
        retry_backoff_initial=args.retry_backoff_initial,
        retry_backoff_max=args.retry_backoff_max,
    )
    logger.info(
        "Built %d eval records (answerer_failures=%d, excluded_categories=%s)",
        len(records), answerer_failures, sorted(exclude_categories),
    )

    if args.judge == "gpt-4o" and records:
        judge = JudgeClient(
            model=args.judge_model,
            concurrency=args.judge_concurrency,
            base_url=args.judge_base_url,
            api_key=args.judge_api_key,
            mode=args.judge_mode,
            max_retries=args.retry_max_retries,
            backoff_initial=args.retry_backoff_initial,
            backoff_max=args.retry_backoff_max,
        )
        records = asyncio.run(run_judge(records, judge, skip_em_one=args.judge_skip_em_one))
        judged = sum(1 for r in records if r.is_correct_judge is not None)
        logger.info("Judged %d/%d records with %s (mode=%s)",
                    judged, len(records), args.judge_model, args.judge_mode)

    output_dir = args.output_dir or _default_output_dir(args)
    metadata = {
        "dataset": args.dataset,
        "split": args.split,
        "baseline": "mem0",
        "answerer_model": args.answerer_model,
        "search_limit": args.search_limit,
        "chunk_size": args.chunk_size,
        "excluded_categories": sorted(exclude_categories),
        "judge": args.judge,
        "judge_mode": args.judge_mode if args.judge != "none" else None,
        "n_tasks": len(tasks),
        "n_records": len(records),
        "n_answerer_failures": answerer_failures,
        "task_concurrency": args.task_concurrency,
        "qa_concurrency": args.qa_concurrency,
        "retry_max_retries": args.retry_max_retries,
        "retry_backoff_max": args.retry_backoff_max,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }
    # Aggregation also drops the excluded buckets so per-category and overall
    # numbers match the prompt-time filter.
    records_path, report_path = write_outputs(
        records, output_dir,
        title=f"Mem0 baseline — {args.dataset}/{args.split}",
        metadata=metadata,
        exclude_categories=[str(c) for c in exclude_categories],
    )
    logger.info("Wrote %s and %s", records_path, report_path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
