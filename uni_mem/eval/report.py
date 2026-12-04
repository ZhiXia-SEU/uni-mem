"""Per-category aggregation + markdown rendering for Phase 5 evaluation.

Data flow::

    list[Trajectory]                       # output of AgentExecutionEngine.execute_tasks
        │ build_eval_records
        ▼
    list[EvalRecord]                       # one per QA, flattened across tasks
        │ run_judge   (optional, in llm_judge.py)
        ▼
    list[EvalRecord]   (with is_correct_judge filled)
        │ aggregate_by_category
        ▼
    dict[category -> CategoryStats]
        │ render_markdown / write_outputs
        ▼
    report.md + records.json on disk

Position-alignment contract (set by ``run_eval.py`` via ``qa_sample_size=10**9``):
    trajectory.task["qa_pairs"][i]   ↔   metadata["per_qa_f1"][i]
                                     ↔   metadata["per_qa_em"][i]
                                     ↔   metadata["extracted_answers"][i]

If the lengths disagree (defensive: a defective trajectory or an env that fell
back to sampling), the trajectory is skipped with a warning. We do not best-effort
align by index because that risks scrambling category attribution.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)


@dataclass
class EvalRecord:
    conversation_id: str
    qa_index: int
    category: str
    question: str
    reference: list[str]
    pred_extracted: str
    pred_raw: str
    f1: float
    em: float
    is_correct_judge: bool | None = None
    judge_text: str | None = None
    # Resolved LoCoMo evidence transcript (from prepare_locomo.py). Used by the
    # mem0-aligned ``with_evidence`` judge variant. Empty string is fine — the
    # judge renders it as "(no evidence available)".
    evidence_text: str = ""
    # Memories returned by ``memory.search`` for this QA, kept only as the
    # fields useful for offline retrieval debugging:
    # ``{"id", "memory", "score", "metadata"}``. Empty list when the eval
    # path has no retrieval step (e.g. full-context baseline) or when search
    # failed and was swallowed.
    retrieved_memories: list[dict] = field(default_factory=list)
    # Per-QA retrieval diagnostics for the agent path (empty on baseline, which
    # uses the original question at a fixed top_k). ``search_queries`` is the list
    # of query strings the policy issued for this QA (one episode QA can fire
    # several searches → list[str]); ``top_k`` is the matching list of effective
    # result caps. Both empty when the path has no policy-issued search.
    search_queries: list[str] = field(default_factory=list)
    top_k: list[int] = field(default_factory=list)
    # Agentic event-end diagnostics injected by run_eval after records are
    # built. ``query_abnormal_event_end_reasons`` is QA-local; ingest-stage
    # abnormal ends are represented only in the conversation-level counts.
    query_abnormal_event_end_reasons: list[str] = field(default_factory=list)
    conversation_abnormal_event_end_counts: dict[str, int] = field(default_factory=dict)
    # Harness version this record was produced under (E4 version stamp). Stamped
    # by run_eval after build_eval_records; lets every J-score trace back to a
    # harness version. Empty for legacy/structured records that predate the
    # harness package.
    harness_version: str = ""
    # ---------------------------------------------------------------- evidence hit
    # Filled only by ``run_eval_search_quality.py`` (all other entries leave the
    # defaults, so records.json shape is unchanged for them). The question:
    # "did the memory set actually submitted to the answerer carry the annotated
    # evidence?" — measured at INGEST-CHUNK granularity, because ``chunk_idx`` is
    # the finest provenance a memory carries (a memory is written while reading
    # one chunk; it has no per-turn id).
    #
    # ``evidence_ids`` is the raw LoCoMo annotation (``["D1:9", "D1:11"]``) and
    # ``n_evidence_ids`` its count; ``evidence_chunks`` is those ids mapped through
    # ``build_dia_to_chunk_index`` to owning chunks. The two are kept side by side
    # ON PURPOSE: when several evidence turns land in the SAME chunk they collapse
    # into one hit unit, so ``len(evidence_chunks) < n_evidence_ids`` is the
    # signature of a merged denominator — visible instead of silently inflating
    # the rate.
    evidence_ids: list[str] = field(default_factory=list)
    n_evidence_ids: int = 0
    evidence_chunks: list[int] = field(default_factory=list)
    # Chunks present in the memory set actually handed to the answerer for this QA.
    # How it is resolved differs per pass, because they carry different provenance:
    # the mem0-aligned pass reads each memory's ``metadata.chunk_idx`` directly,
    # while the agentic pass cannot (``MemorySearchTool`` strips ``metadata``) and
    # uses the env's R probe instead; the evidence-overlay pass is the union of
    # both, since its set is the agentic base plus raw store rows.
    retrieved_chunks: list[int] = field(default_factory=list)
    # |evidence_chunks ∩ retrieved_chunks| and its rate over |evidence_chunks|.
    # ``evidence_hit_rate is None`` ⟺ no gold chunk could be resolved (unannotated
    # QA, or evidence pointing outside the truncated conversation) — those QAs are
    # EXCLUDED from the mean rather than counted as a 0.
    evidence_hit_count: int = 0
    evidence_hit_rate: float | None = None
    # ---------------------------------------------------- evidence hit (lineage)
    # The SAME set resolution but via ``chunk_lineage`` (the accumulated chunks a
    # memory was created from OR re-edited from) instead of the single ``chunk_idx``.
    # On the t3/t4 oracle passes these are populated by ``_fill_evidence_hit`` via
    # the ``lineage_chunks`` argument; the gap between ``evidence_hit_rate`` (single
    # value, the known under-count) and ``evidence_hit_lineage_rate`` is the direct
    # read of how much update-overwrite suppresses the metric. Declared as real
    # dataclass fields so ``asdict`` serializes them into records.json (a temporary
    # runtime attribute would be dropped by ``dataclasses.asdict``).
    lineage_chunks: list[int] = field(default_factory=list)
    evidence_hit_lineage_count: int = 0
    evidence_hit_lineage_rate: float | None = None


@dataclass
class CategoryStats:
    n: int
    avg_f1: float
    avg_em: float
    judge_acc: float | None  # None if no record in this bucket was judged
    judged_n: int


# ---------------------------------------------------------- build records


def _final_step_metadata(traj: Any) -> dict[str, Any] | None:
    """Pull the metadata dict that ``MemoryEnv._finish`` surfaces on the terminal step.

    Returns None if the trajectory has no steps or no recognizable terminal info.
    """
    steps = getattr(traj, "steps", None) or []
    if not steps:
        return None
    final = steps[-1]
    info = getattr(final, "info", None) or {}
    md = info.get("metadata") if isinstance(info, dict) else None
    if isinstance(md, dict):
        return md
    return None


def _coerce_reference(answer_field: Any) -> list[str]:
    if answer_field is None:
        return []
    if isinstance(answer_field, list):
        return [str(a) for a in answer_field]
    return [str(answer_field)]


def build_eval_records(trajectories: Iterable[Any]) -> list[EvalRecord]:
    """Flatten a list of trajectories into per-QA EvalRecord rows.

    Length-mismatch trajectories are skipped with a logger.warning (not raised);
    the eval should still emit a partial report rather than crash on one bad row.
    """
    out: list[EvalRecord] = []
    for traj in trajectories:
        task = getattr(traj, "task", None) or {}
        qa_pairs = task.get("qa_pairs") or []
        conversation_id = task.get("conversation_id", "")

        md = _final_step_metadata(traj)
        if md is None:
            logger.warning(
                "Trajectory %r has no terminal metadata; skipping (conversation_id=%s)",
                getattr(traj, "uid", "?"),
                conversation_id,
            )
            continue

        per_f1 = md.get("per_qa_f1") or []
        per_em = md.get("per_qa_em") or []
        extracted = md.get("extracted_answers") or []
        # Raw (pre-extraction) prose answers, surfaced by memory_reward_fn parallel
        # to extracted_answers. Used to set pred_raw to the true answer prose so the
        # LLM judge scores it instead of the date-collapsed extract_answer form. Read
        # defensively and index by position; fall back to extracted when absent/short.
        raw_answers = md.get("raw_answers") or []
        # Per-QA retrieval diagnostics (agent path). Optional — empty on the
        # structured/baseline paths. Read defensively and index by position; only
        # use an entry when the list is full-length, else fall back to empty so a
        # short/absent list never throws or misaligns.
        per_retrieved = md.get("per_qa_retrieved_memories") or []
        per_queries = md.get("per_qa_search_queries") or []
        per_top_k = md.get("per_qa_top_k") or []

        # Use answers passed back through reward_fn metadata; fall back to "" if missing.
        # We rely on positional alignment (set by qa_sample_size=10**9 in run_eval.py).
        # If lengths disagree the trajectory is suspect — skip it and log.
        n = len(qa_pairs)
        if not (len(per_f1) == len(per_em) == len(extracted) == n):
            logger.warning(
                "Length mismatch on conversation_id=%s: qa_pairs=%d per_f1=%d "
                "per_em=%d extracted=%d — skipping trajectory.",
                conversation_id,
                n,
                len(per_f1),
                len(per_em),
                len(extracted),
            )
            continue

        # qa_answers (raw, pre-extraction) is surfaced by memory_reward_fn as
        # md["raw_answers"], full-length and index-aligned with extracted_answers.
        # We use it for pred_raw so the report and the LLM judge see the true answer
        # prose, not the date-collapsed extracted form. When absent (short list, or
        # an older trajectory / a path that emits no raw_answers) pred_raw falls back
        # to the extracted value so nothing throws or misaligns.
        #
        # Retrieval-diagnostic lists are filled only when full-length (agent path);
        # a short/absent list (structured/baseline) yields empty per-record values
        # rather than risking a positional misalignment.
        retr_ok = len(per_retrieved) == n
        queries_ok = len(per_queries) == n
        top_k_ok = len(per_top_k) == n
        raw_ok = len(raw_answers) == n
        for i, qa in enumerate(qa_pairs):
            out.append(
                EvalRecord(
                    conversation_id=str(conversation_id),
                    qa_index=i,
                    category=str(qa.get("category", "unknown")),
                    question=str(qa.get("question", "")),
                    reference=_coerce_reference(qa.get("answer")),
                    pred_extracted=str(extracted[i]),
                    pred_raw=str(raw_answers[i]) if raw_ok else str(extracted[i]),
                    f1=float(per_f1[i]),
                    em=float(per_em[i]),
                    evidence_text=str(qa.get("evidence_text", "") or ""),
                    retrieved_memories=list(per_retrieved[i]) if retr_ok else [],
                    search_queries=[str(q) for q in per_queries[i]] if queries_ok else [],
                    top_k=[int(k) for k in per_top_k[i]] if top_k_ok else [],
                )
            )
    return out


# ---------------------------------------------------------- aggregate


def aggregate_by_category(
    records: Iterable[EvalRecord],
    *,
    exclude_categories: Iterable[str] | None = None,
) -> dict[str, CategoryStats]:
    """Bucket records by ``category`` and compute mean F1/EM/judge_acc per bucket.

    ``judge_acc`` is only computed over records where ``is_correct_judge is not None``.
    If no record in a bucket was judged, ``judge_acc=None`` (rendered as "—" in markdown).

    The pseudo-bucket ``"__overall__"`` is added for the all-records mean. When
    ``exclude_categories`` is set (e.g. ``{"5"}`` for LoCoMo adversarial QAs),
    those buckets are dropped *and* excluded from the overall mean. This is the
    mem0-aligned default for LoCoMo.
    """
    excluded = {str(c) for c in (exclude_categories or [])}
    buckets: dict[str, list[EvalRecord]] = {}
    overall_records: list[EvalRecord] = []
    for r in records:
        cat = str(r.category)
        if cat in excluded:
            continue
        buckets.setdefault(cat, []).append(r)
        overall_records.append(r)
    if overall_records:
        buckets["__overall__"] = overall_records

    out: dict[str, CategoryStats] = {}
    for cat, rs in buckets.items():
        n = len(rs)
        avg_f1 = sum(r.f1 for r in rs) / n
        avg_em = sum(r.em for r in rs) / n
        judged = [r for r in rs if r.is_correct_judge is not None]
        judge_acc: float | None
        if judged:
            judge_acc = sum(1.0 for r in judged if r.is_correct_judge) / len(judged)
        else:
            judge_acc = None
        out[cat] = CategoryStats(
            n=n, avg_f1=avg_f1, avg_em=avg_em, judge_acc=judge_acc, judged_n=len(judged)
        )
    return out


# ---------------------------------------------------------- render


def _fmt(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}"


def _fmt_opt(x: float | None, digits: int = 4) -> str:
    return _fmt(x, digits) if x is not None else "—"


def render_markdown(
    stats: dict[str, CategoryStats],
    *,
    title: str = "Evaluation Report",
    metadata: dict[str, Any] | None = None,
) -> str:
    """Render a human-readable per-category markdown table.

    Categories sorted alphabetically; ``__overall__`` always last as a separate row.
    The headline metric is ``judge_acc`` (mem0 J-score) when judge ran; F1/EM
    are kept as auxiliary columns for diagnostics.
    """
    lines: list[str] = [f"# {title}", ""]
    if metadata:
        for k, v in metadata.items():
            lines.append(f"- **{k}**: {v}")
        lines.append("")

    overall = stats.get("__overall__")
    if overall is not None and overall.judge_acc is None:
        lines.append(
            "> ⚠️ Headline metric is `judge_acc` (mem0 J-score). Re-run with "
            "`--judge gpt-4o` to populate it; F1/EM alone are not comparable "
            "to the mem0 paper numbers."
        )
        lines.append("")

    lines.append("| category | n | judge_acc | judged_n | avg_f1 | avg_em |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    cats = sorted(c for c in stats.keys() if c != "__overall__")
    for cat in cats:
        s = stats[cat]
        lines.append(
            f"| {cat} | {s.n} | {_fmt_opt(s.judge_acc)} | {s.judged_n} | "
            f"{_fmt(s.avg_f1)} | {_fmt(s.avg_em)} |"
        )
    if overall is not None:
        lines.append(
            f"| **overall** | **{overall.n}** | **{_fmt_opt(overall.judge_acc)}** | "
            f"**{overall.judged_n}** | **{_fmt(overall.avg_f1)}** | **{_fmt(overall.avg_em)}** |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------- IO


def write_outputs(
    records: list[EvalRecord],
    output_dir: str | Path,
    *,
    title: str = "Evaluation Report",
    metadata: dict[str, Any] | None = None,
    exclude_categories: Iterable[str] | None = None,
) -> tuple[Path, Path]:
    """Persist records.json + report.md under ``output_dir``. Returns (records_path, report_path).

    ``exclude_categories`` (default ``None`` = no filter) drops the listed
    buckets from per-category stats and the overall mean. Callers reproducing
    mem0 LoCoMo paper numbers pass ``["5"]``; ``records.json`` still contains
    every record, only the report aggregation hides them.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    records_path = out / "records.json"
    report_path = out / "report.md"

    records_path.write_text(
        json.dumps([asdict(r) for r in records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    excluded = list(exclude_categories) if exclude_categories is not None else []
    final_metadata = dict(metadata or {})
    if excluded:
        final_metadata.setdefault("excluded_categories", excluded)
    final_metadata.setdefault("headline_metric", "judge_acc")

    stats = aggregate_by_category(records, exclude_categories=excluded)
    report_path.write_text(
        render_markdown(stats, title=title, metadata=final_metadata), encoding="utf-8"
    )

    return records_path, report_path
