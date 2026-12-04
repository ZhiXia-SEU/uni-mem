"""Tests for ``rl4memory/eval/report.py``.

Pure-python tests — no rllm / openai / mem0 needed. We construct trajectory-shaped
``SimpleNamespace`` objects since the local shim's ``Trajectory`` lacks the ``task``
field (real rllm has it; see ``rllm/agents/agent.py:65-106``). Duck-typing in
``build_eval_records`` (uses ``getattr`` for ``task`` / ``steps``) keeps things
backward-compatible across both shapes.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from uni_mem.eval.report import (
    EvalRecord,
    aggregate_by_category,
    build_eval_records,
    render_markdown,
    write_outputs,
)


# ---------------------------------------------------------- helpers


def _mk_traj(
    *,
    conversation_id: str,
    qa_pairs: list[dict],
    per_f1: list[float],
    per_em: list[float],
    extracted: list[str],
    raw_answers: list[str] | None = None,
) -> SimpleNamespace:
    """Build a trajectory-shaped object with terminal info matching MemoryEnv._finish."""
    metadata = {
        "per_qa_f1": per_f1,
        "per_qa_em": per_em,
        "extracted_answers": extracted,
        "avg_f1": sum(per_f1) / max(len(per_f1), 1),
        "avg_em": sum(per_em) / max(len(per_em), 1),
    }
    if raw_answers is not None:
        metadata["raw_answers"] = raw_answers
    final_step = SimpleNamespace(
        info={
            "metadata": metadata,
            "truncated": False,
        },
        reward=sum(per_f1) / max(len(per_f1), 1),
        done=True,
    )
    return SimpleNamespace(
        uid=f"u_{conversation_id}",
        steps=[final_step],
        reward=final_step.reward,
        task={"conversation_id": conversation_id, "qa_pairs": qa_pairs, "data_source": "locomo"},
    )


def _qa(q: str, ans, cat: str) -> dict:
    return {"question": q, "answer": ans, "category": cat, "evidence": []}


# ---------------------------------------------------------- build_eval_records


def test_build_eval_records_happy_path():
    traj = _mk_traj(
        conversation_id="c1",
        qa_pairs=[
            _qa("Q1", "alpha", "single-hop"),
            _qa("Q2", ["bravo", "B"], "multi-hop"),
            _qa("Q3", "charlie", "single-hop"),
        ],
        per_f1=[1.0, 0.5, 0.0],
        per_em=[1.0, 0.0, 0.0],
        extracted=["alpha", "bra", "delta"],
    )
    records = build_eval_records([traj])

    assert len(records) == 3
    assert [r.qa_index for r in records] == [0, 1, 2]
    assert [r.category for r in records] == ["single-hop", "multi-hop", "single-hop"]
    assert records[1].reference == ["bravo", "B"]
    assert records[0].f1 == 1.0
    assert records[2].em == 0.0
    # All conversation_ids equal.
    assert {r.conversation_id for r in records} == {"c1"}


def test_build_eval_records_pred_raw_from_raw_answers():
    # When raw_answers is present, pred_raw is the true prose while pred_extracted
    # keeps the (possibly date-collapsed) extracted form. This is what lets the LLM
    # judge score the real answer instead of a bare date.
    traj = _mk_traj(
        conversation_id="c1",
        qa_pairs=[_qa("Q1", "electrical engineering project", "single-hop")],
        per_f1=[0.0],
        per_em=[0.0],
        extracted=["January 2023"],
        raw_answers=["Jolene worked on an electrical engineering project in January 2023"],
    )
    records = build_eval_records([traj])
    assert len(records) == 1
    assert records[0].pred_extracted == "January 2023"
    assert records[0].pred_raw == "Jolene worked on an electrical engineering project in January 2023"


def test_build_eval_records_pred_raw_falls_back_to_extracted_when_absent():
    # Older trajectories / structured-baseline paths emit no raw_answers → pred_raw
    # falls back to the extracted form so nothing throws or misaligns.
    traj = _mk_traj(
        conversation_id="c1",
        qa_pairs=[_qa("Q1", "alpha", "single-hop")],
        per_f1=[1.0],
        per_em=[1.0],
        extracted=["alpha"],
    )
    records = build_eval_records([traj])
    assert records[0].pred_raw == records[0].pred_extracted == "alpha"


def test_build_eval_records_pred_raw_falls_back_on_length_mismatch():
    # A short/misaligned raw_answers list (len != qa_pairs) must NOT be indexed —
    # fall back to extracted rather than risk a positional misalignment.
    traj = _mk_traj(
        conversation_id="c1",
        qa_pairs=[_qa("Q1", "a", "x"), _qa("Q2", "b", "x")],
        per_f1=[1.0, 1.0],
        per_em=[1.0, 1.0],
        extracted=["a", "b"],
        raw_answers=["only one"],  # short
    )
    records = build_eval_records([traj])
    assert [r.pred_raw for r in records] == ["a", "b"]



def test_build_eval_records_skips_length_mismatch(caplog):
    """Defective trajectory (per_qa_f1 shorter than qa_pairs) is skipped, not raised."""
    bad = _mk_traj(
        conversation_id="bad",
        qa_pairs=[_qa("Q1", "a", "x"), _qa("Q2", "b", "x")],
        per_f1=[1.0],  # short
        per_em=[1.0],
        extracted=["a"],
    )
    good = _mk_traj(
        conversation_id="good",
        qa_pairs=[_qa("Q1", "a", "x")],
        per_f1=[1.0],
        per_em=[1.0],
        extracted=["a"],
    )
    with caplog.at_level("WARNING"):
        records = build_eval_records([bad, good])
    assert len(records) == 1
    assert records[0].conversation_id == "good"
    assert any("Length mismatch" in m for m in caplog.messages)


def test_build_eval_records_skips_empty_steps(caplog):
    """Trajectory with no terminal metadata is skipped."""
    empty = SimpleNamespace(uid="empty", steps=[], task={"conversation_id": "e", "qa_pairs": []})
    with caplog.at_level("WARNING"):
        records = build_eval_records([empty])
    assert records == []
    assert any("no terminal metadata" in m for m in caplog.messages)


def test_build_eval_records_handles_scalar_answer():
    """A scalar (non-list) ``answer`` field is coerced to ``[answer]`` reference."""
    traj = _mk_traj(
        conversation_id="c1",
        qa_pairs=[_qa("Q1", "alpha", "single-hop")],
        per_f1=[1.0],
        per_em=[1.0],
        extracted=["alpha"],
    )
    records = build_eval_records([traj])
    assert records[0].reference == ["alpha"]


# ---------------------------------------------------------- aggregate_by_category


def test_aggregate_by_category_buckets_and_overall():
    records = [
        EvalRecord("c1", 0, "A", "Q", ["x"], "x", "x", 1.0, 1.0),
        EvalRecord("c1", 1, "A", "Q", ["x"], "x", "x", 0.5, 0.0),
        EvalRecord("c1", 2, "B", "Q", ["y"], "y", "y", 0.0, 0.0),
        EvalRecord("c2", 0, "A", "Q", ["x"], "x", "x", 1.0, 1.0),
    ]
    stats = aggregate_by_category(records)

    # Three buckets: A, B, __overall__
    assert set(stats.keys()) == {"A", "B", "__overall__"}
    assert stats["A"].n == 3
    assert stats["A"].avg_f1 == pytest.approx((1.0 + 0.5 + 1.0) / 3)
    assert stats["A"].avg_em == pytest.approx(2 / 3)
    assert stats["B"].n == 1
    assert stats["B"].avg_f1 == 0.0
    assert stats["__overall__"].n == 4
    # No judge → judge_acc is None everywhere.
    assert stats["A"].judge_acc is None
    assert stats["B"].judge_acc is None
    assert stats["__overall__"].judge_acc is None


def test_aggregate_judge_acc_partial():
    """Only judged records contribute to judge_acc; unjudged ones don't move the mean."""
    records = [
        EvalRecord("c1", 0, "A", "Q", ["x"], "x", "x", 1.0, 1.0, is_correct_judge=True),
        EvalRecord("c1", 1, "A", "Q", ["x"], "x", "x", 0.0, 0.0, is_correct_judge=False),
        EvalRecord("c1", 2, "A", "Q", ["x"], "x", "x", 0.5, 0.0, is_correct_judge=None),
    ]
    stats = aggregate_by_category(records)
    assert stats["A"].judged_n == 2
    assert stats["A"].judge_acc == pytest.approx(0.5)


def test_aggregate_empty_input():
    stats = aggregate_by_category([])
    assert stats == {}


# ---------------------------------------------------------- render_markdown


def test_render_markdown_contains_header_categories_overall():
    records = [
        EvalRecord("c1", 0, "single-hop", "Q", ["x"], "x", "x", 1.0, 1.0),
        EvalRecord("c1", 1, "multi-hop", "Q", ["x"], "x", "x", 0.0, 0.0),
    ]
    stats = aggregate_by_category(records)
    md = render_markdown(stats, title="Test Run", metadata={"dataset": "locomo"})

    assert "# Test Run" in md
    assert "**dataset**: locomo" in md
    assert "| category |" in md
    assert "single-hop" in md
    assert "multi-hop" in md
    assert "**overall**" in md
    # Categories sorted alphabetically — multi-hop comes before single-hop in order.
    multi_idx = md.find("| multi-hop")
    single_idx = md.find("| single-hop")
    assert 0 < multi_idx < single_idx


def test_render_markdown_em_dash_for_unjudged():
    records = [EvalRecord("c1", 0, "A", "Q", ["x"], "x", "x", 1.0, 1.0)]
    stats = aggregate_by_category(records)
    md = render_markdown(stats)
    assert "—" in md  # judge_acc placeholder


def test_render_markdown_warns_when_judge_missing():
    """Headline metric is judge_acc — md should include the missing-judge banner."""
    records = [EvalRecord("c1", 0, "A", "Q", ["x"], "x", "x", 1.0, 1.0)]
    stats = aggregate_by_category(records)
    md = render_markdown(stats)
    assert "judge_acc" in md
    assert "Re-run with" in md or "judge gpt-4o" in md


def test_aggregate_by_category_drops_excluded_buckets_and_overall():
    records = [
        EvalRecord("c1", 0, "4", "Q1", ["a"], "a", "a", 1.0, 1.0),
        EvalRecord("c1", 1, "5", "Q2", ["b"], "x", "x", 0.0, 0.0),
        EvalRecord("c1", 2, "5", "Q3", ["c"], "y", "y", 0.0, 0.0),
        EvalRecord("c1", 3, "1", "Q4", ["d"], "d", "d", 1.0, 1.0),
    ]
    stats = aggregate_by_category(records, exclude_categories={"5"})
    assert "5" not in stats
    assert "4" in stats and "1" in stats
    # Overall must NOT include the dropped bucket.
    assert stats["__overall__"].n == 2
    assert stats["__overall__"].avg_f1 == 1.0


def test_aggregate_by_category_no_exclude_keeps_all():
    records = [
        EvalRecord("c1", 0, "4", "Q1", ["a"], "a", "a", 1.0, 1.0),
        EvalRecord("c1", 1, "5", "Q2", ["b"], "x", "x", 0.0, 0.0),
    ]
    stats = aggregate_by_category(records)
    assert "5" in stats and "4" in stats
    assert stats["__overall__"].n == 2


# ---------------------------------------------------------- write_outputs


def test_write_outputs_creates_files(tmp_path):
    records = [
        EvalRecord("c1", 0, "A", "Q1", ["a"], "a", "a", 1.0, 1.0, True, "correct: yes"),
        EvalRecord("c1", 1, "B", "Q2", ["b"], "x", "x", 0.0, 0.0, False, "correct: no"),
    ]
    rec_path, rep_path = write_outputs(records, tmp_path / "out", title="My Eval")
    assert rec_path.exists()
    assert rep_path.exists()

    rec_data = json.loads(rec_path.read_text(encoding="utf-8"))
    assert len(rec_data) == 2
    assert rec_data[0]["category"] == "A"
    assert rec_data[0]["is_correct_judge"] is True

    md = rep_path.read_text(encoding="utf-8")
    assert "# My Eval" in md
    # Both categories + overall.
    assert "| A |" in md
    assert "| B |" in md


def test_write_outputs_excludes_categories(tmp_path):
    records = [
        EvalRecord("c1", 0, "4", "Q1", ["a"], "a", "a", 1.0, 1.0, True, "ok"),
        EvalRecord("c1", 1, "5", "Q2", ["b"], "x", "x", 0.0, 0.0, False, "ko"),
    ]
    rec_path, rep_path = write_outputs(
        records, tmp_path / "out", title="LoCoMo aligned",
        exclude_categories=["5"],
    )
    rec_data = json.loads(rec_path.read_text(encoding="utf-8"))
    # records.json keeps every record so downstream tooling can re-aggregate.
    assert len(rec_data) == 2

    md = rep_path.read_text(encoding="utf-8")
    assert "excluded_categories" in md
    assert "headline_metric" in md
    # cat=5 row not rendered;  overall mean uses only cat=4.
    assert "| 5 |" not in md
    assert "| 4 |" in md


def test_run_eval_agentic_diagnostics_metadata_is_summed():
    from uni_mem.eval.legacy_runner import _agentic_diagnostics_metadata

    trajs = [
        SimpleNamespace(steps=[
            SimpleNamespace(info={
                "agentic_ingest_write_tool_calls": 3,
                "agentic_ingest_write_without_observed_retrieval_turns": 1,
                "agentic_query_answer_tool_calls": 2,
                "agentic_query_answer_without_observed_retrieval_turns": 1,
                "agentic_finish_bundled_turns": 1,
                # v2_3 acceptance-gate keys: per-op writes + format/error/store.
                "agentic_ingest_create_memory_tool_calls": 2,
                "agentic_ingest_update_memory_tool_calls": 1,
                "agentic_ingest_delete_memory_tool_calls": 0,
                "agentic_invalid_action_steps": 1,
                "agentic_tool_error_calls": 2,
                "agentic_final_memory_count": 2,
            })
        ]),
        SimpleNamespace(steps=[
            SimpleNamespace(info={
                "agentic_ingest_write_tool_calls": 1,
                "agentic_ingest_write_without_observed_retrieval_turns": 1,
                "agentic_query_answer_tool_calls": 2,
                "agentic_query_answer_without_observed_retrieval_turns": 0,
                "agentic_finish_bundled_turns": 2,
                "agentic_ingest_retrieval_tool_calls": 4,
                "agentic_ingest_create_memory_tool_calls": 1,
                "agentic_ingest_delete_memory_tool_calls": 1,
                "agentic_final_memory_count": 1,
            })
        ]),
    ]

    md = _agentic_diagnostics_metadata(trajs)

    assert md["agentic_ingest_write_tool_calls"] == 4
    assert md["agentic_ingest_write_without_observed_retrieval_turns"] == 2
    assert md["agentic_finish_bundled_turns"] == 3
    assert md["agentic_ingest_retrieval_tool_calls"] == 4
    assert md["agentic_ingest_write_without_observed_retrieval_rate"] == pytest.approx(0.5)
    assert md["agentic_query_answer_without_observed_retrieval_rate"] == pytest.approx(0.25)
    # v2_3 acceptance-gate keys are summed like the rest (absent → 0, e.g. the
    # second trajectory has no update/invalid/error keys).
    assert md["agentic_ingest_create_memory_tool_calls"] == 3
    assert md["agentic_ingest_update_memory_tool_calls"] == 1
    assert md["agentic_ingest_delete_memory_tool_calls"] == 1
    assert md["agentic_invalid_action_steps"] == 1
    assert md["agentic_tool_error_calls"] == 2
    assert md["agentic_final_memory_count"] == 3


def test_run_eval_abnormal_event_metadata_scans_mid_trajectory_steps():
    from uni_mem.eval.legacy_runner import (
        _abnormal_event_metadata,
        _agentic_abnormal_event_stats,
    )

    trajs = [
        SimpleNamespace(
            task={"conversation_id": "c1"},
            steps=[
                SimpleNamespace(info={"event": "memory_op", "event_type": "ingest"}),
                SimpleNamespace(info={
                    "event": "query_event_start",
                    "forced_advance_on_duplicate_search": True,
                    "stalled_event_type": "ingest",
                    "duplicate_search_count": 3,
                }),
                SimpleNamespace(info={"metadata": {}, "reason": "all_qa_answered"}),
            ],
        ),
        SimpleNamespace(
            task={"conversation_id": "c2"},
            steps=[
                SimpleNamespace(info={
                    "event": "query_event_timeout_advance",
                    "event_truncated": True,
                    "truncated_event_type": "query",
                    "event_step_count": 12,
                }),
            ],
        ),
    ]

    summary = _agentic_abnormal_event_stats(trajs)
    md = _abnormal_event_metadata(summary)

    assert md["agentic_abnormal_event_end_total"] == 2
    assert md["agentic_abnormal_event_end_affected_trajectories"] == 2
    assert md["agentic_abnormal_event_end_max_consecutive_duplicate_search"] == 1
    assert md["agentic_abnormal_event_end_max_event_steps"] == 1
    assert md["agentic_abnormal_event_end_ingest"] == 1
    assert md["agentic_abnormal_event_end_query"] == 1
    assert md["agentic_abnormal_event_end_max_consecutive_duplicate_search_ingest"] == 1
    assert md["agentic_abnormal_event_end_max_event_steps_query"] == 1


def test_run_eval_abnormal_event_annotations_distinguish_ingest_and_query():
    from uni_mem.eval.legacy_runner import (
        _agentic_abnormal_event_stats,
        _annotate_records_with_abnormal_events,
    )

    records = [
        EvalRecord("c1", 0, "A", "Q0", ["a"], "a", "a", 1.0, 1.0),
        EvalRecord("c1", 1, "A", "Q1", ["b"], "b", "b", 1.0, 1.0),
    ]
    traj = SimpleNamespace(
        task={"conversation_id": "c1"},
        steps=[
            SimpleNamespace(info={
                "event": "query_event_start",
                "forced_advance_on_duplicate_search": True,
                "stalled_event_type": "ingest",
            }),
            SimpleNamespace(info={"event": "query_event_advance"}),
            SimpleNamespace(info={
                "event": "query_event_timeout_advance",
                "event_truncated": True,
                "truncated_event_type": "query",
            }),
        ],
    )

    summary = _agentic_abnormal_event_stats([traj])
    _annotate_records_with_abnormal_events(records, summary)

    assert records[0].conversation_abnormal_event_end_counts == {
        "max_consecutive_duplicate_search": 1,
        "max_event_steps": 1,
    }
    assert records[1].conversation_abnormal_event_end_counts == {
        "max_consecutive_duplicate_search": 1,
        "max_event_steps": 1,
    }
    assert records[0].query_abnormal_event_end_reasons == []
    assert records[1].query_abnormal_event_end_reasons == ["max_event_steps"]


def test_write_outputs_serializes_abnormal_event_record_fields(tmp_path):
    record = EvalRecord("c1", 0, "4", "Q1", ["a"], "a", "a", 1.0, 1.0)
    record.query_abnormal_event_end_reasons = ["max_consecutive_duplicate_search"]
    record.conversation_abnormal_event_end_counts = {
        "max_consecutive_duplicate_search": 2,
    }

    rec_path, _ = write_outputs([record], tmp_path / "out", title="Agentic Eval")

    rec_data = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec_data[0]["query_abnormal_event_end_reasons"] == [
        "max_consecutive_duplicate_search"
    ]
    assert rec_data[0]["conversation_abnormal_event_end_counts"] == {
        "max_consecutive_duplicate_search": 2,
    }


def test_write_outputs_renders_agentic_diagnostics_metadata(tmp_path):
    records = [EvalRecord("c1", 0, "4", "Q1", ["a"], "a", "a", 1.0, 1.0, True, "ok")]

    _, rep_path = write_outputs(
        records,
        tmp_path / "out",
        title="Agentic Eval",
        metadata={
            "agentic_ingest_write_without_observed_retrieval_turns": 2,
            "agentic_ingest_write_without_observed_retrieval_rate": 0.5,
        },
    )

    md = rep_path.read_text(encoding="utf-8")
    assert "agentic_ingest_write_without_observed_retrieval_turns" in md
    assert "agentic_ingest_write_without_observed_retrieval_rate" in md
