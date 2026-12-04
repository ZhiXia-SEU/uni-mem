"""Parse LongMemEval raw json into DatasetRegistry rows.

LongMemEval structure (per record):
    {
      "question_id": "q_042",
      "question_type": "multi-session" | "single-session-user" | ... ,
      "question": "...",
      "answer": "Rust",
      "question_date": "2024-03-15",
      "haystack_session_ids": [1, 5, 12, 23],
      "haystack_dates": ["2024-01-03", ...],
      "haystack_sessions": [
         [ {"role": "user", "content": "..."}, {"role": "assistant", ...}, ... ],
         ...
      ],
      "answer_session_ids": [5, 12]
    }

Per-record granularity is one QA → one row. We register only as the test split since
LongMemEval is the held-out validation set in our setup.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_RAW_PATH = Path("raw_data/longmemeval/longmemeval_oracle.json")
DEFAULT_NAME = "longmemeval"


def _flatten_haystack(
    haystack_sessions: list[list[dict[str, Any]]],
    haystack_dates: list[str] | None,
    haystack_session_ids: list[int] | None,
) -> list[dict[str, Any]]:
    """Concatenate all haystack sessions into a single chat turn list.

    Each turn carries its session's date in a structured ``date`` field
    (raw LongMemEval ``haystack_dates[i]`` string, e.g. ``"2024-01-03"``).
    """
    turns: list[dict[str, Any]] = []
    n = len(haystack_sessions)
    dates = haystack_dates or [""] * n
    session_ids = haystack_session_ids or list(range(n))
    for i, session in enumerate(haystack_sessions):
        date = dates[i] if i < len(dates) else ""
        sid = session_ids[i] if i < len(session_ids) else i
        for raw in session:
            turns.append(
                {
                    "role": raw.get("role", "user"),
                    "content": raw.get("content", ""),
                    "session_id": sid,
                    "date": date,
                    "has_answer": bool(raw.get("has_answer", False)),
                }
            )
    return turns


def parse_longmemeval_record(record: dict[str, Any]) -> dict[str, Any]:
    answer = record.get("answer", "")
    answer_list = answer if isinstance(answer, list) else [str(answer)]
    qa_pairs = [
        {
            "question": record.get("question", ""),
            "answer": [str(a) for a in answer_list],
            "category": record.get("question_type", "unknown"),
            "evidence": record.get("answer_session_ids", []),
        }
    ]
    turns = _flatten_haystack(
        record.get("haystack_sessions", []),
        record.get("haystack_dates"),
        record.get("haystack_session_ids"),
    )
    return {
        "conversation_id": str(record.get("question_id", "")),
        "conversation": turns,
        "qa_pairs": qa_pairs,
        "data_source": "longmemeval",
        "question": "placeholder",
        "ground_truth": [a for qa in qa_pairs for a in qa["answer"]],
    }


def parse_longmemeval_file(path: str | Path) -> list[dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a list of records in {path}, got {type(raw).__name__}")
    return [parse_longmemeval_record(r) for r in raw]


def register(rows: list[dict[str, Any]], name: str = DEFAULT_NAME):
    """Register as test split only (held-out validation)."""
    from rllm.data import DatasetRegistry  # type: ignore

    DatasetRegistry.register_dataset(name, rows, "test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--name", type=str, default=DEFAULT_NAME)
    args = parser.parse_args()

    rows = parse_longmemeval_file(args.raw)
    register(rows, name=args.name)
    print(f"[prepare_longmemeval] {len(rows)} test rows registered as '{args.name}'")


if __name__ == "__main__":
    main()
