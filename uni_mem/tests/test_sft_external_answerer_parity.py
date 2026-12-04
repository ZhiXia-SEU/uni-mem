"""Migration gate: the next-stack SFT generator is wired like the legacy stack.

``uni_mem/sft/generate_sft_data.py`` was first migrated (ae18651) from an
older snapshot of ``rl4memory/sft/generate_sft_data.py`` that predated the
external-answerer rollout. That older shape built the harness with ``mode="sft"``
(teacher self-answers via ``answer_query``, bare ``memory_reward_fn``, no frozen
answerer) — a DIFFERENT SFT data distribution from the one validated on the A800.

These tests pin the three things that silently regress if someone re-syncs from
the wrong side:

1. ``_build_sft_harness`` builds with ``mode="eval"`` + the frozen answerer, so
   ``answer_query`` is OUT of the teacher's tool schema and the env holds an
   ``external_answerer`` — while ``spec_hash`` still equals the eval/RL stamp.
2. ``--no-external-answerer`` restores the self-answer ablation.
3. ``main()`` lands the judge sidecar (``<stem>.qa_records.json``) and the
   trajectory dump, which the windowed parquet cannot substitute for.

All local: mock teacher + MockMem0, no API key / Qdrant / GPU.
"""
from __future__ import annotations

import json
import sys
import types

import pytest

from uni_mem.harness import build_harness
from uni_mem.sft import generate_sft_data as gsd
from uni_mem.tools.mem0_factory import Mem0Factory

V1 = "v4_3"


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


@pytest.fixture
def parquet_writer(monkeypatch):
    """Let ``main()`` reach the sidecar stage even on a box with no usable pandas.

    The sidecar / trajectory dump run AFTER the parquet write, so a broken pandas
    (e.g. a wheel built against an older numpy ABI — common on the dev box) would
    mask the very thing under test. Prefer the real writer when it imports; fall
    back to a stub that just records the row count. On the A800 this is a no-op.
    """
    try:
        import pandas  # noqa: F401

        return "real"
    except Exception:  # noqa: BLE001 - ImportError or numpy ABI ValueError
        written: dict = {}

        class _DF:
            def __init__(self, rows):
                written["rows"] = list(rows)

            def to_parquet(self, path, index=False):
                # Marker only: parquet serialization itself is pandas' concern.
                open(path, "wb").close()

        stub = types.ModuleType("pandas")
        stub.DataFrame = _DF  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "pandas", stub)
        return written


def _task() -> dict:
    return {
        "conversation_id": "answerer_test",
        "conversation": [
            {"role": "system", "content": "[Session 1, 2024-01-01]"},
            {"role": "user", "content": "I love coffee in the morning."},
            {"role": "assistant", "content": "Noted!"},
        ],
        "qa_pairs": [
            {"question": "What does the user love?", "answer": ["coffee"], "category": 4}
        ],
        "data_source": "locomo",
        "ground_truth": ["coffee"],
    }


class _StubAnswerer:
    """Stands in for utils.external_answerer.ExternalAnswerer (no network)."""

    def __call__(self, *a, **k):  # pragma: no cover - never invoked here
        return "coffee"


# ---------------------------------------------------------- harness wiring


def test_harness_is_built_in_eval_mode_with_the_frozen_answerer():
    """External answerer ⇒ answer_query is NOT in the teacher's tool schema."""
    args = gsd.parse_args(["--harness-version", V1, "--teacher", "mock"])
    built = gsd._build_sft_harness(args, _StubAnswerer())

    names = {t["function"]["name"] for t in built.tools_schema}
    assert "answer_query" not in names
    assert "finish_event" in names
    assert built.env_args.get("external_answerer") is not None
    # mode="eval" hands full QA coverage to the env; --qa-sampling upfront (the
    # default) narrows task["qa_pairs"] instead, so the two stay equal.
    assert built.env_args["qa_sample_size"] >= 10**9


def test_no_external_answerer_restores_the_self_answer_ablation():
    args = gsd.parse_args(["--harness-version", V1, "--teacher", "mock",
                           "--no-external-answerer"])
    assert gsd._build_answerer(args) is None
    built = gsd._build_sft_harness(args, None)
    names = {t["function"]["name"] for t in built.tools_schema}
    assert "answer_query" in names


def test_spec_hash_unchanged_by_the_external_answerer_projection():
    """mode / answerer never move spec_hash — the parquet stamp stays comparable
    to the eval + RL harness (docs/refactor_harness_versioning)."""
    args = gsd.parse_args(["--harness-version", V1, "--teacher", "mock"])
    external = gsd._build_sft_harness(args, _StubAnswerer()).manifest()["spec_hash"]
    canonical = build_harness(V1, mode="sft").manifest()["spec_hash"]
    assert external == canonical


def test_eval_parity_knobs_reach_the_env():
    """--max-prompt-length derives the per-event output budget; the two
    force-advance guards are threaded verbatim (run_eval_teacher parity)."""
    args = gsd.parse_args([
        "--harness-version", V1, "--teacher", "mock",
        "--max-prompt-length", "28000",
        "--max-consecutive-invalid", "4",
        "--max-consecutive-duplicate-search", "2",
        "--max-steps", "12345",
    ])
    env_args = gsd._build_sft_harness(args, _StubAnswerer()).env_args
    assert env_args["max_consecutive_invalid_actions"] == 4
    assert env_args["max_consecutive_duplicate_search"] == 2
    assert env_args["max_steps"] == 12345
    assert env_args["max_event_output_tokens"] > 0


# ---------------------------------------------------------- sidecars


def test_main_writes_qa_records_sidecar_and_trajectory_dump(
    tmp_path, monkeypatch, parquet_writer
):
    """The windowed parquet has no predictions/ids, so judge_sft_records.py reads
    the sidecar instead. --dump-records is ON by default."""
    monkeypatch.setattr(gsd, "_load_from_json", lambda *a, **k: [_task()])
    out = tmp_path / "sft.parquet"
    rc = gsd.main([
        "--harness-version", V1,
        "--teacher", "mock",
        "--use-mock-mem0",
        "--data-source", "json",
        "--num-tasks", "1",
        "--trajectories-per-task", "1",
        "--reward-threshold", "0.0",
        # Self-answer keeps the mock teacher script scorable without a relay.
        "--no-external-answerer",
        "--dump-trajectories",
        "--output", str(out),
    ])
    assert rc == 0

    records = tmp_path / "sft.qa_records.json"
    assert records.exists()
    entries = json.loads(records.read_text(encoding="utf-8"))
    assert len(entries) == 1
    assert entries[0]["conversation_id"] == "answerer_test"
    assert entries[0]["harness_version"] == V1
    assert entries[0]["records"], "per-QA records must not be empty"

    assert (tmp_path / "sft_trajectories").is_dir()

    # --row-shape event (the default) must explode the episode into per-event
    # windows, each opening with the system prompt — this is what keeps a chunk<K
    # episode inside the trainer's max_length instead of being right-truncated.
    if isinstance(parquet_writer, dict):
        rows = parquet_writer["rows"]
        assert len(rows) >= 2, "an ingest event + a query event should be two rows"
        for r in rows:
            assert r["messages"][0]["role"] == "system"
            assert sum(m["role"] == "user" for m in r["messages"]) == 1


def test_no_dump_records_skips_the_sidecar(tmp_path, monkeypatch, parquet_writer):
    monkeypatch.setattr(gsd, "_load_from_json", lambda *a, **k: [_task()])
    out = tmp_path / "sft.parquet"
    rc = gsd.main([
        "--harness-version", V1, "--teacher", "mock", "--use-mock-mem0",
        "--data-source", "json", "--num-tasks", "1", "--trajectories-per-task", "1",
        "--reward-threshold", "0.0", "--no-external-answerer", "--no-dump-records",
        "--output", str(out),
    ])
    assert rc == 0
    assert not (tmp_path / "sft.qa_records.json").exists()
    assert not (tmp_path / "sft_trajectories").exists()


# ---------------------------------------------------------- mock script shape


def test_mock_script_drops_answer_query_in_external_mode():
    """In external-answerer mode answer_query isn't in the schema at all, so a
    scripted teacher must never emit it (it would count as an invalid action)."""
    external = gsd._build_mock_script(_task(), external=True)
    self_answer = gsd._build_mock_script(_task(), external=False)

    def _names(script):
        return [tc.name for r in script for tc in (r.tool_calls or [])]

    assert "answer_query" not in _names(external)
    assert "answer_query" in _names(self_answer)
