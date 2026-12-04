"""A3: generate_sft_data writes a harness manifest next to the SFT parquet.

Drives ``main()`` end-to-end on the mock teacher + MockMem0 so no API key /
Qdrant is needed, then asserts the ``harness.json`` stamp matches what
``build_harness("...", mode="sft")`` would compute.
"""
from __future__ import annotations

import pytest

from uni_mem.harness import build_harness
from uni_mem.harness import manifest as harness_manifest
from uni_mem.sft import generate_sft_data
from uni_mem.tools.mem0_factory import Mem0Factory

V1 = "v4_3"


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


def _task() -> dict:
    return {
        "conversation_id": "manifest_test",
        "conversation": [
            {"role": "system", "content": "[Session 1, 2024-01-01]"},
            {"role": "user", "content": "I love coffee in the morning."},
            {"role": "assistant", "content": "Noted!"},
        ],
        "qa_pairs": [
            {"question": "What does the user love?", "answer": ["coffee"], "category": "pref"}
        ],
        "data_source": "locomo",
        "ground_truth": ["coffee"],
    }


def test_sft_main_writes_harness_manifest(tmp_path, monkeypatch):
    """main() drops harness.json (version + spec_hash) next to the parquet."""
    monkeypatch.setattr(generate_sft_data, "_load_from_json", lambda *a, **k: [_task()])
    out = tmp_path / "sft_data.parquet"
    rc = generate_sft_data.main([
        "--harness-version", V1,
        "--teacher", "mock",
        "--use-mock-mem0",
        "--data-source", "json",
        "--num-tasks", "1",
        "--trajectories-per-task", "1",
        "--reward-threshold", "0.0",
        "--output", str(out),
    ])
    assert rc == 0

    manifest_path = tmp_path / "harness.json"
    assert manifest_path.exists()
    found = harness_manifest.read_manifest(tmp_path)
    assert found["version"] == V1
    expected = build_harness(V1, mode="sft").manifest()
    assert found["spec_hash"] == expected["spec_hash"]
    assert len(found["spec_hash"]) == 16


def test_sft_manifest_written_even_when_no_rows(tmp_path, monkeypatch):
    """The manifest binds to the harness, not the row count — written on empty too."""
    monkeypatch.setattr(generate_sft_data, "_load_from_json", lambda *a, **k: [_task()])
    out = tmp_path / "sft_data.parquet"
    # Impossible reward threshold → 0 rows kept → empty-file branch.
    rc = generate_sft_data.main([
        "--harness-version", V1,
        "--teacher", "mock",
        "--use-mock-mem0",
        "--data-source", "json",
        "--num-tasks", "1",
        "--trajectories-per-task", "1",
        "--reward-threshold", "2.0",
        "--output", str(out),
    ])
    assert rc == 0
    assert (tmp_path / "harness.json").exists()
    assert harness_manifest.read_manifest(tmp_path)["version"] == V1


def test_sft_teacher_tools_include_answer_query():
    """Teacher self-answers: the sft tool schema must expose answer_query."""
    built = build_harness(V1, mode="sft")
    names = {t["function"]["name"] for t in built.tools_schema}
    assert "answer_query" in names


def test_sft_spec_hash_stable_across_builds():
    """Same version → same spec_hash on every build (deterministic stamp)."""
    a = build_harness(V1, mode="sft").manifest()["spec_hash"]
    b = build_harness(V1, mode="sft").manifest()["spec_hash"]
    assert a == b
