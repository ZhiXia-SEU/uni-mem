"""``generate_sft_data_api``: two paths, and the guards that keep them honest.

What can silently go wrong here, in order of cost:

* **Wrong path.** ``--eval-teacher`` defaults to 1, so a command that looks like a
  generation run writes no parquet. The routing must be unambiguous and testable.
* **Endpoint bleed.** The teacher and the answerer are different endpoints sharing
  one pair of fallback env vars. An answerer that lands on the teacher's endpoint
  does not crash — it zeroes the reward for the entire run. Hence: explicit or
  refuse, checked before any rollout.
* **Temperature crossover.** The appraisal knob must not leak into generation, and
  vice versa.
* **Sidecar format.** The appraisal path's whole purpose is to be judged. If its
  sidecar drifts from the generation path's, ``judge_sft_records`` silently reads
  nothing.
* **Drift.** The mainline flags must keep applying — the module extends
  ``generate_sft_data.build_parser()`` rather than forking it.

Pure argparse / wiring plus one real end-to-end over MockMem0.
"""
from __future__ import annotations

import json

import pytest

from uni_mem.sft import generate_sft_data as gsd
from uni_mem.sft import generate_sft_data_api as api

BASE = [
    "--teacher-model", "qwen3-235b-a22b-thinking-2507",
    "--teacher-base-url", "https://relay.example/v1",
    "--teacher-api-key", "sk-teacher",
    "--answerer-base-url", "https://relay.example/v1",
    "--answerer-api-key", "sk-answerer",
]


# ---------------------------------------------------------------- CLI surface


def test_inherits_the_mainline_flags():
    """Extending build_parser(), not re-declaring it, is what prevents drift."""
    args = api.parse_args(BASE + [
        "--harness-version", "v4_3",
        "--ingestion-chunk-size", "2",
        "--recent-dialogue", "window", "--recent-dialogue-k", "10",
        "--qa-sample-size", "0", "--reward-threshold", "0.0",
        "--max-event-steps", "24", "--concurrency", "8",
    ])
    assert args.harness_version == "v4_3"
    assert args.ingestion_chunk_size == 2
    assert args.recent_dialogue == "window" and args.recent_dialogue_k == 10
    assert args.qa_sample_size == 0 and args.reward_threshold == 0.0
    assert args.max_event_steps == 24 and args.concurrency == 8
    # ...and the mainline defaults that make the rollout eval-identical survive.
    assert args.rollout_impl == "teacher"
    assert args.row_shape == "event"
    assert args.qa_sampling == "upfront"
    assert args.external_answerer is True


def test_defaults():
    args = api.parse_args(BASE)
    assert args.teacher == "api"
    assert args.eval_teacher == 1          # appraisal is the default path
    assert args.teacher_profile == "qwen3-thinking"
    assert args.teacher_stream == "auto"
    # Must NOT inherit the mainline 1024, which truncates every thinking turn.
    assert args.teacher_max_tokens is None


def test_mainline_parser_is_untouched():
    """The api flags must not leak into the gpt-5.4 entry point."""
    args = gsd.parse_args([])
    assert args.teacher == "openai"
    assert not hasattr(args, "teacher_profile")
    assert not hasattr(args, "eval_teacher")
    assert args.teacher_max_tokens == 1024


def test_mainline_still_defaults_the_hosted_model_names():
    assert gsd.parse_args(["--teacher", "openai"]).teacher_model is not None
    assert gsd.parse_args(["--teacher", "anthropic"]).teacher_model is not None
    # Which thinking model a relay serves is a deployment fact; no default exists.
    assert gsd.parse_args(["--teacher", "api"]).teacher_model is None


# ---------------------------------------------------------------- guards


def test_every_missing_endpoint_is_reported_at_once(monkeypatch):
    """One launch, one complete list — not four successive failures."""
    monkeypatch.setattr(gsd, "run", lambda a: pytest.fail("must not reach run()"))
    monkeypatch.setattr(api, "run_eval_teacher", lambda a: pytest.fail("must not roll out"))
    with pytest.raises(SystemExit) as e:
        api.main([])
    msg = str(e.value)
    for flag in ("--teacher-model", "--teacher-base-url", "--teacher-api-key",
                 "--answerer-base-url", "--answerer-api-key"):
        assert flag in msg


def test_answerer_endpoint_required_only_with_the_external_answerer(monkeypatch):
    monkeypatch.setattr(api, "run_eval_teacher", lambda a: 0)
    rc = api.main([
        "--teacher-model", "m", "--teacher-base-url", "u", "--teacher-api-key", "k",
        "--no-external-answerer",
    ])
    assert rc == 0


def test_missing_answerer_key_alone_still_fails(monkeypatch):
    monkeypatch.setattr(api, "run_eval_teacher", lambda a: pytest.fail("must not roll out"))
    with pytest.raises(SystemExit) as e:
        api.main([
            "--teacher-model", "m", "--teacher-base-url", "u", "--teacher-api-key", "k",
            "--answerer-base-url", "u",
        ])
    assert "--answerer-api-key" in str(e.value)


# ---------------------------------------------------------------- routing


def test_default_routes_to_the_appraisal_path(monkeypatch):
    seen = {}
    monkeypatch.setattr(gsd, "run", lambda a: pytest.fail("appraisal must not generate"))
    monkeypatch.setattr(api, "run_eval_teacher", lambda a: seen.setdefault("args", a) is None or 0)
    assert api.main(BASE) == 0
    assert "args" in seen


def test_eval_teacher_zero_routes_to_generation(monkeypatch):
    seen = {}

    def _run(a):
        seen["args"] = a
        return 0

    monkeypatch.setattr(gsd, "run", _run)
    monkeypatch.setattr(api, "run_eval_teacher",
                        lambda a: pytest.fail("generation must not appraise"))
    assert api.main(BASE + ["--eval-teacher", "0"]) == 0
    assert "args" in seen


def test_the_two_paths_never_run_together(monkeypatch):
    """Cost control: one invocation is exactly one rollout pass."""
    calls = []
    monkeypatch.setattr(gsd, "run", lambda a: calls.append("gen") or 0)
    monkeypatch.setattr(api, "run_eval_teacher", lambda a: calls.append("eval") or 0)
    api.main(BASE)
    api.main(BASE + ["--eval-teacher", "0"])
    assert calls == ["eval", "gen"]


# ---------------------------------------------------------------- temperature


def _captured_args(monkeypatch, argv):
    seen = {}
    monkeypatch.setattr(gsd, "run", lambda a: seen.setdefault("a", a) is None or 0)
    monkeypatch.setattr(api, "run_eval_teacher", lambda a: seen.setdefault("a", a) is None or 0)
    api.main(argv)
    return seen["a"]


def test_appraisal_temperature_defaults_to_the_profile(monkeypatch):
    """NOT 0: the Qwen3-Thinking card warns greedy decoding degrades into
    endless repetition, so a deterministic appraisal must be opt-in."""
    a = _captured_args(monkeypatch, BASE)
    assert a.teacher_temperature == 0.6


def test_appraisal_temperature_is_overridable(monkeypatch):
    a = _captured_args(monkeypatch, BASE + ["--eval-teacher-temperature", "0"])
    assert a.teacher_temperature == 0.0


def test_appraisal_knob_does_not_leak_into_generation(monkeypatch):
    a = _captured_args(monkeypatch, BASE + ["--eval-teacher", "0",
                                            "--eval-teacher-temperature", "0"])
    assert a.teacher_temperature == 0.6  # generation keeps the sampling temperature


def test_generation_temperature_is_overridable(monkeypatch):
    a = _captured_args(monkeypatch, BASE + ["--eval-teacher", "0",
                                            "--teacher-temperature", "0.3"])
    assert a.teacher_temperature == 0.3


# ---------------------------------------------------------------- profile folding


def test_profile_supplies_sampling_defaults(monkeypatch):
    a = _captured_args(monkeypatch, BASE)
    assert a.teacher_provenance["top_p"] == 0.95
    assert a.teacher_provenance["extra_body"]["top_k"] == 20
    assert a.teacher_provenance["strip_mode"] == "think_tag"
    assert a.teacher_max_tokens >= 4096


def test_explicit_flags_override_the_profile(monkeypatch):
    a = _captured_args(monkeypatch, BASE + [
        "--teacher-top-p", "0.8", "--teacher-top-k", "40",
        "--teacher-min-p", "0.01", "--teacher-presence-penalty", "1.0",
        "--teacher-max-tokens", "16384",
    ])
    p = a.teacher_provenance
    assert p["top_p"] == 0.8
    assert p["extra_body"] == {"top_k": 40, "min_p": 0.01, "presence_penalty": 1.0}
    assert a.teacher_max_tokens == 16384


def test_glm_needs_no_code_change(monkeypatch):
    """Adding a model family should be a profile entry and a flag, nothing else."""
    a = _captured_args(monkeypatch, BASE + ["--teacher-profile", "glm-thinking"])
    p = a.teacher_provenance
    assert p["teacher_profile"] == "glm-thinking"
    assert p["strip_mode"] == "think_tag"
    assert p["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True


def test_enable_thinking_flag_reaches_chat_template_kwargs(monkeypatch):
    a = _captured_args(monkeypatch, BASE + ["--teacher-profile", "glm-thinking",
                                            "--no-teacher-enable-thinking"])
    assert a.teacher_provenance["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


def test_no_strip_thinking_is_reachable_for_debugging(monkeypatch):
    a = _captured_args(monkeypatch, BASE + ["--no-teacher-strip-thinking"])
    assert a.teacher_provenance["strip_mode"] == "none"


def test_teacher_factory_is_installed(monkeypatch):
    """The mainline's _make_teacher honors this hook ahead of its own dispatch."""
    a = _captured_args(monkeypatch, BASE)
    assert callable(a.teacher_factory)


# ---------------------------------------------------------------- appraisal path, for real


@pytest.fixture
def _mock_mem0():
    from uni_mem.tools.mem0_factory import Mem0Factory

    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


def _task() -> dict:
    return {
        "conversation_id": "appraise_test",
        "conversation": [
            {"role": "system", "content": "[Session 1, 2024-01-01]"},
            {"role": "user", "content": "I love coffee in the morning."},
            {"role": "assistant", "content": "Noted!"},
        ],
        "qa_pairs": [
            {"question": "What does the user love?", "answer": ["coffee"], "category": "1"}
        ],
        "data_source": "locomo",
        "ground_truth": ["coffee"],
    }


def _run_appraisal(tmp_path, monkeypatch, extra=()):
    """Drive run_eval_teacher end-to-end on the mock teacher + MockMem0."""
    monkeypatch.setattr(gsd, "_load_from_json", lambda *a, **k: [_task()])
    out = tmp_path / "sft.parquet"
    args = api.parse_args(BASE + [
        "--harness-version", "v4_3",
        "--use-mock-mem0", "--data-source", "json",
        "--num-tasks", "1", "--trajectories-per-task", "1",
        "--no-external-answerer",
        "--output", str(out),
        *extra,
    ])
    # The mock teacher needs no endpoint; swap the factory the same way main() does.
    args.teacher = "mock"
    args.teacher_factory = None
    assert api.run_eval_teacher(args) == 0
    return out


def test_appraisal_writes_the_sidecar_and_no_parquet(tmp_path, monkeypatch, _mock_mem0):
    out = _run_appraisal(tmp_path, monkeypatch)
    records = out.parent / "sft.qa_records.json"
    assert records.exists()
    assert not out.exists(), "the appraisal path must not write a parquet"
    # harness.json binds a PARQUET to a harness; there is no parquet here.
    assert not (out.parent / "harness.json").exists()
    assert (out.parent / "teacher.json").exists()


def test_appraisal_sidecar_is_readable_by_the_judge(tmp_path, monkeypatch, _mock_mem0):
    """The appraisal path exists to be judged. If the sidecar drifts from what
    judge_sft_records reconstructs, the judge silently scores nothing."""
    from uni_mem.sft.judge_sft_records import _records_from_entry

    out = _run_appraisal(tmp_path, monkeypatch)
    entries = json.loads((out.parent / "sft.qa_records.json").read_text(encoding="utf-8"))
    assert entries, "empty sidecar — build_eval_records dropped every trajectory"

    for entry in entries:
        assert {"uid", "conversation_id", "reward", "harness_version", "records"} <= set(entry)
        recs = _records_from_entry(entry)
        assert recs
        for r in recs:
            assert r.question and r.reference
            assert r.is_correct_judge is None  # not judged yet — that's a separate script


def test_appraisal_keeps_weak_episodes(tmp_path, monkeypatch, _mock_mem0):
    """No reward filter on this path: dropping the teacher's weak episodes before
    judging would flatter the very score we are trying to measure."""
    out = _run_appraisal(tmp_path, monkeypatch, extra=["--reward-threshold", "2.0"])
    entries = json.loads((out.parent / "sft.qa_records.json").read_text(encoding="utf-8"))
    assert entries, "an impossible reward threshold must not empty the appraisal sidecar"
