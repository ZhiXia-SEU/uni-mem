"""Tests for the live PROMPT_TRUNCATION probe (rl4memory/eval/truncation_probe.py).

The probe is pure-Python and rllm-free: it takes any object with a ``parse``
method (chat parser) and any object with an ``encode`` method (tokenizer), so we
drive it with tiny fakes that count characters as "tokens".
"""
from __future__ import annotations

import json

from uni_mem.eval.truncation_probe import TruncationProbe, _safe_slug


class _FakeParser:
    """Renders messages by concatenating their content (length == 'tokens')."""

    def parse(self, messages, add_generation_prompt=False, is_first_msg=False, **kwargs):
        return "".join(str(m.get("content", "")) for m in messages)


class _FakeTokenizer:
    """One character == one token."""

    def encode(self, text, add_special_tokens=False):
        return list(text)


def _probe(tmp_path, max_prompt_length=10):
    return TruncationProbe(
        output_dir=tmp_path,
        max_prompt_length=max_prompt_length,
        tokenizer=_FakeTokenizer(),
        chat_parser=_FakeParser(),
    )


def _msgs(total_chars: int):
    return [{"role": "user", "content": "x" * total_chars}]


def test_under_budget_writes_nothing(tmp_path):
    probe = _probe(tmp_path, max_prompt_length=10)
    out = probe.check_and_dump(
        _msgs(5), run_id="r1", conversation_id="c1",
        event_type="query", event="memory_op", step_count=3, event_step_count=2,
    )
    assert out is None
    assert not (tmp_path / "truncations").exists()


def test_over_budget_dumps_messages_and_metadata(tmp_path):
    probe = _probe(tmp_path, max_prompt_length=10)
    msgs = _msgs(25)
    out = probe.check_and_dump(
        msgs, run_id="ep_42", conversation_id="conv-7",
        event_type="query", event="memory_op", step_count=4, event_step_count=3,
        phase="train", global_step=7,
    )
    assert out == 25  # measured token length returned

    # Full dump lands in the phase/step bucket.
    dumps = list((tmp_path / "truncations" / "train" / "step_0007").glob("*.json"))
    assert len(dumps) == 1
    payload = json.loads(dumps[0].read_text(encoding="utf-8"))
    assert payload["run_id"] == "ep_42"
    assert payload["conversation_id"] == "conv-7"
    assert payload["event_type"] == "query"
    assert payload["phase"] == "train"
    assert payload["global_step"] == 7
    assert payload["event_step_count"] == 3
    assert payload["prompt_token_len"] == 25
    assert payload["max_prompt_length"] == 10
    assert payload["over_by"] == 15
    assert payload["num_messages"] == 1
    # Full message content is preserved verbatim for inspection.
    assert payload["messages"][0]["content"] == "x" * 25

    # Summary tier: one compact line, no messages payload.
    summ = list((tmp_path / "truncations" / "train" / "summary").glob("*.jsonl"))
    assert len(summ) == 1
    lines = summ[0].read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["global_step"] == 7 and rec["over_by"] == 15
    assert "messages" not in rec


def test_exactly_at_budget_is_not_flagged(tmp_path):
    # Engine breaks on strictly-greater-than, so == budget must NOT dump.
    probe = _probe(tmp_path, max_prompt_length=10)
    assert probe.check_and_dump(
        _msgs(10), run_id="r", conversation_id="c",
        event_type="ingest", event=None, step_count=1, event_step_count=1,
    ) is None
    assert not (tmp_path / "truncations").exists()


def test_empty_messages_short_circuit(tmp_path):
    probe = _probe(tmp_path, max_prompt_length=10)
    assert probe.check_and_dump(
        [], run_id="r", conversation_id="c",
        event_type="ingest", event=None, step_count=0, event_step_count=0,
    ) is None


def test_concurrent_events_get_distinct_files(tmp_path):
    # Same run_id + event_type twice must not clobber: the monotonic seq
    # disambiguates filenames.
    probe = _probe(tmp_path, max_prompt_length=5)
    probe.check_and_dump(_msgs(20), run_id="r", conversation_id="c",
                         event_type="query", event="memory_op", step_count=1, event_step_count=1,
                         phase="train", global_step=3)
    probe.check_and_dump(_msgs(20), run_id="r", conversation_id="c",
                         event_type="query", event="memory_op", step_count=2, event_step_count=2,
                         phase="train", global_step=3)
    dumps = list((tmp_path / "truncations" / "train" / "step_0003").glob("*.json"))
    assert len(dumps) == 2


def test_filename_uses_run_id_then_conv_then_unknown(tmp_path):
    probe = _probe(tmp_path, max_prompt_length=1)
    probe.check_and_dump(_msgs(5), run_id=None, conversation_id="conv-x",
                         event_type="ingest", event=None, step_count=1, event_step_count=1)
    names = [p.name for p in (tmp_path / "truncations").rglob("*.json")]
    assert any(n.startswith("conv-x__ingest__") for n in names)


def test_no_step_key_lands_in_unkeyed_bucket(tmp_path):
    # eval / non-RL: global_step defaults to -1 → step_unkeyed bucket, phase train.
    probe = _probe(tmp_path, max_prompt_length=5)
    probe.check_and_dump(_msgs(20), run_id="r", conversation_id="c",
                         event_type="ingest", event=None, step_count=1, event_step_count=1)
    dumps = list((tmp_path / "truncations" / "train" / "step_unkeyed").glob("*.json"))
    assert len(dumps) == 1


def test_val_phase_bucketed_separately(tmp_path):
    # A val truncation must not pollute the train step bucket, and carries its
    # stamped validation step.
    probe = _probe(tmp_path, max_prompt_length=5)
    probe.check_and_dump(_msgs(20), run_id="r", conversation_id="c",
                         event_type="query", event="memory_op", step_count=1, event_step_count=1,
                         phase="val", global_step=6)
    assert list((tmp_path / "truncations" / "val" / "step_0006").glob("*.json"))
    assert not (tmp_path / "truncations" / "train").exists()
    summ = list((tmp_path / "truncations" / "val" / "summary").glob("*.jsonl"))
    rec = json.loads(summ[0].read_text(encoding="utf-8").strip())
    assert rec["phase"] == "val" and rec["global_step"] == 6


def test_per_step_dump_cap_bounds_full_dumps_but_not_summary(tmp_path):
    # Cap=2: only 2 full dumps for the step, but the summary jsonl records ALL 5
    # (the rate signal must survive the cap).
    probe = TruncationProbe(
        output_dir=tmp_path, max_prompt_length=5,
        tokenizer=_FakeTokenizer(), chat_parser=_FakeParser(), per_step_dump_cap=2,
    )
    for i in range(5):
        assert probe.check_and_dump(
            _msgs(20), run_id=f"r{i}", conversation_id="c",
            event_type="query", event="memory_op", step_count=i, event_step_count=i,
            phase="train", global_step=9,
        ) == 20  # over budget every time (returns length even when full-dump capped)
    full = list((tmp_path / "truncations" / "train" / "step_0009").glob("*.json"))
    assert len(full) == 2  # capped
    summ = list((tmp_path / "truncations" / "train" / "summary").glob("*.jsonl"))
    lines = summ[0].read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5  # uncapped


def test_cap_zero_means_unlimited(tmp_path):
    # eval passes cap=0 to keep dumping every truncation (no per-step pressure).
    probe = TruncationProbe(
        output_dir=tmp_path, max_prompt_length=5,
        tokenizer=_FakeTokenizer(), chat_parser=_FakeParser(), per_step_dump_cap=0,
    )
    for i in range(5):
        probe.check_and_dump(
            _msgs(20), run_id=f"r{i}", conversation_id="c",
            event_type="query", event=None, step_count=i, event_step_count=i,
        )
    # All 5 full dumps written (unkeyed bucket, no cap).
    full = list((tmp_path / "truncations" / "train" / "step_unkeyed").glob("*.json"))
    assert len(full) == 5


def test_distinct_steps_get_own_caps(tmp_path):
    # The cap is per (phase, step): a new step resets the full-dump budget.
    probe = TruncationProbe(
        output_dir=tmp_path, max_prompt_length=5,
        tokenizer=_FakeTokenizer(), chat_parser=_FakeParser(), per_step_dump_cap=1,
    )
    for step in (1, 2):
        for i in range(3):
            probe.check_and_dump(
                _msgs(20), run_id=f"r{step}_{i}", conversation_id="c",
                event_type="query", event="memory_op", step_count=i, event_step_count=i,
                phase="train", global_step=step,
            )
    assert len(list((tmp_path / "truncations" / "train" / "step_0001").glob("*.json"))) == 1
    assert len(list((tmp_path / "truncations" / "train" / "step_0002").glob("*.json"))) == 1


def test_measurement_failure_does_not_raise(tmp_path):
    class _BoomParser:
        def parse(self, *a, **k):
            raise RuntimeError("boom")

    probe = TruncationProbe(
        output_dir=tmp_path, max_prompt_length=10,
        tokenizer=_FakeTokenizer(), chat_parser=_BoomParser(),
    )
    # A parser failure must be swallowed (returns 0 length => not flagged),
    # never propagated into the rollout.
    assert probe.check_and_dump(
        _msgs(50), run_id="r", conversation_id="c",
        event_type="query", event=None, step_count=1, event_step_count=1,
    ) is None


def test_safe_slug_sanitizes():
    assert _safe_slug("ep_240101/foo bar") == "ep_240101_foo_bar"
    assert _safe_slug("") == "unknown"
