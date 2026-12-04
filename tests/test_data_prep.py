"""Tests for LoCoMo / LongMemEval parsing logic.

Tests exercise pure parsing functions only; rllm DatasetRegistry registration
is covered by smoke runs on the remote A800 (locally we can't import rllm).
"""
from __future__ import annotations

import json

import pytest

from uni_mem.data.prepare_locomo import (
    _build_photo_tag,
    _coerce_category,
    _evidence_session_set,
    _flatten_conversation,
    _normalize_qa,
    _prefix_reference_date,
    build_prefix_rows,
    expand_with_frozen_qa_subsets,
    filter_qa_by_category,
    make_prefix_row,
    parse_locomo_file,
    parse_locomo_record,
    split_train_test,
)
from uni_mem.data.prepare_longmemeval import (
    parse_longmemeval_file,
    parse_longmemeval_record,
)


# ----------------------- LoCoMo -----------------------


def test_locomo_flatten_orders_sessions_numerically(sample_locomo_record):
    turns = _flatten_conversation(sample_locomo_record["conversation"])
    # New shape: no system marker turns; date is a per-turn field.
    assert all(t["role"] != "system" for t in turns)
    session_ids = [t["session_id"] for t in turns]
    assert session_ids == sorted(session_ids)
    # session_1 turns carry the session_1 date; session_2 turns carry session_2 date.
    by_session = {t["session_id"]: t["date"] for t in turns}
    assert by_session[1] == "August 15, 2023"
    assert by_session[2] == "August 22, 2023"


def test_locomo_flatten_assigns_user_assistant_roles(sample_locomo_record):
    turns = _flatten_conversation(sample_locomo_record["conversation"])
    # Nate is speaker_a → user
    assert turns[0]["role"] == "user"
    assert turns[0]["speaker"] == "Nate"
    # Joanna → assistant
    assert turns[1]["role"] == "assistant"
    assert turns[1]["speaker"] == "Joanna"


def test_locomo_flatten_preserves_dia_id_and_session_id(sample_locomo_record):
    turns = _flatten_conversation(sample_locomo_record["conversation"])
    assert turns[0]["dia_id"] == "D1:1"
    assert turns[0]["session_id"] == 1
    assert turns[2]["session_id"] == 2


def test_locomo_normalize_qa_str_to_list_uniformly(sample_locomo_record):
    qa = _normalize_qa(sample_locomo_record["qa"])
    assert isinstance(qa[0]["answer"], list) and qa[0]["answer"] == ["pizza"]
    assert qa[1]["answer"] == ["August 22, 2023", "August 22"]


def test_locomo_normalize_qa_resolves_evidence_and_reference_date(sample_locomo_record):
    """When conv is passed, normalize should resolve evidence + attach reference_date."""
    qa = _normalize_qa(
        sample_locomo_record["qa"],
        conv=sample_locomo_record["conversation"],
        reference_date="August 22, 2023",
    )
    assert qa[0]["reference_date"] == "August 22, 2023"
    assert qa[0]["evidence"] == ["D2:1"]
    # "We had pizza last week." is D2:1; resolver should emit it verbatim.
    assert "pizza last week" in qa[0]["evidence_text"]
    assert "Session 2" in qa[0]["evidence_text"]


def test_locomo_parse_record_attaches_reference_date_and_evidence(sample_locomo_record):
    row = parse_locomo_record(sample_locomo_record)
    # max(August 15, August 22) = August 22 verbatim string
    assert row["reference_date"] == "August 22, 2023"
    assert row["qa_pairs"][0]["reference_date"] == "August 22, 2023"
    assert "pizza last week" in row["qa_pairs"][0]["evidence_text"]


def test_locomo_parse_record_full_schema(sample_locomo_record):
    row = parse_locomo_record(sample_locomo_record)
    for key in ("conversation_id", "conversation", "qa_pairs", "data_source", "question", "ground_truth"):
        assert key in row, f"missing key: {key}"
    assert row["data_source"] == "locomo"
    assert row["conversation_id"] == "sample_001"
    assert len(row["qa_pairs"]) == 2
    # ground_truth flattens all answers
    assert "pizza" in row["ground_truth"]
    assert "August 22" in row["ground_truth"]


def test_locomo_parse_file_roundtrip(tmp_path, sample_locomo_record):
    p = tmp_path / "tiny.json"
    p.write_text(json.dumps([sample_locomo_record, sample_locomo_record]))
    rows = parse_locomo_file(p)
    assert len(rows) == 2
    assert rows[0]["data_source"] == "locomo"


def test_locomo_parse_file_rejects_non_list(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"oops": True}))
    with pytest.raises(ValueError):
        parse_locomo_file(p)


def test_split_train_test_deterministic_with_seed():
    rows = [{"conversation_id": str(i)} for i in range(10)]
    a_train, a_test = split_train_test(rows, train_ratio=0.8, seed=42)
    b_train, b_test = split_train_test(rows, train_ratio=0.8, seed=42)
    assert a_train == b_train and a_test == b_test
    assert len(a_train) + len(a_test) == 10
    assert len(a_train) == 8


def test_split_full_test_registers_all_rows_in_test():
    """full_test=True overlays the entire pool as the test split so eval can
    be compared apples-to-apples with external baselines that report on all
    10 conversations. Train is still sliced by train_ratio."""
    rows = [{"conversation_id": str(i)} for i in range(10)]
    train, test = split_train_test(rows, train_ratio=0.8, seed=42, full_test=True)
    assert len(train) == 8
    assert len(test) == 10
    # Test contains every row in the pool — same ids as input.
    test_ids = {r["conversation_id"] for r in test}
    assert test_ids == {str(i) for i in range(10)}
    # Train is a subset of test under full_test.
    train_ids = {r["conversation_id"] for r in train}
    assert train_ids.issubset(test_ids)


def test_split_full_test_preserves_shuffle_determinism():
    rows = [{"conversation_id": str(i)} for i in range(10)]
    a_train, a_test = split_train_test(rows, train_ratio=0.8, seed=42, full_test=True)
    b_train, b_test = split_train_test(rows, train_ratio=0.8, seed=42, full_test=True)
    assert a_train == b_train and a_test == b_test


def test_split_train_ratio_one_leaves_empty_test_when_not_full():
    """Guard against the previous max(1, ...) bug where train_ratio=1.0 would
    still leave test non-empty. cut should saturate at len(rows)."""
    rows = [{"conversation_id": str(i)} for i in range(10)]
    train, test = split_train_test(rows, train_ratio=1.0, seed=42)
    assert len(train) == 10
    assert test == []


# ----------------------- mem0-aligned: photo tag + category int -----------------------


def test_build_photo_tag_query_and_blip():
    raw = {"text": "look", "blip_caption": "a dog walking past a wall", "query": "dog wall"}
    assert _build_photo_tag(raw) == "[Sharing image - query: dog wall. The image shows: a dog walking past a wall]"


def test_build_photo_tag_query_only():
    assert _build_photo_tag({"query": "transgender flag mural"}) == "[Sharing image - query for: transgender flag mural]"


def test_build_photo_tag_blip_only():
    assert _build_photo_tag({"blip_caption": "a sunset"}) == "[Sharing image that shows: a sunset]"


def test_build_photo_tag_none():
    assert _build_photo_tag({"text": "no image here"}) == ""


def test_flatten_conversation_appends_photo_tag(sample_locomo_record_with_photo):
    turns = _flatten_conversation(sample_locomo_record_with_photo["conversation"])
    chat = [t for t in turns if t["role"] != "system"]
    # Caroline's turn has both text and image — content should be "Look at this [Sharing image ...]"
    assert chat[0]["speaker"] == "Caroline"
    assert chat[0]["content"].startswith("Look at this ")
    assert "[Sharing image - query: dog wall" in chat[0]["content"]
    # Mel's turn has only blip (text=""), content == photo_tag alone
    assert chat[1]["speaker"] == "Mel"
    assert chat[1]["content"] == "[Sharing image that shows: a sunset over the ocean]"


def test_flatten_conversation_drops_empty_turns():
    """A turn with neither text nor image fields is silently dropped."""
    conv = {
        "speaker_a": "A",
        "speaker_b": "B",
        "session_1": [
            {"speaker": "A", "dia_id": "D1:1", "text": ""},
            {"speaker": "B", "dia_id": "D1:2", "text": "hello"},
        ],
        "session_1_date_time": "Jan 1, 2024",
    }
    turns = _flatten_conversation(conv)
    chat = [t for t in turns if t["role"] != "system"]
    assert len(chat) == 1
    assert chat[0]["content"] == "hello"


def test_coerce_category_handles_int_str_and_unknown():
    assert _coerce_category(4) == 4
    assert _coerce_category("4") == 4
    assert _coerce_category("single-hop") == 0
    assert _coerce_category(None) == 0
    assert _coerce_category("") == 0


def test_normalize_qa_stores_category_as_int(sample_locomo_record):
    qa = _normalize_qa(sample_locomo_record["qa"])
    assert qa[0]["category"] == 4
    assert qa[1]["category"] == 2


def test_filter_qa_by_category_drops_excluded():
    qa = [
        {"question": "q1", "category": 4},
        {"question": "q2", "category": 5},
        {"question": "q3", "category": 1},
        {"question": "q4", "category": 5},
    ]
    out = filter_qa_by_category(qa, exclude_categories={5})
    assert [q["question"] for q in out] == ["q1", "q3"]


def test_filter_qa_by_category_no_filter_passthrough():
    qa = [{"question": "q1", "category": 5}]
    assert filter_qa_by_category(qa, None) == qa
    assert filter_qa_by_category(qa, set()) == qa


def test_expand_filters_excluded_categories_before_sampling():
    """Adversarial (cat=5) QA must not enter the GRPO frozen subsets."""
    qa_pairs = (
        [{"question": f"good_{i}", "answer": ["a"], "category": 4} for i in range(20)]
        + [{"question": f"adv_{i}", "answer": ["a"], "category": 5} for i in range(20)]
    )
    rows = [{
        "conversation_id": "c0",
        "conversation": [],
        "qa_pairs": qa_pairs,
        "data_source": "locomo",
    }]
    out = expand_with_frozen_qa_subsets(
        rows, repeat_n=3, qa_sample_size=8, seed=42, exclude_categories={5}
    )
    for r in out:
        for qa in r["qa_pairs"]:
            assert qa["category"] != 5
            assert qa["question"].startswith("good_")


# ----------------------- LoCoMo expand (frozen QA subsets) -----------------------


def _make_row(conv_id: str, num_qa: int, data_source: str = "locomo") -> dict:
    return {
        "conversation_id": conv_id,
        "conversation": [],
        "qa_pairs": [{"question": f"q{i}", "answer": [f"a{i}"]} for i in range(num_qa)],
        "data_source": data_source,
        "question": "placeholder",
        "ground_truth": [f"a{i}" for i in range(num_qa)],
    }


def test_expand_produces_repeat_n_copies_per_row():
    rows = [_make_row("c0", num_qa=20), _make_row("c1", num_qa=20)]
    out = expand_with_frozen_qa_subsets(rows, repeat_n=5, qa_sample_size=8, seed=42)
    assert len(out) == 2 * 5
    # repeat_id stamped 0..4 for each row
    repeat_ids_c0 = [r["repeat_id"] for r in out if r["conversation_id"] == "c0"]
    assert sorted(repeat_ids_c0) == [0, 1, 2, 3, 4]


def test_expand_subset_size_matches_sample_size():
    rows = [_make_row("c0", num_qa=200)]
    out = expand_with_frozen_qa_subsets(rows, repeat_n=3, qa_sample_size=8, seed=42)
    for r in out:
        assert len(r["qa_pairs"]) == 8


def test_expand_is_deterministic_across_runs():
    rows = [_make_row("c0", num_qa=200)]
    out_a = expand_with_frozen_qa_subsets(rows, repeat_n=4, qa_sample_size=8, seed=42)
    out_b = expand_with_frozen_qa_subsets(rows, repeat_n=4, qa_sample_size=8, seed=42)
    # Compare question text per copy — full row equality is fine but this
    # surfaces the meaningful diff if it ever breaks.
    a_questions = [[qa["question"] for qa in r["qa_pairs"]] for r in out_a]
    b_questions = [[qa["question"] for qa in r["qa_pairs"]] for r in out_b]
    assert a_questions == b_questions


def test_expand_different_repeat_ids_get_different_subsets():
    rows = [_make_row("c0", num_qa=200)]
    out = expand_with_frozen_qa_subsets(rows, repeat_n=20, qa_sample_size=8, seed=42)
    subsets = {tuple(qa["question"] for qa in r["qa_pairs"]) for r in out}
    # 20 random samples of size 8 from 200 — all-distinct is overwhelmingly likely.
    assert len(subsets) == 20


def test_expand_different_seeds_produce_different_subsets():
    rows = [_make_row("c0", num_qa=200)]
    out_a = expand_with_frozen_qa_subsets(rows, repeat_n=4, qa_sample_size=8, seed=42)
    out_b = expand_with_frozen_qa_subsets(rows, repeat_n=4, qa_sample_size=8, seed=99)
    a_first = [qa["question"] for qa in out_a[0]["qa_pairs"]]
    b_first = [qa["question"] for qa in out_b[0]["qa_pairs"]]
    assert a_first != b_first


def test_expand_skips_when_qa_count_le_sample_size():
    rows = [_make_row("c0", num_qa=5)]
    out = expand_with_frozen_qa_subsets(rows, repeat_n=3, qa_sample_size=8, seed=42)
    for r in out:
        assert len(r["qa_pairs"]) == 5
        # All copies see the same (full) QA list.
        assert [qa["question"] for qa in r["qa_pairs"]] == [f"q{i}" for i in range(5)]


def test_expand_preserves_full_qa_for_longmemeval():
    rows = [_make_row("c0", num_qa=1, data_source="longmemeval")]
    out = expand_with_frozen_qa_subsets(rows, repeat_n=4, qa_sample_size=8, seed=42)
    for r in out:
        assert len(r["qa_pairs"]) == 1


def test_expand_does_not_mutate_input_qa_pairs():
    rows = [_make_row("c0", num_qa=20)]
    original_questions = [qa["question"] for qa in rows[0]["qa_pairs"]]
    _ = expand_with_frozen_qa_subsets(rows, repeat_n=3, qa_sample_size=8, seed=42)
    assert [qa["question"] for qa in rows[0]["qa_pairs"]] == original_questions


def test_expand_rejects_non_positive_repeat_n():
    with pytest.raises(ValueError):
        expand_with_frozen_qa_subsets([_make_row("c0", 10)], repeat_n=0, qa_sample_size=8)


def test_expand_subset_disabled_when_qa_sample_size_zero():
    rows = [_make_row("c0", num_qa=20)]
    out = expand_with_frozen_qa_subsets(rows, repeat_n=2, qa_sample_size=0, seed=42)
    for r in out:
        assert len(r["qa_pairs"]) == 20


# ----------------------- LoCoMo prefix curriculum (方案 D / E1-1) -----------------------


@pytest.fixture
def multi_session_record() -> dict:
    """A 4-session record with QA whose evidence spans different prefix depths.

    Evidence targets: q1→session 1, q2→session 2, q3→sessions 1&3 (multi-hop),
    q4→session 4, q5→adversarial (no evidence). This lets prefix filtering be
    checked at k=1/2/3/4 with known expected survivors.
    """
    return {
        "sample_id": "multi_001",
        "conversation": {
            "speaker_a": "Ann",
            "speaker_b": "Bob",
            "session_1": [
                {"speaker": "Ann", "dia_id": "D1:1", "text": "I adopted a cat named Zoe."},
            ],
            "session_1_date_time": "January 5, 2024",
            "session_2": [
                {"speaker": "Bob", "dia_id": "D2:1", "text": "I moved to Berlin."},
            ],
            "session_2_date_time": "February 10, 2024",
            "session_3": [
                {"speaker": "Ann", "dia_id": "D3:1", "text": "Zoe is a tabby."},
            ],
            "session_3_date_time": "March 20, 2024",
            "session_4": [
                {"speaker": "Bob", "dia_id": "D4:1", "text": "I started a new job."},
            ],
            "session_4_date_time": "April 15, 2024",
        },
        "qa": [
            {"question": "What is Ann's cat named?", "answer": "Zoe",
             "category": 4, "evidence": ["D1:1"]},
            {"question": "Where did Bob move?", "answer": "Berlin",
             "category": 4, "evidence": ["D2:1"]},
            {"question": "What breed is Ann's cat?", "answer": "tabby",
             "category": 1, "evidence": ["D1:1", "D3:1"]},  # multi-hop 1+3
            {"question": "What did Bob start?", "answer": "a new job",
             "category": 4, "evidence": ["D4:1"]},
            {"question": "What car does Ann drive?", "answer": "no info",
             "category": 5, "evidence": []},  # adversarial, no evidence
        ],
    }


def test_evidence_session_set_parses_sids():
    assert _evidence_session_set(["D1:1", "D3:5"]) == {1, 3}
    assert _evidence_session_set(["D30:05"]) == {30}  # zero-padded still parses
    assert _evidence_session_set(["D1:1; D2:3"]) == {1, 2}  # packed
    assert _evidence_session_set([]) == set()
    assert _evidence_session_set(None) == set()


def test_prefix_k1_keeps_only_session1_qa(multi_session_record):
    row = make_prefix_row(multi_session_record, k=1)
    assert row is not None
    # Only q1 (evidence ⊆ {1}); q3 needs session 3, so it is excluded at k=1.
    questions = {qa["question"] for qa in row["qa_pairs"]}
    assert questions == {"What is Ann's cat named?"}
    # conversation truncated to session 1 only
    assert {t["session_id"] for t in row["conversation"]} == {1}


def test_prefix_k2_keeps_session1_and_2(multi_session_record):
    row = make_prefix_row(multi_session_record, k=2)
    questions = {qa["question"] for qa in row["qa_pairs"]}
    assert questions == {"What is Ann's cat named?", "Where did Bob move?"}
    assert {t["session_id"] for t in row["conversation"]} == {1, 2}


def test_prefix_k3_admits_multihop_once_both_sessions_present(multi_session_record):
    # q3 needs sessions 1 AND 3; at k=3 both are in the prefix, so it is kept.
    row = make_prefix_row(multi_session_record, k=3)
    questions = {qa["question"] for qa in row["qa_pairs"]}
    assert "What breed is Ann's cat?" in questions
    assert "What did Bob start?" not in questions  # session 4 still out
    assert {t["session_id"] for t in row["conversation"]} == {1, 2, 3}


def test_prefix_multihop_excluded_when_one_hop_beyond_cutoff(multi_session_record):
    # At k=2, q3's evidence {1,3} is NOT ⊆ {1,2} → excluded (unanswerable).
    row = make_prefix_row(multi_session_record, k=2)
    assert "What breed is Ann's cat?" not in {qa["question"] for qa in row["qa_pairs"]}


def test_prefix_drops_cat5_adversarial(multi_session_record):
    # cat-5 has empty evidence and is excluded by default regardless of k.
    for k in (1, 2, 3, 4):
        row = make_prefix_row(multi_session_record, k=k)
        assert all(qa["category"] != 5 for qa in row["qa_pairs"])


def test_prefix_conversation_id_suffixed(multi_session_record):
    row = make_prefix_row(multi_session_record, k=2)
    assert row["conversation_id"] == "multi_001@k2"
    assert row["prefix_k"] == 2
    assert row["data_source"] == "locomo"  # semantics unchanged, only name differs


def test_prefix_reference_date_no_future_leak(multi_session_record):
    # At k=2 the reference date must be session 2's date, NOT session 4's —
    # leaking a future anchor would let the answerer reason about un-ingested facts.
    row = make_prefix_row(multi_session_record, k=2)
    assert row["reference_date"] == "February 10, 2024"
    # sanity: full-conversation reference date would have been April
    assert _prefix_reference_date(multi_session_record["conversation"], {1, 2, 3, 4}) \
        == "April 15, 2024"


def test_prefix_ground_truth_matches_kept_qa(multi_session_record):
    row = make_prefix_row(multi_session_record, k=2)
    expected = [a for qa in row["qa_pairs"] for a in qa["answer"]]
    assert row["ground_truth"] == expected


def test_prefix_returns_none_when_no_answerable_qa():
    # A record whose only QA needs a later session → nothing survives at k=1.
    rec = {
        "sample_id": "empty_001",
        "conversation": {
            "speaker_a": "A", "speaker_b": "B",
            "session_1": [{"speaker": "A", "dia_id": "D1:1", "text": "hi"}],
            "session_1_date_time": "Jan 1, 2024",
            "session_2": [{"speaker": "B", "dia_id": "D2:1", "text": "the answer is 42"}],
            "session_2_date_time": "Jan 2, 2024",
        },
        "qa": [{"question": "answer?", "answer": "42", "category": 4, "evidence": ["D2:1"]}],
    }
    assert make_prefix_row(rec, k=1) is None


def test_prefix_k_beyond_session_count_keeps_all(multi_session_record):
    # k larger than the number of sessions is a no-op cap (whole conversation).
    row = make_prefix_row(multi_session_record, k=99)
    assert {t["session_id"] for t in row["conversation"]} == {1, 2, 3, 4}


def test_prefix_rejects_nonpositive_k(multi_session_record):
    with pytest.raises(ValueError):
        make_prefix_row(multi_session_record, k=0)


def test_build_prefix_rows_drops_empty(multi_session_record):
    empty_rec = {
        "sample_id": "empty_002",
        "conversation": {
            "speaker_a": "A", "speaker_b": "B",
            "session_1": [{"speaker": "A", "dia_id": "D1:1", "text": "hi"}],
            "session_1_date_time": "Jan 1, 2024",
            "session_2": [{"speaker": "B", "dia_id": "D2:1", "text": "later fact"}],
            "session_2_date_time": "Jan 2, 2024",
        },
        "qa": [{"question": "q?", "answer": "x", "category": 4, "evidence": ["D2:1"]}],
    }
    rows = build_prefix_rows([multi_session_record, empty_rec], k=1)
    # only multi_session_record yields an answerable k=1 prefix
    assert len(rows) == 1
    assert rows[0]["conversation_id"] == "multi_001@k1"


def test_prefix_env_ingest_cutoff_clean(multi_session_record):
    """E1-1 判据: env chunk-building over a prefix row never ingests a
    session > k turn (cutoff is clean at the source, env unchanged)."""
    from uni_mem.environments.agentic_memory_env import AgenticMemoryEnv

    row = make_prefix_row(multi_session_record, k=2)
    env = AgenticMemoryEnv.__new__(AgenticMemoryEnv)
    env.ingestion_chunk_size = 2  # chunk=2 (training config)
    chunks = env._build_chunks(row["conversation"])
    ingested_sids = {
        t.get("session_id")
        for ch in chunks for t in ch
        if isinstance(t, dict) and t.get("role") != "system"
    }
    assert ingested_sids <= {1, 2}, f"leaked sessions >2 into ingest: {ingested_sids}"
    # every kept QA is answerable from the ingested prefix
    for qa in row["qa_pairs"]:
        assert _evidence_session_set(qa["evidence"]) <= {1, 2}


# ----------------------- LongMemEval -----------------------


def test_longmemeval_parse_record_single_qa(sample_longmemeval_record):
    row = parse_longmemeval_record(sample_longmemeval_record)
    assert row["data_source"] == "longmemeval"
    assert row["conversation_id"] == "q_042"
    # exactly one QA per record (1 question / 1 answer granularity)
    assert len(row["qa_pairs"]) == 1
    qa = row["qa_pairs"][0]
    assert qa["answer"] == ["Rust"]
    assert qa["category"] == "multi-session"


def test_longmemeval_haystack_carries_per_turn_date(sample_longmemeval_record):
    row = parse_longmemeval_record(sample_longmemeval_record)
    turns = row["conversation"]
    # New shape: no system marker, each turn has its own date.
    assert all(t["role"] != "system" for t in turns)
    by_session = {t["session_id"]: t["date"] for t in turns}
    assert by_session[1] == "2024-01-03"
    assert by_session[5] == "2024-02-10"


def test_longmemeval_preserves_has_answer_flag(sample_longmemeval_record):
    row = parse_longmemeval_record(sample_longmemeval_record)
    answer_turns = [t for t in row["conversation"] if t.get("has_answer")]
    assert len(answer_turns) == 1
    assert "Rust ownership" in answer_turns[0]["content"]


def test_longmemeval_parse_file_roundtrip(tmp_path, sample_longmemeval_record):
    p = tmp_path / "tiny.json"
    p.write_text(json.dumps([sample_longmemeval_record]))
    rows = parse_longmemeval_file(p)
    assert len(rows) == 1
    assert rows[0]["data_source"] == "longmemeval"
