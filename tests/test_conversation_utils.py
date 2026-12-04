"""Tests for conversation_utils: token estimation, formatting, truncation."""
from __future__ import annotations

from uni_mem.data.conversation_utils import (
    build_dia_to_chunk_index,
    estimate_tokens,
    evidence_owning_chunks,
    format_conversation,
    max_session_date,
    parse_session_date,
    resolve_evidence,
    truncate_conversation,
)


def test_estimate_tokens_scales_with_length():
    assert estimate_tokens("") >= 1  # min floor
    short = estimate_tokens("hi")
    long = estimate_tokens("hi " * 1000)
    assert long > short * 50


def test_format_conversation_renders_roles_and_system_markers():
    turns = [
        {"role": "system", "content": "[Session 1 date: 2023-01-01]"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    out = format_conversation(turns)
    lines = out.splitlines()
    assert lines[0] == "[Session 1 date: 2023-01-01]"
    assert lines[1].startswith("user:")
    assert lines[2].startswith("assistant:")


def test_format_conversation_uses_speaker_when_present():
    """Mem0-aligned: if a turn carries a ``speaker`` field, the prefix uses
    the speaker name instead of the generic role. Falls back to role when
    speaker is missing or blank."""
    turns = [
        {"role": "system", "content": "[Session 1 date: 2023-01-01]"},
        {"role": "user", "content": "hello", "speaker": "Caroline"},
        {"role": "assistant", "content": "hi", "speaker": "Mel"},
        {"role": "user", "content": "fallback"},  # no speaker → role
        {"role": "user", "content": "blank speaker", "speaker": "  "},  # blank → role
    ]
    lines = format_conversation(turns).splitlines()
    assert lines[0] == "[Session 1 date: 2023-01-01]"
    assert lines[1] == "Caroline: hello"
    assert lines[2] == "Mel: hi"
    assert lines[3] == "user: fallback"
    assert lines[4] == "user: blank speaker"


def test_format_conversation_emits_observation_date_from_date_field():
    """New mem0-aligned schema: turns carry a ``date`` field (no system marker).
    format_conversation emits a normalized ``Observation Date:`` line at each
    date change. Raw LoCoMo date strings ("1:56 pm on 8 May, 2023") are
    normalized to "8 May, 2023"."""
    turns = [
        {"role": "user", "content": "hi", "speaker": "Caroline", "date": "1:56 pm on 8 May, 2023"},
        {"role": "assistant", "content": "hello", "speaker": "Mel", "date": "1:56 pm on 8 May, 2023"},
    ]
    lines = format_conversation(turns).splitlines()
    assert lines[0] == "Observation Date: 8 May, 2023"
    assert lines[1] == "Caroline: hi"
    assert lines[2] == "Mel: hello"


def test_format_conversation_marks_each_session_boundary():
    """A whole-conversation chunk spanning multiple sessions emits one
    Observation Date marker per date change, in order."""
    turns = [
        {"role": "user", "content": "a", "speaker": "Caroline", "date": "August 15, 2023"},
        {"role": "assistant", "content": "b", "speaker": "Mel", "date": "August 15, 2023"},
        {"role": "user", "content": "c", "speaker": "Caroline", "date": "August 20, 2023"},
    ]
    lines = format_conversation(turns).splitlines()
    assert lines == [
        "Observation Date: 15 August, 2023",
        "Caroline: a",
        "Mel: b",
        "Observation Date: 20 August, 2023",
        "Caroline: c",
    ]


def test_format_conversation_skips_observation_date_when_unparseable_uses_raw():
    """Unparseable date falls back to the raw string rather than dropping it."""
    turns = [{"role": "user", "content": "x", "date": "sometime in spring"}]
    lines = format_conversation(turns).splitlines()
    assert lines[0] == "Observation Date: sometime in spring"
    assert lines[1] == "user: x"


def test_truncate_keeps_all_system_markers_and_recent_turns():
    turns = [
        {"role": "system", "content": "[S1]"},
        {"role": "user", "content": "x" * 400},  # ~100 tokens
        {"role": "assistant", "content": "y" * 400},
        {"role": "system", "content": "[S2]"},
        {"role": "user", "content": "z" * 400},
        {"role": "assistant", "content": "recent answer"},
    ]
    kept = truncate_conversation(turns, budget_tokens=50)

    # All system markers preserved
    sys_kept = [t for t in kept if t["role"] == "system"]
    assert len(sys_kept) == 2

    # Most recent non-system turn ("recent answer") must be kept
    contents = [t["content"] for t in kept]
    assert "recent answer" in contents


def test_truncate_returns_empty_for_empty_input():
    assert truncate_conversation([], budget_tokens=100) == []


def test_truncate_preserves_original_order():
    turns = [
        {"role": "system", "content": "[S1]"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "system", "content": "[S2]"},
        {"role": "user", "content": "c"},
    ]
    kept = truncate_conversation(turns, budget_tokens=10000)  # generous budget keeps all
    assert kept == turns


# -------------------------------------------------------- mem0-aligned prompt plumbing


def test_parse_session_date_handles_real_locomo_format():
    d = parse_session_date("1:56 pm on 8 May, 2023")
    assert d is not None and (d.year, d.month, d.day) == (2023, 5, 8)


def test_parse_session_date_handles_month_first_format():
    d = parse_session_date("August 22, 2023")
    assert d is not None and (d.year, d.month, d.day) == (2023, 8, 22)


def test_parse_session_date_returns_none_for_garbage():
    assert parse_session_date("") is None
    assert parse_session_date("tuesday next week") is None


def test_max_session_date_picks_latest_by_date_not_string():
    # Lex order would put "August 15" after "August 22"; date order must win.
    conv = {
        "session_1": [],
        "session_1_date_time": "August 15, 2023",
        "session_2": [],
        "session_2_date_time": "August 22, 2023",
        "session_3": [],
        "session_3_date_time": "September 5, 2023",
    }
    assert max_session_date(conv) == "September 5, 2023"


def test_max_session_date_ignores_non_session_keys_and_bad_dates():
    conv = {
        "speaker_a": "Nate",
        "session_1_date_time": "garbage",
        "session_2": [],
        "session_2_date_time": "January 1, 2024",
    }
    assert max_session_date(conv) == "January 1, 2024"


def test_max_session_date_empty_for_no_parseable_dates():
    assert max_session_date({}) == ""
    assert max_session_date({"session_1_date_time": "????"}) == ""


def test_resolve_evidence_groups_by_session_with_headers(sample_locomo_record):
    conv = sample_locomo_record["conversation"]
    out = resolve_evidence(conv, ["D1:1", "D2:1"])
    # Header includes pretty-formatted date.
    assert "Session 1 (15 August, 2023)" in out
    assert "Session 2 (22 August, 2023)" in out
    # Speaker + text rendered verbatim.
    assert "- Nate: Hi Joanna!" in out
    assert "- Nate: We had pizza last week." in out
    # Sessions must appear in numeric order.
    assert out.index("Session 1") < out.index("Session 2")


def test_resolve_evidence_skips_unresolvable_ids(sample_locomo_record):
    conv = sample_locomo_record["conversation"]
    # D9:99 doesn't exist; "not-a-format" is malformed. Valid ids still resolve.
    out = resolve_evidence(conv, ["D9:99", "not-a-format", "D1:2"])
    assert "Session 1" in out
    assert "Hey Nate" in out
    assert "D9:99" not in out


def test_resolve_evidence_empty_input():
    assert resolve_evidence({"session_1": []}, []) == ""


# -------------------------------------------------- evidence → ingest chunk linking


def _chunk(*dia_ids: str) -> list[dict]:
    return [{"dia_id": d, "role": "user", "content": "x"} for d in dia_ids]


def test_build_dia_to_chunk_index_maps_turn_to_its_chunk():
    chunks = [_chunk("D1:1", "D1:2"), _chunk("D1:3"), _chunk("D2:1", "D2:2")]
    m = build_dia_to_chunk_index(chunks)
    assert m == {"D1:1": 0, "D1:2": 0, "D1:3": 1, "D2:1": 2, "D2:2": 2}


def test_build_dia_to_chunk_index_canonicalizes_zero_padding():
    # A turn whose dia_id is zero-padded ("D30:05") is keyed by the canonical
    # "D30:5" so evidence written without padding still matches.
    m = build_dia_to_chunk_index([_chunk("D30:05")])
    assert m == {"D30:5": 0}


def test_build_dia_to_chunk_index_skips_turns_without_dia_id():
    chunks = [[{"role": "system", "content": "[S1]"}, {"dia_id": "D1:1"}]]
    assert build_dia_to_chunk_index(chunks) == {"D1:1": 0}


def test_build_dia_to_chunk_index_first_chunk_wins_on_duplicate():
    m = build_dia_to_chunk_index([_chunk("D1:1"), _chunk("D1:1")])
    assert m == {"D1:1": 0}


def test_evidence_owning_chunks_dedupes_and_sorts():
    dia_to_chunk = {"D1:1": 0, "D1:2": 0, "D1:3": 1, "D2:1": 2}
    # Two evidence ids in chunk 0 + one in chunk 2 → {0, 2}, sorted.
    assert evidence_owning_chunks(["D2:1", "D1:1", "D1:2"], dia_to_chunk) == [0, 2]


def test_evidence_owning_chunks_handles_packed_ids():
    dia_to_chunk = {"D8:6": 1, "D9:17": 3}
    assert evidence_owning_chunks(["D8:6; D9:17"], dia_to_chunk) == [1, 3]


def test_evidence_owning_chunks_drops_uningested_evidence():
    # Evidence whose turn never made it into a chunk (truncated / missing) is
    # silently dropped → empty result signals "no evidence was ingestable".
    dia_to_chunk = {"D1:1": 0}
    assert evidence_owning_chunks(["D9:99"], dia_to_chunk) == []
    assert evidence_owning_chunks(None, dia_to_chunk) == []
    assert evidence_owning_chunks([], dia_to_chunk) == []


def test_evidence_owning_chunks_matches_zero_padded_index_key():
    # Index built from a padded turn is keyed canonically; padded evidence resolves.
    dia_to_chunk = build_dia_to_chunk_index([_chunk("D30:05")])
    assert evidence_owning_chunks(["D30:5"], dia_to_chunk) == [0]
    assert evidence_owning_chunks(["D30:05"], dia_to_chunk) == [0]

