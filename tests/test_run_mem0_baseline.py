"""Tests for ``rl4memory/eval/run_mem0_baseline.py``.

Focus on the retry-aware behavior added in the API-flake hardening pass:
- ``_ingest_conversation`` retries memory.add on transient errors.
- ``_ingest_conversation`` logs warning + skips chunk after exhausted retries.
- ``_run_inference`` counts answerer failures and returns the count.

Plus the mem0-aligned wiring:
- ``_group_turns_by_session`` prefixes content with the speaker name and
  surfaces a unix-epoch session timestamp when the date string parses.
- ``_ingest_conversation`` injects ``metadata["created_at"]`` (ISO-8601 derived
  from session_epoch) so mem0ai stamps the right date on each memory instead
  of falling through to ``datetime.now()``. mem0ai 2.x ``Memory.add`` is
  keyword-only and does NOT accept ``timestamp=``, so metadata is the only
  channel that survives.
- ``_run_inference`` filters out QAs whose category is in ``exclude_categories``.
- ``_parse_exclude_categories`` accepts the LoCoMo flag formats.
"""
from __future__ import annotations


import pytest

from uni_mem.eval.run_mem0_baseline import (
    _group_turns_by_session,
    _ingest_conversation,
    _parse_exclude_categories,
)


class _ScriptedMemory:
    """Mem0-shaped fake. ``add`` consumes a script: each item is either an
    Exception (raise it) or None (succeed). Records every kwargs dict so we
    can introspect what was sent."""

    def __init__(self, script):
        self._script = list(script)
        self.calls = 0
        self.last_kwargs: list[dict] = []

    def add(self, **kwargs):
        self.calls += 1
        self.last_kwargs.append(dict(kwargs))
        if not self._script:
            raise RuntimeError("scripted memory exhausted")
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _make_conversation():
    """Two sessions, 4 turns total → with chunk_size=2, 2 add calls.

    Real LoCoMo turns carry ``speaker``; we pass it through so the speaker
    prefix in the message content is exercised.
    """
    return [
        {"role": "system", "content": "[Session 1 date: 1:00 pm on 1 May, 2023]", "session_id": 1},
        {"role": "user", "content": "hello", "session_id": 1, "speaker": "Alice"},
        {"role": "assistant", "content": "hi", "session_id": 1, "speaker": "Bob"},
        {"role": "system", "content": "[Session 2 date: 2:00 pm on 2 May, 2023]", "session_id": 2},
        {"role": "user", "content": "morning", "session_id": 2, "speaker": "Alice"},
        {"role": "assistant", "content": "morning", "session_id": 2, "speaker": "Bob"},
    ]


def test_parse_exclude_categories_default_and_empty():
    assert _parse_exclude_categories("5") == {5}
    assert _parse_exclude_categories("4,5") == {4, 5}
    assert _parse_exclude_categories("") == set()
    assert _parse_exclude_categories("  ") == set()


def test_parse_exclude_categories_rejects_garbage():
    with pytest.raises(ValueError):
        _parse_exclude_categories("4,foo,5")


def test_group_turns_prefixes_speaker_and_extracts_epoch():
    grouped = _group_turns_by_session(_make_conversation())
    assert len(grouped) == 2

    sid1, date1, epoch1, msgs1 = grouped[0]
    assert sid1 == 1
    assert date1 == "1:00 pm on 1 May, 2023"
    assert epoch1 is not None  # 2023-05-01 13:00 UTC (or session-date midnight)
    assert msgs1 == [
        {"role": "user", "content": "Alice: hello"},
        {"role": "assistant", "content": "Bob: hi"},
    ]

    sid2, _, epoch2, msgs2 = grouped[1]
    assert sid2 == 2
    # Sessions sort by id; epoch2 strictly later than epoch1.
    assert epoch2 > epoch1
    assert msgs2[0]["content"] == "Alice: morning"


def test_group_turns_handles_missing_speaker_gracefully():
    """No ``speaker`` field → fall back to bare content (no prefix)."""
    conv = [
        {"role": "system", "content": "[Session 1 date: ]", "session_id": 1},
        {"role": "user", "content": "no-speaker turn", "session_id": 1},
    ]
    grouped = _group_turns_by_session(conv)
    assert grouped[0][3][0]["content"] == "no-speaker turn"
    assert grouped[0][2] is None  # unparseable date → no epoch


def test_group_turns_reads_per_turn_date_field():
    """New prepare shape: date is a structured per-turn field; no system marker."""
    conv = [
        {"role": "user", "content": "hello", "session_id": 1,
         "speaker": "Alice", "date": "1:00 pm on 1 May, 2023"},
        {"role": "assistant", "content": "hi", "session_id": 1,
         "speaker": "Bob", "date": "1:00 pm on 1 May, 2023"},
        {"role": "user", "content": "morning", "session_id": 2,
         "speaker": "Alice", "date": "2:00 pm on 2 May, 2023"},
    ]
    grouped = _group_turns_by_session(conv)
    assert len(grouped) == 2
    sid1, date1, epoch1, msgs1 = grouped[0]
    assert sid1 == 1
    assert date1 == "1:00 pm on 1 May, 2023"
    assert epoch1 is not None
    assert msgs1[0]["content"] == "Alice: hello"
    sid2, date2, epoch2, _ = grouped[1]
    assert sid2 == 2
    assert date2 == "2:00 pm on 2 May, 2023"
    assert epoch2 > epoch1


def test_ingest_conversation_retries_transient_then_succeeds(monkeypatch):
    """First add throws ConnectionError twice, third try succeeds. Other adds OK."""
    monkeypatch.setattr("uni_mem.utils.retry.time.sleep", lambda s: None)

    mem = _ScriptedMemory([
        ConnectionError("boom 1"),
        ConnectionError("boom 2"),
        None,  # session 1 chunk 0 finally lands
        None,  # session 2 chunk 0
    ])
    n = _ingest_conversation(
        mem, run_id="test", conversation=_make_conversation(),
        chunk_size=2,
        retry_max_retries=5, retry_backoff_initial=0.01, retry_backoff_max=0.1,
    )
    assert n == 2  # two successful add calls
    assert mem.calls == 4  # 2 retries + 2 successful chunks
    # Each successful add carries created_at metadata derived from the session
    # date so mem0 stamps the memory with the session date (not datetime.now()).
    # mem0ai 2.x Memory.add has no `timestamp=` kwarg — metadata.created_at is
    # the only viable channel.
    last = mem.last_kwargs[-1]
    assert "timestamp" not in last  # mem0ai 2.x doesn't accept this kwarg
    assert last["metadata"]["session_id"] == 2
    iso = last["metadata"]["created_at"]
    from datetime import datetime, timezone
    from uni_mem.data.conversation_utils import parse_session_date
    expected_epoch = int(
        parse_session_date("2:00 pm on 2 May, 2023")
        .replace(tzinfo=timezone.utc).timestamp()
    )
    assert datetime.fromisoformat(iso).astimezone(timezone.utc).timestamp() == expected_epoch


def test_ingest_conversation_omits_created_at_when_date_unparseable(monkeypatch):
    """A session with no parseable date → no created_at injection.

    mem0ai falls back to datetime.now() in this case; that's acceptable because
    we have no better signal. The important contract is that we don't crash and
    we don't inject a bogus created_at.
    """
    monkeypatch.setattr("uni_mem.utils.retry.time.sleep", lambda s: None)

    mem = _ScriptedMemory([None])
    conv = [
        {"role": "system", "content": "[Session 1 date: ]", "session_id": 1},
        {"role": "user", "content": "x", "session_id": 1, "speaker": "Alice"},
    ]
    n = _ingest_conversation(
        mem, run_id="test", conversation=conv, chunk_size=2,
        retry_max_retries=2, retry_backoff_initial=0.01, retry_backoff_max=0.1,
    )
    assert n == 1
    last = mem.last_kwargs[-1]
    assert "created_at" not in last["metadata"]


def test_ingest_conversation_skips_chunk_when_retries_exhausted(monkeypatch, caplog):
    """If add fails all retries, that chunk is dropped (warn) but run continues."""
    monkeypatch.setattr("uni_mem.utils.retry.time.sleep", lambda s: None)

    mem = _ScriptedMemory([
        ConnectionError("perma 1"),
        ConnectionError("perma 2"),
        ConnectionError("perma 3"),  # session 1 chunk 0 dies
        None,  # session 2 chunk 0 succeeds
    ])
    with caplog.at_level("WARNING"):
        n = _ingest_conversation(
            mem, run_id="test", conversation=_make_conversation(),
            chunk_size=2,
            retry_max_retries=3, retry_backoff_initial=0.01, retry_backoff_max=0.1,
        )
    assert n == 1
    assert mem.calls == 4  # 3 failed attempts + 1 successful chunk
    assert any("memory.add failed" in m for m in caplog.messages)


# ---------------------------------------------------------- _run_inference


class _OkMemory:
    """Mem0 fake whose add/search always succeeds. add records nothing; search
    returns one canned memory."""

    def add(self, **kwargs):
        return {"results": []}

    def search(self, **kwargs):
        return {"results": [{"id": "m1", "memory": "fact"}]}


class _FlakyAnswerer:
    """Synthesize succeeds for half the questions and fails for the rest."""

    def __init__(self, fail_indices):
        self._fail = set(fail_indices)
        self._call = -1

    def synthesize(self, question, memories, *, reference_date=""):
        self._call += 1
        if self._call in self._fail:
            raise RuntimeError(f"answerer boom q#{self._call}")
        return f"answer {self._call}"


def test_run_inference_counts_answerer_failures(monkeypatch):
    """answerer_failures must reflect the number of QAs that exhausted retries."""
    from uni_mem.eval import run_mem0_baseline as mod

    # Bypass real mem0 factory.
    fake_memory = _OkMemory()

    class _FakeFactory:
        @staticmethod
        def get_or_create(run_id):
            return fake_memory

        @staticmethod
        def cleanup(run_id):
            pass

    monkeypatch.setattr("uni_mem.tools.mem0_factory.Mem0Factory", _FakeFactory)
    monkeypatch.setattr("uni_mem.utils.retry.time.sleep", lambda s: None)

    tasks = [
        {
            "conversation_id": "conv-1",
            "conversation": _make_conversation(),
            "qa_pairs": [
                {"question": "q0", "answer": ["a0"], "category": 4},
                {"question": "q1", "answer": ["a1"], "category": 4},
                {"question": "q2", "answer": ["a2"], "category": 4},
            ],
            "reference_date": "2023-05-02",
        }
    ]
    answerer = _FlakyAnswerer(fail_indices={1})  # q#1 fails, q#0/q#2 ok

    records, n_fail = mod._run_inference(
        tasks, search_limit=5, answerer=answerer, max_pred_len=100, chunk_size=2,
        retry_max_retries=2, retry_backoff_initial=0.01, retry_backoff_max=0.1,
    )

    assert len(records) == 3
    assert n_fail == 1
    assert records[1].pred_raw == ""  # failed answerer falls through to empty
    assert records[0].pred_raw == "answer 0"
    assert records[2].pred_raw == "answer 2"


def test_run_inference_skips_excluded_categories(monkeypatch):
    """QA whose category ∈ exclude_categories is dropped before search/answerer."""
    from uni_mem.eval import run_mem0_baseline as mod

    fake_memory = _OkMemory()

    class _FakeFactory:
        @staticmethod
        def get_or_create(run_id):
            return fake_memory

        @staticmethod
        def cleanup(run_id):
            pass

    monkeypatch.setattr("uni_mem.tools.mem0_factory.Mem0Factory", _FakeFactory)
    monkeypatch.setattr("uni_mem.utils.retry.time.sleep", lambda s: None)

    counter = {"calls": 0}

    class _CountingAnswerer:
        def synthesize(self, question, memories, *, reference_date=""):
            counter["calls"] += 1
            return "ANSWER: ok"

    tasks = [
        {
            "conversation_id": "c1",
            "conversation": _make_conversation(),
            "qa_pairs": [
                {"question": "q0", "answer": ["a"], "category": 4},
                {"question": "q1", "answer": ["a"], "category": 5},  # excluded
                {"question": "q2", "answer": ["a"], "category": 1},
                {"question": "q3", "answer": ["a"], "category": 5},  # excluded
            ],
            "reference_date": "2023-05-02",
        }
    ]

    records, _ = mod._run_inference(
        tasks, search_limit=5, answerer=_CountingAnswerer(), max_pred_len=100,
        chunk_size=2, exclude_categories={5},
        retry_max_retries=2, retry_backoff_initial=0.01, retry_backoff_max=0.1,
    )

    assert len(records) == 2
    # Only cat=4 and cat=1 survive.
    assert {r.category for r in records} == {"4", "1"}
    # Synthesize was called twice (once per kept QA).
    assert counter["calls"] == 2


# ---------------------------------------------------------- retrieved_memories + parallelism


class _RichSearchMemory:
    """Mem0 fake whose ``search`` returns memories with the full set of fields we
    want to keep in records.json (id, memory, score, metadata) plus an extra
    field that should be stripped by ``_compact_memory_for_records``."""

    def __init__(self):
        self.add_calls = 0
        self.search_calls = 0

    def add(self, **kwargs):
        self.add_calls += 1
        return {"results": []}

    def search(self, **kwargs):
        self.search_calls += 1
        return {
            "results": [
                {
                    "id": "m1",
                    "memory": "Alice likes tea",
                    "score": 0.9,
                    "metadata": {"session_id": 1, "session_date": "2023-05-01"},
                    "hash": "should-not-be-kept-in-record",
                },
                {
                    "id": "m2",
                    "memory": "Bob plays guitar",
                    "score": 0.5,
                    "metadata": {"session_id": 2},
                },
            ]
        }


def _install_fake_factory(monkeypatch, memory):
    class _FakeFactory:
        @staticmethod
        def get_or_create(run_id):
            return memory

        @staticmethod
        def cleanup(run_id):
            pass

    monkeypatch.setattr("uni_mem.tools.mem0_factory.Mem0Factory", _FakeFactory)
    monkeypatch.setattr("uni_mem.utils.retry.time.sleep", lambda s: None)


def _build_tasks(n_tasks: int, n_qas: int):
    return [
        {
            "conversation_id": f"conv-{ti}",
            "conversation": _make_conversation(),
            "qa_pairs": [
                {"question": f"q{ti}_{qi}", "answer": [f"a{ti}_{qi}"], "category": 4}
                for qi in range(n_qas)
            ],
            "reference_date": "2023-05-02",
        }
        for ti in range(n_tasks)
    ]


class _EchoAnswerer:
    """Deterministic answerer: returns "ANSWER: <question>" so identical input
    yields identical output regardless of call order under threading."""

    def synthesize(self, question, memories, *, reference_date=""):
        return f"ANSWER: {question}"


def test_run_inference_populates_retrieved_memories(monkeypatch):
    """Each EvalRecord must carry the search hits trimmed to {id, memory, score, metadata}."""
    from uni_mem.eval import run_mem0_baseline as mod

    mem = _RichSearchMemory()
    _install_fake_factory(monkeypatch, mem)
    tasks = _build_tasks(n_tasks=1, n_qas=2)

    records, _ = mod._run_inference(
        tasks, search_limit=5, answerer=_EchoAnswerer(), max_pred_len=100,
        chunk_size=2, retry_max_retries=2,
        retry_backoff_initial=0.01, retry_backoff_max=0.1,
    )

    assert len(records) == 2
    for r in records:
        assert len(r.retrieved_memories) == 2
        first = r.retrieved_memories[0]
        # Compacted to the four allowed keys only.
        assert set(first.keys()) == {"id", "memory", "score", "metadata"}
        assert first["id"] == "m1"
        assert first["memory"] == "Alice likes tea"
        assert first["score"] == 0.9
        assert first["metadata"]["session_id"] == 1
        # Extra source fields ("hash") were stripped.
        assert "hash" not in first


def test_run_inference_parallel_matches_serial(monkeypatch):
    """task_concurrency>1 + qa_concurrency>1 must yield byte-identical records
    (modulo dataclass equality) to the serial path. Ordering is preserved by
    sorting on (ti, qi) inside _run_inference."""
    from uni_mem.eval import run_mem0_baseline as mod

    tasks = _build_tasks(n_tasks=3, n_qas=4)

    # Two independent fake-memory instances so the two runs don't share state.
    mem_serial = _RichSearchMemory()
    _install_fake_factory(monkeypatch, mem_serial)
    serial_records, serial_failures = mod._run_inference(
        tasks, search_limit=5, answerer=_EchoAnswerer(), max_pred_len=100,
        chunk_size=2, retry_max_retries=2,
        retry_backoff_initial=0.01, retry_backoff_max=0.1,
        task_concurrency=1, qa_concurrency=1,
    )

    mem_parallel = _RichSearchMemory()
    _install_fake_factory(monkeypatch, mem_parallel)
    parallel_records, parallel_failures = mod._run_inference(
        tasks, search_limit=5, answerer=_EchoAnswerer(), max_pred_len=100,
        chunk_size=2, retry_max_retries=2,
        retry_backoff_initial=0.01, retry_backoff_max=0.1,
        task_concurrency=3, qa_concurrency=4,
    )

    assert serial_failures == parallel_failures == 0
    assert len(serial_records) == len(parallel_records) == 12

    def _key(r):
        return (r.conversation_id, r.qa_index)

    # Order should already match without re-sorting — the function guarantees
    # (ti, qi) order — but compare via key for robustness.
    s_sorted = sorted(serial_records, key=_key)
    p_sorted = sorted(parallel_records, key=_key)
    for sr, pr in zip(s_sorted, p_sorted):
        assert sr.conversation_id == pr.conversation_id
        assert sr.qa_index == pr.qa_index
        assert sr.question == pr.question
        assert sr.pred_extracted == pr.pred_extracted
        assert sr.retrieved_memories == pr.retrieved_memories

    # The parallel run must produce records already in (ti, qi) order — that's
    # the contract callers rely on for stable diffs across runs.
    assert parallel_records == p_sorted
