"""Tests for rl4memory/tools/patched_mem0_memory.py.

These tests require mem0ai to be importable (the subclasses inherit from
mem0.Memory / mem0.AsyncMemory). Locally on macOS mem0ai is not installed,
so the whole file skips via importorskip. On A800 (where mem0ai 2.0.2 is
installed) all tests run.

Async tests use `asyncio.run` rather than pytest-asyncio to avoid an extra
dependency that may not be present on every machine.
"""
from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("mem0")

import mem0.memory.main as _mem0_main  # noqa: E402

from uni_mem.tools.patched_mem0_memory import (  # noqa: E402
    PatchedAsyncMem0Memory,
    PatchedMem0Memory,
    _OBS_DATE_CTX,
    _UPDATED_AT_CTX,
    _extract_date_prefix,
    _install_wrapper_once,
    _make_wrapper,
)


# ---------------------------------------------------------- wrapper / install


def test_wrapper_install_is_idempotent():
    # Module import already installed the wrapper. A second call must not
    # replace the wrapper object.
    before = _mem0_main.generate_additive_extraction_prompt
    _install_wrapper_once()
    after = _mem0_main.generate_additive_extraction_prompt
    assert before is after


def test_wrapper_fills_timestamp_from_contextvar():
    recorded: dict = {}

    def fake_original(**kw):
        recorded.update(kw)
        return "PROMPT"

    wrapper = _make_wrapper(fake_original)

    # context not set -> timestamp not filled
    recorded.clear()
    out = wrapper(existing_memories=[], new_messages=[])
    assert out == "PROMPT"
    assert recorded.get("timestamp") is None

    # context set -> wrapper injects it
    recorded.clear()
    token = _OBS_DATE_CTX.set("2023-05-01")
    try:
        wrapper(existing_memories=[], new_messages=[])
    finally:
        _OBS_DATE_CTX.reset(token)
    assert recorded["timestamp"] == "2023-05-01"


def test_wrapper_respects_explicit_timestamp():
    recorded: dict = {}

    def fake_original(**kw):
        recorded.update(kw)

    wrapper = _make_wrapper(fake_original)

    token = _OBS_DATE_CTX.set("2023-05-01")
    try:
        wrapper(existing_memories=[], new_messages=[], timestamp="2024-01-01")
    finally:
        _OBS_DATE_CTX.reset(token)
    # caller's explicit value wins over the context default
    assert recorded["timestamp"] == "2024-01-01"


# ---------------------------------------------------------- _extract_date_prefix


def test_extract_date_prefix_iso_string():
    assert _extract_date_prefix({"created_at": "2023-05-01T13:00:00+00:00"}) == "2023-05-01"


def test_extract_date_prefix_missing_or_invalid():
    assert _extract_date_prefix(None) == ""
    assert _extract_date_prefix({}) == ""
    assert _extract_date_prefix({"created_at": ""}) == ""
    assert _extract_date_prefix({"created_at": "short"}) == ""  # <10 chars
    assert _extract_date_prefix({"created_at": 12345}) == ""  # not a str


# ---------------------------------------------------------- sync subclass


def _stub_sync_memory_super(monkeypatch, recorder):
    """Replace Memory._add_to_vector_store with a fn that records the
    contextvar value visible at the time super() is invoked.
    """
    from mem0 import Memory

    def _fake(self, messages, metadata, filters, infer, prompt=None):
        recorder.append(_OBS_DATE_CTX.get())
        return "SUPER_OK"

    monkeypatch.setattr(Memory, "_add_to_vector_store", _fake)


def test_sync_subclass_sets_contextvar_around_super(monkeypatch):
    seen: list = []
    _stub_sync_memory_super(monkeypatch, seen)
    inst = PatchedMem0Memory.__new__(PatchedMem0Memory)

    # infer=True with proper created_at -> context filled
    seen.clear()
    out = inst._add_to_vector_store(
        messages=[], metadata={"created_at": "2023-05-01T13:00:00+00:00"},
        filters={}, infer=True,
    )
    assert out == "SUPER_OK"
    assert seen == ["2023-05-01"]
    # context restored after call returns
    assert _OBS_DATE_CTX.get() is None

    # infer=False -> passthrough, context untouched
    seen.clear()
    inst._add_to_vector_store(
        messages=[], metadata={"created_at": "2023-05-01T13:00:00+00:00"},
        filters={}, infer=False,
    )
    assert seen == [None]

    # missing created_at -> passthrough, context untouched
    seen.clear()
    inst._add_to_vector_store(messages=[], metadata={}, filters={}, infer=True)
    assert seen == [None]


def test_sync_subclass_resets_contextvar_on_exception(monkeypatch):
    from mem0 import Memory

    def _raising(self, *a, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(Memory, "_add_to_vector_store", _raising)
    inst = PatchedMem0Memory.__new__(PatchedMem0Memory)

    with pytest.raises(RuntimeError):
        inst._add_to_vector_store(
            messages=[], metadata={"created_at": "2023-05-01T..."},
            filters={}, infer=True,
        )
    assert _OBS_DATE_CTX.get() is None


# ---------------------------------------------------------- async subclass


def _stub_async_memory_super(monkeypatch, recorder):
    from mem0 import AsyncMemory

    async def _fake(self, messages, metadata, filters, infer, prompt=None):
        recorder.append(_OBS_DATE_CTX.get())
        return "ASYNC_SUPER_OK"

    monkeypatch.setattr(AsyncMemory, "_add_to_vector_store", _fake)


def test_async_subclass_sets_contextvar_around_super(monkeypatch):
    seen: list = []
    _stub_async_memory_super(monkeypatch, seen)
    inst = PatchedAsyncMem0Memory.__new__(PatchedAsyncMem0Memory)

    async def runner():
        seen.clear()
        out = await inst._add_to_vector_store(
            messages=[], metadata={"created_at": "2023-05-01T13:00:00+00:00"},
            filters={}, infer=True,
        )
        assert out == "ASYNC_SUPER_OK"
        assert seen == ["2023-05-01"]
        assert _OBS_DATE_CTX.get() is None

        seen.clear()
        await inst._add_to_vector_store(
            messages=[], metadata={}, filters={}, infer=True,
        )
        assert seen == [None]

    asyncio.run(runner())


# ---------------------------------------------------------- parallel safety


def test_contextvar_isolated_across_asyncio_tasks(monkeypatch):
    """Core parallel-safety check: two asyncio tasks set different dates,
    yield in the middle so they interleave, and each must see only its own
    contextvar value at super() time.
    """
    barrier = asyncio.Event()
    arrived = 0
    arrivals_lock = asyncio.Lock()
    seen_by_task: dict[str, str | None] = {}

    from mem0 import AsyncMemory

    async def _fake(self, messages, metadata, filters, infer, prompt=None):
        nonlocal arrived
        # Force interleave: every task arrives here, waits for the second one
        # to arrive, then they all proceed. If the contextvar were shared
        # across tasks, the slow task would see the fast task's value.
        async with arrivals_lock:
            arrived += 1
            if arrived == 2:
                barrier.set()
        await barrier.wait()
        seen_by_task[metadata["created_at"]] = _OBS_DATE_CTX.get()
        return "OK"

    monkeypatch.setattr(AsyncMemory, "_add_to_vector_store", _fake)
    inst = PatchedAsyncMem0Memory.__new__(PatchedAsyncMem0Memory)

    async def runner():
        await asyncio.gather(
            inst._add_to_vector_store(
                messages=[], metadata={"created_at": "2023-05-01T..."},
                filters={}, infer=True,
            ),
            inst._add_to_vector_store(
                messages=[], metadata={"created_at": "2024-06-15T..."},
                filters={}, infer=True,
            ),
        )

    asyncio.run(runner())

    # Each task saw its own date despite running concurrently and yielding.
    assert seen_by_task["2023-05-01T..."] == "2023-05-01"
    assert seen_by_task["2024-06-15T..."] == "2024-06-15"


# ---------------------------------------------------------- event-time updates


class _FakeVectorRow:
    def __init__(self, payload):
        self.payload = payload


class _FakeVectorStore:
    def __init__(self):
        self.row = _FakeVectorRow({
            "data": "old",
            "created_at": "2024-01-01T00:00:00+00:00",
            "run_id": "rid",
        })
        self.updated_payload = None
        self.deleted = False

    def get(self, vector_id):
        return self.row

    def update(self, vector_id, vector, payload):
        self.updated_payload = payload
        self.row.payload = payload

    def delete(self, vector_id):
        self.deleted = True


class _FakeDb:
    def __init__(self):
        self.history = []

    def add_history(self, *args, **kwargs):
        self.history.append((args, kwargs))


class _FakeEmbedding:
    def embed(self, data, action):
        return [0.0]


def test_sync_update_uses_metadata_updated_at(monkeypatch):
    inst = PatchedMem0Memory.__new__(PatchedMem0Memory)
    inst.vector_store = _FakeVectorStore()
    inst.db = _FakeDb()
    inst.embedding_model = _FakeEmbedding()
    monkeypatch.setattr(inst, "_remove_memory_from_entity_store", lambda *a, **kw: None)
    monkeypatch.setattr(inst, "_link_entities_for_memory", lambda *a, **kw: None)

    out = inst._update_memory(
        "mid",
        "new",
        {"new": [0.0]},
        metadata={"updated_at": "2024-02-02T00:00:00+00:00"},
    )

    assert out == "mid"
    payload = inst.vector_store.updated_payload
    assert payload["created_at"] == "2024-01-01T00:00:00+00:00"
    assert payload["updated_at"] == "2024-02-02T00:00:00+00:00"
    assert inst.db.history[-1][1]["updated_at"] == "2024-02-02T00:00:00+00:00"


def test_sync_delete_uses_metadata_updated_at(monkeypatch):
    inst = PatchedMem0Memory.__new__(PatchedMem0Memory)
    inst.vector_store = _FakeVectorStore()
    inst.db = _FakeDb()
    monkeypatch.setattr(inst, "_remove_memory_from_entity_store", lambda *a, **kw: None)

    token = _UPDATED_AT_CTX.set("2024-03-03T00:00:00+00:00")
    try:
        out = inst._delete_memory("mid")
    finally:
        _UPDATED_AT_CTX.reset(token)

    assert out == "mid"
    assert inst.vector_store.deleted is True
    assert inst.db.history[-1][1]["updated_at"] == "2024-03-03T00:00:00+00:00"
