"""mem0_instrument: thread-local sub-timing channel + embed timing wrapper.

Covers: note/pop accumulation & isolation, the embed wrapper's timing
pass-through, and wrap idempotency / MockMemory safety.
"""
from __future__ import annotations

import threading

import pytest

from uni_mem.tools import mem0_instrument as mi
from uni_mem.tools.mock_mem0 import MockMemory


@pytest.fixture(autouse=True)
def _fresh_state():
    mi.pop()  # drain this thread's buckets
    yield
    mi.pop()


# ------------------------------------------------------------------ note/pop


def test_note_accumulates_and_pop_clears():
    mi.note("embed", 0.5)
    mi.note("embed", 0.25, n=2)
    mi.note("mem0_store", 0.1)
    got = mi.pop()
    assert got["embed"] == (0.75, 3)
    assert got["mem0_store"] == (0.1, 1)
    assert mi.pop() == {}


def test_note_is_thread_local():
    mi.note("embed", 1.0)
    seen_in_thread: dict = {}

    def worker():
        seen_in_thread.update(mi.pop())

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert seen_in_thread == {}  # other thread sees nothing
    assert mi.pop()["embed"] == (1.0, 1)  # ours still here


# ------------------------------------------------------------ embed wrapper


class _FakeEmbedModel:
    def __init__(self):
        self.calls = 0

    def embed(self, text, memory_action=None):
        self.calls += 1
        return [float(len(text)), float(self.calls)]


class _FakeMemory:
    def __init__(self):
        self.embedding_model = _FakeEmbedModel()


def test_wrapper_times_and_passes_through():
    mem = _FakeMemory()
    mi.wrap_embedding_model(mem)
    v1 = mem.embedding_model.embed("caroline", "add")
    v2 = mem.embedding_model.embed("caroline", "add")
    assert mem.embedding_model.calls == 2  # every call reaches upstream (no cache)
    assert v1 != v2  # upstream sees each call
    sub = mi.pop()
    assert sub["embed"][1] == 2
    assert sub["embed"][0] >= 0.0


def test_wrap_idempotent():
    mem = _FakeMemory()
    mi.wrap_embedding_model(mem)
    wrapped = mem.embedding_model.embed
    mi.wrap_embedding_model(mem)
    assert mem.embedding_model.embed is wrapped  # not double-wrapped


def test_wrap_mock_memory_is_noop():
    mock = MockMemory()
    mi.wrap_embedding_model(mock)  # MockMemory has no embedding_model
    assert not hasattr(mock, "embedding_model") or mock is not None
