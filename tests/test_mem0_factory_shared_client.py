"""Tests for Mem0Factory's process-shared QdrantClient pooling.

Regression guard for the [Errno 99] EADDRNOTAVAIL failure seen in RL training:
each per-run_id Memory used to build its own QdrantClient (own httpx pool), so
under concurrent rollout the churned short-lived connections to the single qdrant
server exhausted ephemeral source ports. The factory now injects ONE shared
QdrantClient per (host, port) into every run_id's mem0 config, reusing the
connection pool. These tests verify the sharing + teardown WITHOUT a real qdrant
server (QdrantClient is stubbed; PatchedMem0Memory.from_config is captured).
"""
from __future__ import annotations

import sys

import pytest

# qdrant-client has no local wheel (CLAUDE.md §4: native build path); this suite
# stubs QdrantClient but still imports the module, so skip cleanly off-A800.
pytest.importorskip(
    "qdrant_client",
    reason="qdrant-client not installable locally (CLAUDE.md §4); runs on A800",
)

from uni_mem.tools.mem0_factory import Mem0Factory


@pytest.fixture(autouse=True)
def _reset_factory():
    Mem0Factory.reset_all()
    yield
    Mem0Factory.reset_all()


@pytest.fixture
def stub_qdrant(monkeypatch):
    """Replace qdrant_client.QdrantClient with a lazy, connection-free stub.

    Records every construction so tests can assert how many clients were built.
    """
    import qdrant_client

    built: list = []

    class _StubClient:
        def __init__(self, host=None, port=None, **kw):
            self.host = host
            self.port = port
            self.closed = False
            built.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(qdrant_client, "QdrantClient", _StubClient)
    return built


@pytest.fixture
def capture_from_config(monkeypatch):
    """Capture the cfg dict handed to PatchedMem0Memory.from_config; skip real build."""
    from uni_mem.tools import patched_mem0_memory as pmm

    captured: list[dict] = []

    class _DummyMem:
        pass

    def _fake(cfg):
        captured.append(cfg)
        return _DummyMem()

    monkeypatch.setattr(pmm.PatchedMem0Memory, "from_config", staticmethod(_fake))
    return captured


def _remote_cfg(tmp_path):
    return {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "host": "192.0.2.1",  # TEST-NET-1: never actually connected
                "port": 6333,
                "collection_name": "c",
                "embedding_model_dims": 2560,
            },
        },
        "history_db_path": str(tmp_path / "hist"),
    }


def test_shared_client_reused_across_run_ids(tmp_path, stub_qdrant, capture_from_config):
    Mem0Factory.configure(_remote_cfg(tmp_path))

    Mem0Factory.get_or_create("run1")
    Mem0Factory.get_or_create("run2")
    Mem0Factory.get_or_create("run3")

    # Every run_id's mem0 config got a client, and it is the SAME object...
    clients = [c["vector_store"]["config"]["client"] for c in capture_from_config]
    assert len(clients) == 3
    assert clients[0] is clients[1] is clients[2]
    # ...built exactly ONCE despite three run_ids (the whole point: no per-run churn).
    assert len(stub_qdrant) == 1
    # host/port kept alongside client (QdrantConfig validator requires them).
    vcfg = capture_from_config[0]["vector_store"]["config"]
    assert vcfg["host"] == "192.0.2.1" and vcfg["port"] == 6333


def test_cleanup_all_closes_shared_client(tmp_path, stub_qdrant, capture_from_config):
    Mem0Factory.configure(_remote_cfg(tmp_path))
    Mem0Factory.get_or_create("run1")
    assert len(stub_qdrant) == 1

    Mem0Factory.cleanup_all()
    assert stub_qdrant[0].closed is True
    assert Mem0Factory._shared_qdrant == {}


def test_per_run_cleanup_does_not_close_shared_client(tmp_path, stub_qdrant, capture_from_config):
    """Per-episode cleanup must NOT tear down the shared client (it's reused)."""
    Mem0Factory.configure(_remote_cfg(tmp_path))
    Mem0Factory.get_or_create("run1")
    Mem0Factory.cleanup("run1")  # delete_all on a DummyMem is a no-op via getattr
    assert stub_qdrant[0].closed is False
    assert ("192.0.2.1", 6333) in Mem0Factory._shared_qdrant


def test_path_backed_qdrant_gets_no_shared_client(tmp_path, stub_qdrant, capture_from_config):
    """File-backed local qdrant (no host/port) must be left untouched."""
    Mem0Factory.configure({
        "vector_store": {
            "provider": "qdrant",
            "config": {"path": str(tmp_path / "q"), "collection_name": "c", "embedding_model_dims": 2560},
        },
    })
    Mem0Factory.get_or_create("run1")
    assert "client" not in capture_from_config[0]["vector_store"]["config"]
    assert len(stub_qdrant) == 0
