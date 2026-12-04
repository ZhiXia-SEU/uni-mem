"""Unit guards for the shared-Ray-pool worker attachment path."""
from __future__ import annotations


def test_warmup_bootstraps_first_actor_before_parallel_batches(monkeypatch):
    import uni_mem.tools.mem0_ray_actor_proxy as proxy_module

    batches = []

    class FakeRay:
        @staticmethod
        def get(refs, timeout):
            batches.append((list(refs), timeout))
            return list(refs)

    class RemoteMethod:
        def __init__(self, value):
            self.value = value

        def remote(self):
            return self.value

    class Actor:
        def __init__(self, index):
            self.warmup = RemoteMethod(index)

    monkeypatch.setattr(proxy_module, "ray", FakeRay())
    actors = [Actor(index) for index in range(5)]

    results = proxy_module._warm_actor_pool(actors, parallelism=2, timeout=123)

    assert results == [0, 1, 2, 3, 4]
    assert batches == [([0], 123), ([1, 2], 123), ([3, 4], 123)]


def test_factory_attaches_service_descriptor(monkeypatch):
    from uni_mem.tools.mem0_factory import Mem0Factory
    import uni_mem.tools.mem0_ray_actor_proxy as proxy_module

    Mem0Factory.reset_all()
    class Marker:
        def cleanup_all(self):
            pass

        def shutdown(self):
            pass

    marker = Marker()
    descriptor = {
        "version": 1,
        "pool_name": "test-pool",
        "namespace": "test",
        "actor_names": ["test-pool-0"],
        "n_workers": 1,
    }
    monkeypatch.setattr(proxy_module, "attach_shared_mem0_pool", lambda value: marker)
    try:
        Mem0Factory.configure({"real": "config"})
        Mem0Factory.attach_ray_service(descriptor)
        assert Mem0Factory.get_or_create("episode-1") is marker
    finally:
        Mem0Factory.reset_all()


def test_factory_active_run_ids_includes_shared_proxy(monkeypatch):
    from uni_mem.tools.mem0_factory import Mem0Factory

    class Marker:
        def active_run_ids(self):
            return ["shared-episode"]

        def cleanup_all(self):
            pass

        def shutdown(self):
            pass

    Mem0Factory.reset_all()
    try:
        Mem0Factory._pool_proxy = Marker()
        assert "shared-episode" in Mem0Factory.active_run_ids()
    finally:
        Mem0Factory.reset_all()


def test_factory_rejects_unmanaged_ray_actor_creation(monkeypatch):
    import pytest

    from uni_mem.tools.mem0_factory import Mem0Factory

    Mem0Factory.reset_all()
    monkeypatch.setenv("RL4MEM_MEM0_RAY_ACTORS", "1")
    try:
        Mem0Factory.configure({"real": "config"})
        with pytest.raises(RuntimeError, match="driver-created shared Mem0 service"):
            Mem0Factory.get_or_create("episode-1")
    finally:
        Mem0Factory.reset_all()


def test_attached_proxy_shutdown_only_releases_local_handles():
    from uni_mem.tools.mem0_ray_actor_proxy import Mem0RayActorProxy

    proxy = Mem0RayActorProxy.__new__(Mem0RayActorProxy)
    proxy._actors = [object()]
    proxy.shutdown()
    assert proxy._actors == []


def _recording_proxy():
    import threading

    from uni_mem.tools.mem0_ray_actor_proxy import Mem0RayActorProxy

    proxy = Mem0RayActorProxy.__new__(Mem0RayActorProxy)
    proxy._n_workers = 1
    proxy._actors = ["actor-0"]
    proxy._seen_run_ids = set()
    proxy._memory_id_to_run_id = {}
    proxy._state_lock = threading.Lock()
    calls = []

    def call_actor(actor, method_name, *args):
        calls.append((actor, method_name, args))
        if method_name == "add_raw":
            return {"id": "memory-1", "memory": args[1], "event": "ADD"}
        if method_name == "search":
            return {"results": [{"id": "memory-1", "memory": "Alice likes tea"}]}
        if method_name == "get_all":
            return {"results": [{"id": "memory-1", "memory": "Alice likes tea"}]}
        return {"id": "memory-1", "event": method_name.upper()}

    proxy._call_actor = call_actor
    return proxy, calls


def test_proxy_accepts_create_memory_tool_keyword_contract(monkeypatch):
    from uni_mem.tools.mem0_factory import Mem0Factory
    from uni_mem.tools.memory_tools import CreateMemoryTool

    proxy, calls = _recording_proxy()
    monkeypatch.setattr(Mem0Factory, "get_or_create", lambda run_id: proxy)

    result = CreateMemoryTool().forward(
        content="Alice likes tea",
        _run_id="episode-1",
        _memory_metadata={"created_at": "2024-01-01"},
    )

    assert result.error is None
    assert result.output["id"] == "memory-1"
    assert calls == [
        (
            "actor-0",
            "add_raw",
            ("episode-1", "Alice likes tea", {"created_at": "2024-01-01"}),
        )
    ]


def test_proxy_routes_dict_search_results_and_forwards_update_metadata():
    proxy, calls = _recording_proxy()

    result = proxy.search(
        query="tea", filters={"run_id": "episode-1"}, top_k=5
    )
    proxy.update(
        memory_id="memory-1",
        data="Alice likes jasmine tea",
        metadata={"updated_at": "2024-01-02"},
    )

    assert result["results"][0]["id"] == "memory-1"
    assert calls[-1] == (
        "actor-0",
        "update",
        (
            "episode-1",
            "memory-1",
            "Alice likes jasmine tea",
            {"updated_at": "2024-01-02"},
        ),
    )


def test_proxy_accepts_get_all_filter_contract_and_top_k():
    proxy, calls = _recording_proxy()

    result = proxy.get_all(filters={"run_id": "episode-1"}, top_k=17)

    assert result["results"][0]["id"] == "memory-1"
    assert calls == [
        (
            "actor-0",
            "get_all",
            ("episode-1", {"run_id": "episode-1"}, 17),
        )
    ]
    assert proxy._memory_id_to_run_id == {"memory-1": "episode-1"}
