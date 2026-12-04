"""Exercise pool-build control flow with a mock engine and memory factory."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from uni_mem._shim import Store, TerminationReason
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.trainer import backend_ext, phased_backend_ext
from uni_mem.trainer.phased_backend_ext import STORE_POOL_EPOCH_KEY


@pytest.fixture
def lifecycle(monkeypatch):
    # Keep the real phased backend control flow, replacing only the heavy base.
    query_rollout = AsyncMock(return_value=["query result"])

    class BaseBackend:
        generate_episodes = query_rollout

    monkeypatch.setattr(backend_ext, "_make_backend_class", lambda: BaseBackend)
    backend = phased_backend_ext._make_phased_backend_class()()
    cleanup = Mock()
    defer = Mock()
    monkeypatch.setattr(Mem0Factory, "cleanup_all", cleanup)
    monkeypatch.setattr(Mem0Factory, "set_defer_cleanup", defer)
    cleanup_one = Mock()
    monkeypatch.setattr(Mem0Factory, "cleanup", cleanup_one)
    store = Store()
    store.set(STORE_POOL_EPOCH_KEY, 2)
    engine = SimpleNamespace(current_step=4, store=store, execute_tasks=AsyncMock())
    return SimpleNamespace(
        backend=backend, engine=engine, store=store,
        cleanup=cleanup, cleanup_one=cleanup_one, defer=defer, query_rollout=query_rollout,
    )


@pytest.mark.parametrize("batch", [
    [],
    None,
    ["invalid json"],
    [{"conversation_id": "c1"}],
    [{"conversation": [{"role": "user", "content": "hello"}]}],
    [{"conversation_id": "c1", "conversation": None}],
])
def test_empty_conversation_index_aborts_before_pool_mutation(lifecycle, batch):
    state = lifecycle
    with pytest.raises(RuntimeError, match="no valid conversations"):
        asyncio.run(state.backend.generate_episodes(batch, state.engine))

    state.cleanup.assert_not_called()
    state.defer.assert_not_called()
    state.engine.execute_tasks.assert_not_awaited()
    state.query_rollout.assert_not_awaited()
    assert state.store.get(STORE_POOL_EPOCH_KEY) == 2


def test_direct_empty_pool_build_is_an_error(lifecycle):
    state = lifecycle
    with pytest.raises(RuntimeError, match="no pool build tasks"):
        asyncio.run(state.backend._build_pools_greedy(state.engine, {}, 4, "pool"))
    state.engine.execute_tasks.assert_not_awaited()
    assert state.store.get(STORE_POOL_EPOCH_KEY) == 2


def test_empty_generated_tasks_cannot_record_success(lifecycle, monkeypatch):
    state = lifecycle
    monkeypatch.setattr(phased_backend_ext, "pool_build_tasks", lambda *args: [])
    batch = [{"conversation_id": "c1", "conversation": [{"role": "user", "content": "hello"}]}]
    with pytest.raises(RuntimeError, match="no pool build tasks"):
        asyncio.run(state.backend.generate_episodes(batch, state.engine))
    state.engine.execute_tasks.assert_not_awaited()
    state.query_rollout.assert_not_awaited()
    assert state.store.get(STORE_POOL_EPOCH_KEY) == 2


def test_successful_nonempty_build_records_epoch_before_query(lifecycle, monkeypatch):
    state = lifecycle
    batch = [{"conversation_id": "c1", "conversation": [{"role": "user", "content": "hello"}]}]

    async def execute(tasks, *, task_ids, is_validation):
        assert state.store.get(STORE_POOL_EPOCH_KEY) == 2
        assert task_ids == ["c1"]
        assert is_validation is True
        return [SimpleNamespace(
            id="c1:0", task=tasks[0], termination_reason=TerminationReason.ENV_DONE,
            info={}, metrics={"reward_error_flag": 0}, trajectories=[],
        )]

    async def query(*args, **kwargs):
        assert state.store.get(STORE_POOL_EPOCH_KEY) == 4
        return ["query result"]

    def count(run_id):
        assert run_id == "pool_c1_4"
        assert state.store.get(STORE_POOL_EPOCH_KEY) == 2
        return 1

    state.engine.execute_tasks.side_effect = execute
    state.query_rollout.side_effect = query
    monkeypatch.setattr(phased_backend_ext, "_pool_memory_count", count)
    assert asyncio.run(state.backend.generate_episodes(batch, state.engine)) == ["query result"]
    state.cleanup.assert_called_once_with()
    state.defer.assert_called_once_with(True)
    state.engine.execute_tasks.assert_awaited_once()
    state.query_rollout.assert_awaited_once()
    assert state.store.get(STORE_POOL_EPOCH_KEY) == 4
