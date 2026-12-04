"""Pool recovery, cleanup, task filtering and the no-update skip boundary."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from uni_mem._shim import Store, TerminationReason
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.trainer import backend_ext, phased_backend_ext as pools
from uni_mem.trainer.pool_build_retry import (
    POOL_BUILD_TEMPERATURE_FIELD, STORE_POOL_RETRY_CONFIG_KEY,
    PoolBatchSkipped, make_pool_skip_trainer, pool_retry_config, execute_pool_attempt,
)


def task(cid):
    return {"conversation_id": cid, "conversation": [{"role": "user", "content": cid}]}


def episode(t, reason="env_done", **kw):
    return SimpleNamespace(id=t["conversation_id"] + ":0", task=t,
                           termination_reason=reason, info={}, metrics={}, trajectories=[], **kw)


@pytest.fixture
def state(monkeypatch):
    query = AsyncMock(return_value=["query"])

    class Base:
        generate_episodes = query
        on_batch_end = AsyncMock()

    monkeypatch.setattr(backend_ext, "_make_backend_class", lambda: Base)
    backend = pools._make_phased_backend_class()()
    cleanup, cleanup_all = Mock(), Mock()
    monkeypatch.setattr(Mem0Factory, "cleanup", cleanup)
    monkeypatch.setattr(Mem0Factory, "cleanup_all", cleanup_all)
    monkeypatch.setattr(Mem0Factory, "set_defer_cleanup", Mock())
    # ``_defer_cleanup`` is class-level state shared across the whole session;
    # ``set_defer_cleanup`` above is a Mock, so a leftover True from an earlier
    # test would change which cleanup calls reach the mock. Pin it.
    monkeypatch.setattr(Mem0Factory, "_defer_cleanup", False)
    monkeypatch.setattr(pools, "_pool_memory_count", lambda _: 1)
    store = Store()
    engine = SimpleNamespace(current_step=2, store=store, execute_tasks=AsyncMock())
    return SimpleNamespace(backend=backend, query=query, cleanup=cleanup,
                           cleanup_all=cleanup_all, store=store, engine=engine)


@pytest.mark.parametrize("failure", [
    "max_prompt_length_exceeded", "max_response_length_exceeded", "error", "timeout",
    "max_turns_exceeded",
])
def test_retry_starts_clean_and_keeps_successful_neighbor(state, failure):
    attempts = []

    async def execute(tasks, **kwargs):
        t = tasks[0]
        cid, temperature = t["conversation_id"], t[POOL_BUILD_TEMPERATURE_FIELD]
        attempts.append((cid, temperature))
        if temperature:
            state.cleanup.assert_called_once_with("pool_bad_2", force=True)
        return [episode(t, failure if cid == "bad" and temperature == 0 else "env_done")]

    state.engine.execute_tasks.side_effect = execute
    batch = [task("ok"), task("bad")]
    assert asyncio.run(state.backend.generate_episodes(batch, state.engine)) == ["query"]
    assert attempts == [("ok", 0.0), ("bad", 0.0), ("bad", 0.3)]
    assert not state.store.get(pools.STORE_POOL_FAILED_KEY)
    assert state.store.get(pools.STORE_POOL_EPOCH_KEY) == 2
    assert state.query.call_args.args[0] == batch


def test_exhaustion_blacklists_across_steps_and_filters_all_duplicate_rows(state):
    async def execute(tasks, **kwargs):
        t = tasks[0]
        return [episode(t, "max_prompt_length_exceeded" if t["conversation_id"] == "bad" else "env_done")]

    state.engine.execute_tasks.side_effect = execute
    batch = [task("ok"), task("bad"), task("bad")]
    asyncio.run(state.backend.generate_episodes(batch, state.engine))
    assert state.query.call_args.args[0] == [task("ok")]
    record = state.store.get(pools.STORE_POOL_FAILED_KEY)["bad"]
    assert record["attempts"] == 3
    assert [h["temperature"] for h in record["history"]] == [0, 0.3, 0.5]
    assert state.cleanup.call_count == 3
    assert state.store.get(pools.STORE_POOL_EPOCH_KEY) == 2
    state.engine.current_step = 4
    state.engine.execute_tasks.reset_mock()
    asyncio.run(state.backend.generate_episodes(batch, state.engine))
    state.engine.execute_tasks.assert_awaited_once()
    assert state.engine.execute_tasks.call_args.args[0][0]["conversation_id"] == "ok"
    assert state.query.call_args.args[0] == [task("ok")]
    assert state.store.get(pools.STORE_POOL_EPOCH_KEY) == 4


def test_all_failed_skips_before_query_and_clears_stale_epoch(state):
    state.backend.checkpoint_manager = SimpleNamespace(sleep_replicas=AsyncMock())
    state.store.set(pools.STORE_POOL_EPOCH_KEY, 1)
    state.engine.execute_tasks.side_effect = lambda tasks, **kw: [episode(tasks[0], "error")]
    with pytest.raises(PoolBatchSkipped, match="all 1 pools failed"):
        asyncio.run(state.backend.generate_episodes([task("bad")], state.engine))
    assert state.store.get(pools.STORE_POOL_EPOCH_KEY) is None
    state.query.assert_not_awaited()
    state.backend.checkpoint_manager.sleep_replicas.assert_awaited_once()
    state.engine.current_step = 4
    state.engine.execute_tasks.reset_mock()
    with pytest.raises(PoolBatchSkipped, match="blacklisted"):
        asyncio.run(state.backend.generate_episodes([task("bad")], state.engine))
    state.engine.execute_tasks.assert_not_awaited()
    # A later eligible conversation can still make progress.
    state.engine.current_step = 6
    state.engine.execute_tasks.side_effect = lambda tasks, **kw: [episode(tasks[0])]
    assert asyncio.run(state.backend.generate_episodes([task("good")], state.engine)) == ["query"]
    assert state.store.get(pools.STORE_POOL_EPOCH_KEY) == 6


@pytest.mark.parametrize("validation,step", [(True, 2), (False, 3)])
def test_blacklist_is_scoped_to_pool_query_training(state, validation, step):
    state.store.set(pools.STORE_POOL_FAILED_KEY, {"bad": {}})
    state.engine.current_step = step
    batch = [task("bad")]
    asyncio.run(state.backend.generate_episodes(batch, state.engine, is_validation=validation))
    assert state.query.call_args.args[0] == batch
    state.engine.execute_tasks.assert_not_awaited()


@pytest.mark.parametrize("broken", ["empty", "reward", "id", "exception", "missing", "too_many"])
def test_retry_validates_more_than_termination(state, monkeypatch, broken):
    attempts = 0

    async def execute(tasks, **kwargs):
        nonlocal attempts
        attempts += 1
        t = tasks[0]
        if attempts == 1:
            return [episode(t, "max_prompt_length_exceeded")]
        if attempts == 2:
            if broken == "exception":
                raise RuntimeError("temporary transport failure")
            if broken == "missing":
                return None
            if broken == "too_many":
                return [episode(t), episode(t)]
            ep = episode(t)
            if broken == "reward":
                ep.metrics = {"reward_error_flag": 1}
            if broken == "id":
                ep.task = task("wrong")
            return [ep]
        return [episode(t, TerminationReason.ENV_DONE)]

    if broken == "empty":
        monkeypatch.setattr(pools, "_pool_memory_count", lambda _: 0 if attempts == 2 else 1)
    state.engine.execute_tasks.side_effect = execute
    asyncio.run(state.backend.generate_episodes([task("c")], state.engine))
    assert attempts == 3
    assert state.cleanup.call_count == 2
    assert state.store.get(pools.STORE_POOL_EPOCH_KEY) == 2
    assert not state.store.get(pools.STORE_POOL_FAILED_KEY)


def test_strict_mode_raises_after_retries_and_cleans(state):
    state.store.set(STORE_POOL_RETRY_CONFIG_KEY, {"pool_build_failure_mode": "raise"})
    state.engine.execute_tasks.side_effect = lambda tasks, **kw: [episode(tasks[0], "error")]
    with pytest.raises(RuntimeError, match="failed after retries"):
        asyncio.run(state.backend.generate_episodes([task("c")], state.engine))
    assert state.cleanup.call_count == 3
    state.query.assert_not_awaited()
    assert not state.store.get(pools.STORE_POOL_FAILED_KEY)


def test_skip_guard_does_not_update_and_next_batch_runs():
    update = Mock()

    class Trainer:
        async def _train_batch_async(self, batch, trainer_state):
            trainer_state.global_step += 1
            if batch == "failed":
                raise PoolBatchSkipped("no eligible conversations")
            if batch == "bug":
                raise ValueError("unrelated bug")
            update()

    trainer = make_pool_skip_trainer(Trainer)()
    trainer_state = SimpleNamespace(global_step=0, episodes=["old"], trajectory_groups=["old"])
    asyncio.run(trainer._train_batch_async("failed", trainer_state))
    update.assert_not_called()
    assert trainer_state.episodes == trainer_state.trajectory_groups == []
    asyncio.run(trainer._train_batch_async("good", trainer_state))
    update.assert_called_once()
    assert trainer_state.global_step == 2
    with pytest.raises(ValueError, match="unrelated"):
        asyncio.run(trainer._train_batch_async("bug", trainer_state))


@pytest.mark.parametrize("block", [
    {"pool_build_max_retries": -1}, {"pool_build_max_retries": True},
    {"pool_build_max_retries": 1}, {"pool_build_retry_temperatures": [0, 0.5]},
    {"pool_build_retry_temperatures": [float("nan"), 0.5]},
    {"pool_build_failure_mode": "unknown"},
])
def test_invalid_retry_configuration(block):
    with pytest.raises(ValueError):
        pool_retry_config(block)


def test_zero_retries_supported(state):
    state.store.set(STORE_POOL_RETRY_CONFIG_KEY, {
        "pool_build_max_retries": 0, "pool_build_retry_temperatures": [],
    })
    state.engine.execute_tasks.side_effect = lambda tasks, **kw: [episode(tasks[0], "error")]
    with pytest.raises(PoolBatchSkipped):
        asyncio.run(state.backend.generate_episodes([task("c")], state.engine))
    state.engine.execute_tasks.assert_awaited_once()


def test_batch_filter_preserves_types_and_original():
    import json

    kept = SimpleNamespace(metadata=task("ok"))
    rows = (json.dumps(task("bad")), kept, task("bad"))
    batch = SimpleNamespace(data=rows, metadata={"source": "test"})
    filtered = pools.filter_pool_batch(batch, {"bad"})
    assert filtered.data == (kept,)
    assert filtered.metadata == batch.metadata
    assert batch.data is rows


def test_dataproto_filter_selects_matching_tensor_rows():
    batch = SimpleNamespace(non_tensor_batch={"conversation_id": ["bad", "ok", "bad"]},
                            select_idxs=Mock(return_value="selected"))
    assert pools.filter_pool_batch(batch, {"bad"}) == "selected"
    batch.select_idxs.assert_called_once_with([1])


@pytest.mark.parametrize("raises", [False, True])
def test_no_nested_engine_retry_and_flags_restored(raises):
    engine = SimpleNamespace(retry_limit=3, rollout_engine=SimpleNamespace(is_validation=False))

    async def execute(*args, **kwargs):
        assert engine.retry_limit == 1
        engine.rollout_engine.is_validation = True
        if raises:
            raise RuntimeError("failed")
        return ["success"]

    engine.execute_tasks = execute
    if raises:
        with pytest.raises(RuntimeError):
            asyncio.run(execute_pool_attempt(engine, task("c")))
    else:
        assert asyncio.run(execute_pool_attempt(engine, task("c"))) == ["success"]
    assert engine.retry_limit == 3
    assert engine.rollout_engine.is_validation is False


def test_skip_metrics_logged_at_batch_end(state):
    state.engine.execute_tasks.side_effect = lambda tasks, **kw: [episode(tasks[0], "error")]
    with pytest.raises(PoolBatchSkipped):
        asyncio.run(state.backend.generate_episodes([task("bad")], state.engine))
    trainer_state = SimpleNamespace(metrics={})
    asyncio.run(state.backend.on_batch_end(trainer_state))
    assert trainer_state.metrics == {
        "phased/pool_build_retries": 2, "phased/pool_build_failed": 1,
        "phased/pool_build_succeeded": 0, "phased/pool_build_skipped_tasks": 1,
        "phased/pool_build_skipped_batch": 1, "phased/pool_blacklist_size": 1,
    }
