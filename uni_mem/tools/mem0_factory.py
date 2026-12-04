"""Per-run_id Mem0 factory.

Why a factory: rllm rollouts reconstruct envs per task via from_dict, but real
Memory() instances are NOT serializable and NOT thread-safe to share. We pass
a serializable mem0_config dict everywhere, then look up / lazy-create a
Memory bound to the current episode's run_id at tool-call time. Cleanup happens
in MemoryEnv._on_episode_end so Qdrant collections / SQLite history rows don't
accumulate across hundreds of episodes per batch.

The use_mock switch lets local Mac tests run without installing mem0ai.
"""
from __future__ import annotations

import copy
import logging
import os
import threading
from pathlib import Path
from typing import Any

from .mem0_instrument import wrap_embedding_model
from .mock_mem0 import MockMemory

logger = logging.getLogger(__name__)

_lock = threading.Lock()

class Mem0Factory:
    _config: dict[str, Any] | None = None
    _instances: dict[str, Any] = {}#run_id->Memory instance
    _history_db_paths: dict[str, Path] = {}
    # ONE shared QdrantClient per (host, port), reused across all run_ids in this
    # process. Without it, each per-run_id Memory builds a fresh QdrantClient (own
    # httpx pool); under concurrent rollout the churned short-lived connections to
    # the single qdrant server pile into TIME_WAIT and exhaust ephemeral source
    # ports -> connect() returns EADDRNOTAVAIL ([Errno 99]). Sharing the client
    # keeps keepalive connections alive and collapses churn to O(1) per process.
    _shared_qdrant: dict[tuple[str, int], Any] = {}
    #mock仿真，简单测试功能，里面的add，update等很有意思，可以清楚看到return值
    _use_mock: bool = False
    # When True, per-episode cleanup() is a no-op so agent-built stores survive
    # a second retrieval pass (run_eval --mem0-aligned-pass). cleanup_all() does
    # the real teardown at the end of the run.
    _defer_cleanup: bool = False
    # Process-local handle attached to the driver-owned shared Ray service.
    _pool_proxy: Any = None

    # A plain serializable descriptor for the driver-owned named Ray pool.
    # Each rollout process resolves the actors locally from this descriptor.
    _ray_service_descriptor: dict[str, Any] | None = None

    @classmethod
    def configure(cls, cfg: dict[str, Any]) -> None:
        """Set the Mem0 config used by all subsequent get_or_create calls."""
        with _lock:
            cls._config = copy.deepcopy(cfg) if cfg is not None else {}

    @classmethod
    def attach_ray_service(cls, descriptor: dict[str, Any] | None) -> None:
        """Make this process use the training driver's shared Mem0 Ray pool."""
        with _lock:
            normalized = copy.deepcopy(descriptor) if descriptor else None
            if cls._ray_service_descriptor != normalized:
                cls._pool_proxy = None
            cls._ray_service_descriptor = normalized

    @classmethod
    def use_mock(cls, flag: bool = True) -> None:
        """Switch real ↔ mock mode. Resets any cached instances."""
        with _lock:
            cls._use_mock = bool(flag)
            cls._instances.clear()
            cls._history_db_paths.clear()
            cls._ray_service_descriptor = None
            clients = list(cls._shared_qdrant.values())
            cls._shared_qdrant.clear()
        # Close outside the lock: socket teardown must not hold _lock (and
        # _close_clients would re-acquire it → deadlock, Lock is non-reentrant).
        cls._close_clients(clients)

    @classmethod
    def set_defer_cleanup(cls, flag: bool = True) -> None:
        """Enable/disable deferred cleanup.

        When enabled, ``cleanup(run_id)`` becomes a no-op so per-episode stores
        stay alive (and ``active_run_ids()`` keeps listing them) until an explicit
        ``cleanup_all()`` at the end of the run. Used by the mem0-aligned eval pass
        which must re-search each episode's store AFTER the rollout finishes.
        """
        with _lock:
            cls._defer_cleanup = bool(flag)

    @classmethod
    def is_configured(cls) -> bool:#看是否就绪
        return cls._config is not None or cls._use_mock

    @classmethod
    def current_config(cls) -> dict[str, Any] | None:
        """Deep copy of the real-backend config in effect, or None.

        None means "no real mem0 backend": either never configured, or mock
        mode is on (mock does not reset ``_config``, so this must check the
        flag — callers like the connectivity preflight use None to skip
        embedder/qdrant probes).
        """
        with _lock:
            if cls._use_mock or cls._config is None:
                return None
            return copy.deepcopy(cls._config)

    @classmethod
    def get_or_create(cls, run_id: str):
        """Return the Memory-like instance for this run_id, lazily building it.

        With a service descriptor, returns a handle to the training driver's
        shared Mem0RayActorProxy.
        Otherwise returns a per-run_id PatchedMem0Memory (or MockMemory if use_mock is True).
        """
        # Driver-created named actors are safe to use from a Ray rollout actor:
        # workers only resolve handles, they never create nested actors/processes.
        with _lock:
            service_descriptor = copy.deepcopy(cls._ray_service_descriptor)
        if service_descriptor is not None:
            with _lock:
                if cls._pool_proxy is None:
                    if cls._use_mock:
                        raise RuntimeError("Mem0Factory: shared Ray service is incompatible with mock mode")
                    from .mem0_ray_actor_proxy import attach_shared_mem0_pool
                    cls._pool_proxy = attach_shared_mem0_pool(service_descriptor)
                return cls._pool_proxy

        # Actor creation is deliberately driver-only. A rollout that sees this
        # flag without a descriptor was launched incorrectly; creating actors
        # here would reintroduce the nested-Ray path this service removes.
        n_ray_actors = int(os.environ.get("RL4MEM_MEM0_RAY_ACTORS", "0"))
        if n_ray_actors >= 1:
            raise RuntimeError(
                "RL4MEM_MEM0_RAY_ACTORS requires a driver-created shared Mem0 "
                "service descriptor. Start training through the RL4Memory "
                "launcher, or explicitly call create_shared_mem0_pool() and "
                "Mem0Factory.attach_ray_service() in a standalone Ray program."
            )

        # Single-process path: per-run_id instances
        with _lock:
            inst = cls._instances.get(run_id)
            if inst is not None:
                return inst
            inst = cls._build(run_id)
            cls._instances[run_id] = inst
            return inst

    @classmethod
    def cleanup(cls, run_id: str, force: bool = False) -> None:
        """Drop a run namespace, optionally bypassing the deferred-cleanup latch.

        Phased query pools are deferred, but fresh ingest-episode stores are not
        pools and must be reclaimed at episode end via ``force=True``.
        """
        if cls._defer_cleanup and not force:
            # Keep the store alive for a later mem0-aligned retrieval pass.
            # Real teardown happens in cleanup_all().
            return

        # If using pool proxy, delegate to it (no shutdown — proxy stays alive).
        with _lock:
            proxy = cls._pool_proxy
        if proxy is not None:
            try:
                proxy.cleanup(run_id)
            except Exception as e:
                logger.warning(f"Mem0Factory.cleanup({run_id}): proxy cleanup failed: {e}")
            return

        # Single-process path: per-run_id instances
        with _lock:
            inst = cls._instances.pop(run_id, None)
            history_path = cls._history_db_paths.pop(run_id, None)
        if inst is None:
            cls._delete_history_db_files(history_path)
            return
        try:
            inst.delete_all(run_id=run_id)
        except Exception:
            pass
        cls._delete_history_db_files(history_path)

    @classmethod
    def cleanup_all(cls) -> None:
        """Force teardown of ALL cached run_ids, ignoring the defer flag.

        Used at the end of an eval run that deferred per-episode cleanup so the
        agent-built stores survived for the mem0-aligned retrieval pass. Drops
        every run_id's vectors and unlinks its history.db files.

        A shared Ray service only releases this process's handles here; its
        driver owns actor termination.
        """
        with _lock:
            # If attached to a shared pool, clear this process's local handle.
            proxy = cls._pool_proxy
            if proxy is not None:
                cls._pool_proxy = None
        if proxy is not None:
            try:
                proxy.cleanup_all()
                proxy.shutdown()
            except Exception as e:
                logger.warning(f"Mem0Factory.cleanup_all: proxy cleanup/shutdown failed: {e}")
            return

        # Single-process path: per-run_id instances
        with _lock:
            instances = dict(cls._instances)
            paths = dict(cls._history_db_paths)
            cls._instances.clear()
            cls._history_db_paths.clear()
            clients = list(cls._shared_qdrant.values())
            cls._shared_qdrant.clear()
        for run_id, inst in instances.items():
            try:
                inst.delete_all(run_id=run_id)
            except Exception:
                pass
        for history_path in paths.values():
            cls._delete_history_db_files(history_path)
        # Shared clients closed AFTER delete_all above (those deletes ran through
        # them). Once at end-of-run, so per-run churn stays O(1) during the run.
        cls._close_clients(clients)

    @classmethod
    def reset_all(cls) -> None:
        """Test helper: drop every cached instance and clear config."""
        with _lock:
            # If using a proxy, release it before clearing local state.
            proxy = cls._pool_proxy
            cls._pool_proxy = None

        if proxy is not None:
            try:
                proxy.cleanup_all()
                proxy.shutdown()
            except Exception as e:
                logger.warning(f"Mem0Factory.reset_all: proxy cleanup/shutdown failed: {e}")

        # Single-process path cleanup
        with _lock:
            for inst in cls._instances.values():
                try:
                    if hasattr(inst, "reset"):
                        inst.reset()
                except Exception:
                    pass
            history_paths = list(cls._history_db_paths.values())
            cls._instances.clear()
            cls._history_db_paths.clear()
            clients = list(cls._shared_qdrant.values())
            cls._shared_qdrant.clear()
            cls._use_mock = False
            cls._defer_cleanup = False
            cls._config = None
            cls._ray_service_descriptor = None
        for history_path in history_paths:
            cls._delete_history_db_files(history_path)
        cls._close_clients(clients)

    @classmethod
    def active_run_ids(cls) -> list[str]:
        with _lock:
            local_run_ids = list(cls._instances.keys())
            proxy = cls._pool_proxy
        if proxy is None:
            return local_run_ids
        try:
            return list(dict.fromkeys([*local_run_ids, *proxy.active_run_ids()]))
        except Exception as e:
            logger.warning("Mem0Factory.active_run_ids: proxy lookup failed: %s", e)
            return local_run_ids

    # ---- internals ----

    @classmethod
    def _build(cls, run_id: str):
        if cls._use_mock:
            return MockMemory()
        if cls._config is None:
            raise RuntimeError(
                "Mem0Factory: not configured. Call Mem0Factory.configure(cfg) "
                "or Mem0Factory.use_mock(True) before use."
            )
        # Lazy import — only on real path. This keeps mem0ai out of the local import graph.
        # PatchedMem0Memory is a thin subclass of mem0.Memory that fixes the
        # fact-extractor observation_date bug (see patched_mem0_memory.py).
        from .patched_mem0_memory import PatchedMem0Memory

        cfg = copy.deepcopy(cls._config)
        # Per-run_id history.db split to avoid SQLite single-writer lock under parallel rollouts.
        base_history = cfg.get("history_db_path")
        if base_history:
            base = Path(base_history)
            base.mkdir(parents=True, exist_ok=True)
            history_db_path = base / f"{run_id}.db"
            cfg["history_db_path"] = str(history_db_path)
        else:
            default_root = Path(os.environ.get("MEM0_HISTORY_ROOT", "/tmp/mem0_history"))
            default_root.mkdir(parents=True, exist_ok=True)
            history_db_path = default_root / f"{run_id}.db"
            cfg["history_db_path"] = str(history_db_path)
        cls._history_db_paths[run_id] = history_db_path
        # Inject the process-shared QdrantClient so all run_ids reuse ONE httpx
        # connection pool instead of each opening (and leaking into TIME_WAIT) its
        # own connections to the single qdrant server — the [Errno 99] ephemeral
        # source-port exhaustion under concurrent rollout. mem0's Qdrant uses the
        # `client` verbatim when present (bypasses host/port), but QdrantConfig's
        # validator still requires host/port, so cfg keeps both. Only remote
        # (host+port) qdrant is pooled; path-based local / non-qdrant untouched.
        vs = cfg.get("vector_store")
        if isinstance(vs, dict) and vs.get("provider") == "qdrant":
            vcfg = vs.get("config")
            if isinstance(vcfg, dict) and vcfg.get("host") and vcfg.get("port"):
                vcfg["client"] = cls._get_shared_qdrant(vcfg["host"], vcfg["port"])
        inst = PatchedMem0Memory.from_config(cfg)
        # Diagnostic embed timing (mem0_instrument): wall-clock per embedder
        # HTTP call, surfaced via the env's rl4mem_latency_* sub-segments.
        wrap_embedding_model(inst)
        return inst

    @classmethod
    def _get_shared_qdrant(cls, host: str, port: int):
        """Return the process-shared QdrantClient for (host, port), building once.

        Called from ``_build`` under ``_lock`` (via ``get_or_create``), so the
        lazy init is already serialized — do NOT re-acquire ``_lock`` here.
        """
        key = (str(host), int(port))
        client = cls._shared_qdrant.get(key)
        if client is None:
            from .qdrant_resilience import build_resilient_qdrant_client

            client = build_resilient_qdrant_client(str(host), int(port))
            cls._shared_qdrant[key] = client
        return client

    @staticmethod
    def _close_clients(clients: list) -> None:
        """Best-effort close of shared QdrantClients. Call OUTSIDE ``_lock``."""
        for client in clients:
            try:
                client.close()
            except Exception:
                pass

    @staticmethod
    def _delete_history_db_files(history_path: Path | None) -> None:
        if history_path is None:
            return
        for path in (
            history_path,
            Path(f"{history_path}-wal"),
            Path(f"{history_path}-shm"),
            Path(f"{history_path}-journal"),
        ):
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass
