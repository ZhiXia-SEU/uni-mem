"""Driver-owned shared Mem0 service executed by named Ray actors.

The training driver creates and warms one pool with ``create_shared_mem0_pool``.
Rollout workers receive its serializable descriptor and only attach handles via
``attach_shared_mem0_pool``; they never create child actors or subprocesses.
Each run_id is routed deterministically to one actor, keeping its history SQLite
state local to that actor while Mem0's run_id filter isolates Qdrant records.

This module intentionally has no per-rollout actor-creation API. That previous
shape could recreate the nested-Ray/NPU failure mode that the shared service is
meant to eliminate.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import uuid
from typing import Any

logger = logging.getLogger(__name__)

_DESCRIPTOR_VERSION = 1

# Lazy import ray to avoid import error on machines without Ray
try:
    import ray
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False
    ray = None  # type: ignore


# ---- Ray actor worker: per-actor Mem0Factory cache + six forwarding methods ----

if RAY_AVAILABLE:
    @ray.remote(num_cpus=1)  # type: ignore
    class Mem0WorkerActor:
        """Ray actor worker: 独立 GIL + per-run_id Mem0Factory 缓存."""

        def __init__(self, config_dict: dict, worker_idx: int):
            """初始化 actor.

            Args:
                config_dict: mem0 config dict (from main process)
                worker_idx: worker 索引 [0, N)
            """
            self.worker_idx = worker_idx

            # The service is the only actor pool. Set this value rather than
            # delete it so a later dotenv import cannot restore it.
            os.environ["RL4MEM_MEM0_RAY_ACTORS"] = "0"

            # CRITICAL: 清空代理环境变量,避免内网 HTTP 请求被错误路由到代理
            # (Ray actor spawn 时继承主进程环境,embedding/qdrant 服务在内网不应走代理)
            # Keep the keys PRESENT but empty.  Deleting them is insufficient:
            # a later import-time dotenv(load_dotenv, override=False) can reload
            # the proxy from the repository .env.  Empty keys also make httpx's
            # trust_env path unambiguously direct.
            for _pv in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
                        "http_proxy", "https_proxy", "all_proxy", "no_proxy"):
                os.environ[_pv] = ""
            os.environ["RL4MEMORY_CORP_NETWORK"] = "0"

            # Configure actor 自己的 Mem0Factory
            from uni_mem.tools.mem0_factory import Mem0Factory
            Mem0Factory.configure(config_dict)

            logger.info(f"Mem0WorkerActor[{worker_idx}] initialized (pid={os.getpid()})")

        def warmup(self) -> int:
            """预热 embed + spaCy,返回 worker_idx 作为 barrier 确认."""
            from uni_mem.tools.mem0_factory import Mem0Factory

            warmup_rid = f"_warmup_actor{self.worker_idx}"
            m = Mem0Factory.get_or_create(warmup_rid)

            # 触发 embed
            m.embedding_model.embed("warmup text", "search")

            # 触发 spaCy full model + lemma model
            from mem0.utils.entity_extraction import extract_entities
            from mem0.utils.lemmatization import lemmatize_for_bm25
            _ = extract_entities("warmup text to load spacy")
            _ = lemmatize_for_bm25("another text for lemma model")

            # 清理 warmup Memory
            Mem0Factory.cleanup(warmup_rid)

            logger.info(f"Mem0WorkerActor[{self.worker_idx}] warmed (embed + spaCy loaded)")
            return self.worker_idx

        def add_raw(self, run_id: str, content: str, metadata: dict | None) -> dict:
            """对应 _worker_add_raw."""
            from uni_mem.tools.mem0_factory import Mem0Factory
            m = Mem0Factory.get_or_create(run_id)
            return m.add_raw(content=content, metadata=metadata, run_id=run_id)

        def search(self, run_id: str, query: str, filters: dict | None, top_k: int) -> list[dict]:
            """对应 _worker_search."""
            from uni_mem.tools.mem0_factory import Mem0Factory
            m = Mem0Factory.get_or_create(run_id)
            return m.search(query, filters=filters, top_k=top_k)

        def update(
            self, run_id: str, memory_id: str, data: str, metadata: dict | None
        ) -> dict:
            """对应 _worker_update."""
            from uni_mem.tools.mem0_factory import Mem0Factory
            m = Mem0Factory.get_or_create(run_id)
            return m.update(memory_id, data, metadata=metadata)

        def delete(self, run_id: str, memory_id: str, metadata: dict | None) -> dict:
            """对应 _worker_delete."""
            from uni_mem.tools.mem0_factory import Mem0Factory
            m = Mem0Factory.get_or_create(run_id)
            return m.delete(memory_id, metadata=metadata)

        def get(self, run_id: str, memory_id: str) -> dict | None:
            """对应 _worker_get."""
            from uni_mem.tools.mem0_factory import Mem0Factory
            m = Mem0Factory.get_or_create(run_id)
            return m.get(memory_id)

        def get_all(
            self, run_id: str, filters: dict | None, top_k: int
        ) -> list[dict] | dict:
            """对应 _worker_get_all."""
            from uni_mem.tools.mem0_factory import Mem0Factory
            m = Mem0Factory.get_or_create(run_id)
            return m.get_all(filters=filters, top_k=top_k)

        def cleanup(self, run_id: str) -> None:
            """清理该 run_id 的 vectors + history."""
            from uni_mem.tools.mem0_factory import Mem0Factory
            Mem0Factory.cleanup(run_id)

        def cleanup_all(self) -> None:
            """Driver shutdown path: remove any abandoned episode state too."""
            from uni_mem.tools.mem0_factory import Mem0Factory
            Mem0Factory.cleanup_all()
else:
    # Stub class when Ray is not available (will never be instantiated)
    class Mem0WorkerActor:  # type: ignore
        pass


# ---- client-side proxy: routes calls to the shared Ray actors ----

class Mem0RayActorProxy:
    """Memory-compatible handle attached to a driver-owned Ray actor pool."""

    def __new__(cls, *args: Any, **kwargs: Any):
        obj = super().__new__(cls)
        obj._state_lock = threading.Lock()
        return obj

    def _route_worker(self, run_id: str) -> int:
        """粘性路由: hash(run_id) % N."""
        return int(hashlib.md5(run_id.encode()).hexdigest(), 16) % self._n_workers

    def _call_actor(self, actor: Any, method_name: str, *args: Any) -> Any:
        """调用 actor 方法,阻塞等待结果.

        Args:
            actor: Ray actor handle
            method_name: method name (e.g., "add_raw")
            *args: method arguments

        Returns:
            method result

        Raises:
            RayActorError: actor died
            GetTimeoutError: call timed out
        """
        try:
            remote_fn = getattr(actor, method_name)
            return ray.get(remote_fn.remote(*args), timeout=self._timeout)
        except ray.exceptions.RayActorError as e:
            logger.error(f"Mem0RayActorProxy: actor died during {method_name}: {e}")
            raise
        except ray.exceptions.GetTimeoutError:
            logger.error(
                f"Mem0RayActorProxy: {method_name} timed out after {self._timeout}s"
            )
            raise

    def _extract_memory_ids(self, results: Any, run_id: str) -> None:
        """从 search/get_all 结果提取 memory_id → run_id 映射."""
        items = results.get("results", []) if isinstance(results, dict) else results
        if not isinstance(items, list):
            return
        memory_ids = [
            item.get("id") for item in items
            if isinstance(item, dict) and item.get("id")
        ]
        with self._state_lock:
            for mid in memory_ids:
                self._memory_id_to_run_id[mid] = run_id

    def active_run_ids(self) -> list[str]:
        """Snapshot run namespaces observed by this process-local proxy."""
        with self._state_lock:
            return list(self._seen_run_ids)

    # ---- mem0.Memory-compatible API ----

    def add_raw(
        self,
        content: str,
        *,
        run_id: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        metadata: dict | None = None,
    ) -> dict:
        """兼容 PatchedMem0Memory.add_raw，并按 run_id 路由."""
        if run_id is None:
            raise ValueError(
                "Mem0RayActorProxy.add_raw requires run_id; user_id/agent_id-only "
                "routing is not supported"
            )
        with self._state_lock:
            self._seen_run_ids.add(run_id)

        worker_idx = self._route_worker(run_id)
        actor = self._actors[worker_idx]
        result = self._call_actor(actor, "add_raw", run_id, content, metadata)

        # 缓存 memory_id → run_id
        if isinstance(result, dict):
            mid = result.get("id")
            if mid:
                with self._state_lock:
                    self._memory_id_to_run_id[mid] = run_id

        return result

    def search(
        self,
        query: str,
        filters: dict | None = None,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[dict]:
        """路由到 hash(run_id)%N 的 actor."""
        if filters is None or "run_id" not in filters:
            raise ValueError("Mem0RayActorProxy.search: filters={'run_id': ...} required")
        run_id = filters["run_id"]
        with self._state_lock:
            self._seen_run_ids.add(run_id)

        worker_idx = self._route_worker(run_id)
        actor = self._actors[worker_idx]
        results = self._call_actor(actor, "search", run_id, query, filters, top_k)

        self._extract_memory_ids(results, run_id)

        return results

    def update(self, memory_id: str, data: str, **kwargs: Any) -> dict:
        """通过 memory_id → run_id 映射路由."""
        with self._state_lock:
            run_id = self._memory_id_to_run_id.get(memory_id)
        if run_id is None:
            raise ValueError(
                f"Mem0RayActorProxy.update: memory_id={memory_id} not found in routing cache"
            )

        worker_idx = self._route_worker(run_id)
        actor = self._actors[worker_idx]
        result = self._call_actor(
            actor, "update", run_id, memory_id, data, kwargs.get("metadata")
        )

        # 刷新缓存
        if isinstance(result, dict):
            mid = result.get("id")
            if mid:
                with self._state_lock:
                    self._memory_id_to_run_id[mid] = run_id

        return result

    def delete(self, memory_id: str, **kwargs: Any) -> dict:
        """通过 memory_id → run_id 映射路由."""
        with self._state_lock:
            run_id = self._memory_id_to_run_id.get(memory_id)
        if run_id is None:
            raise ValueError(
                f"Mem0RayActorProxy.delete: memory_id={memory_id} not found in routing cache"
            )

        worker_idx = self._route_worker(run_id)
        actor = self._actors[worker_idx]
        result = self._call_actor(
            actor, "delete", run_id, memory_id, kwargs.get("metadata")
        )

        # 删除后从缓存移除
        with self._state_lock:
            self._memory_id_to_run_id.pop(memory_id, None)

        return result

    def get(self, memory_id: str, **kwargs: Any) -> dict | None:
        """通过 memory_id → run_id 映射路由."""
        with self._state_lock:
            run_id = self._memory_id_to_run_id.get(memory_id)
        if run_id is None:
            raise ValueError(
                f"Mem0RayActorProxy.get: memory_id={memory_id} not found in routing cache"
            )

        worker_idx = self._route_worker(run_id)
        actor = self._actors[worker_idx]
        result = self._call_actor(actor, "get", run_id, memory_id)

        # 刷新缓存
        if isinstance(result, dict):
            mid = result.get("id")
            if mid:
                with self._state_lock:
                    self._memory_id_to_run_id[mid] = run_id

        return result

    def get_all(
        self,
        run_id: str | None = None,
        top_k: int = 50,
        filters: dict | None = None,
        **kwargs: Any,
    ) -> list[dict] | dict:
        """兼容 Mem0 get_all 的 run_id/filters 两种调用形式."""
        if run_id is None and filters is not None:
            run_id = filters.get("run_id")
        if run_id is None:
            raise ValueError(
                "Mem0RayActorProxy.get_all requires run_id directly or via filters"
            )
        routed_filters = dict(filters or {})
        routed_filters.setdefault("run_id", run_id)
        with self._state_lock:
            self._seen_run_ids.add(run_id)

        worker_idx = self._route_worker(run_id)
        actor = self._actors[worker_idx]
        results = self._call_actor(actor, "get_all", run_id, routed_filters, int(top_k))

        self._extract_memory_ids(results, run_id)

        return results

    def cleanup(self, run_id: str) -> None:
        """转发到持有该 run_id 的 actor."""
        # 清理路由缓存中该 run_id 的所有 memory_id
        with self._state_lock:
            to_drop = [
                mid for mid, rid in self._memory_id_to_run_id.items()
                if rid == run_id
            ]
            for mid in to_drop:
                self._memory_id_to_run_id.pop(mid, None)

        worker_idx = self._route_worker(run_id)
        actor = self._actors[worker_idx]
        try:
            self._call_actor(actor, "cleanup", run_id)
        except Exception as e:
            logger.warning(f"Mem0RayActorProxy.cleanup({run_id}) failed: {e}")

        with self._state_lock:
            self._seen_run_ids.discard(run_id)

    def cleanup_all(self) -> None:
        """广播 cleanup 到所有 seen run_ids."""
        with self._state_lock:
            run_ids = list(self._seen_run_ids)
        for rid in run_ids:
            worker_idx = self._route_worker(rid)
            actor = self._actors[worker_idx]
            try:
                self._call_actor(actor, "cleanup", rid)
            except Exception as e:
                logger.warning(f"Mem0RayActorProxy.cleanup_all: {rid} failed: {e}")

        with self._state_lock:
            self._seen_run_ids.clear()
            self._memory_id_to_run_id.clear()

    def shutdown(self) -> None:
        """Release this process's handles; only the driver may kill actors."""
        self._actors = []


def _warm_actor_pool(actors: list[Any], parallelism: int, timeout: float) -> list[int]:
    """Warm actor 0 first so it alone bootstraps the shared Qdrant collection."""
    if not actors:
        return []

    results = list(ray.get([actors[0].warmup.remote()], timeout=timeout))
    for start in range(1, len(actors), parallelism):
        batch = actors[start:start + parallelism]
        results.extend(ray.get([actor.warmup.remote() for actor in batch], timeout=timeout))
    return results


def create_shared_mem0_pool(
    *,
    n_workers: int,
    config_dict: dict[str, Any],
    pool_name: str | None = None,
    namespace: str | None = None,
    call_timeout: float = 600.0,
    warmup_timeout: float = 180.0,
    warmup_parallelism: int | None = None,
) -> dict[str, Any]:
    """Create one named Mem0 actor pool from the Ray job driver.

    The return value is deliberately a plain dict: it can cross every rllm/Ray
    serialization boundary and lets rollout actors attach to this exact pool
    without creating children of their own.
    """
    if not RAY_AVAILABLE or not ray.is_initialized():
        raise RuntimeError("create_shared_mem0_pool requires an initialized Ray runtime")
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    if namespace is None:
        namespace = ray.get_runtime_context().namespace
    if not pool_name:
        pool_name = f"rl4mem-mem0-{uuid.uuid4().hex}"
    actor_names = [f"{pool_name}-{i}" for i in range(n_workers)]
    actors: list[Any] = []
    try:
        for idx, actor_name in enumerate(actor_names):
            actors.append(
                # Detached is required for lookup by descendant rollout tasks:
                # on this Ray deployment a job-scoped named actor is visible to
                # the driver but not reliably resolvable from another task even
                # when the namespace string matches.  The driver still kills
                # these explicitly in its finally block.
                Mem0WorkerActor.options(
                    name=actor_name, namespace=namespace, lifetime="detached"
                ).remote(
                    config_dict, idx
                )
            )
        # Constructing a Mem0 instance opens an HTTP connection to Qdrant. Warm
        # actor 0 alone so only one process can create a new collection; then
        # throttle the remaining startup work to avoid exhausting a busy node's
        # ephemeral ports (Errno 99). Normal request execution remains parallel.
        parallelism = warmup_parallelism
        if parallelism is None:
            parallelism = int(os.environ.get("RL4MEM_MEM0_WARMUP_PARALLELISM", "2"))
        parallelism = max(1, min(int(parallelism), n_workers))
        results = _warm_actor_pool(actors, parallelism, warmup_timeout)
    except Exception:
        for actor in actors:
            try:
                ray.kill(actor)
            except Exception:
                pass
        raise
    logger.info(
        "Mem0 shared Ray pool ready: name=%s namespace=%s actors=%s indices=%s",
        pool_name,
        namespace,
        n_workers,
        sorted(results),
    )
    return {
        "version": _DESCRIPTOR_VERSION,
        "pool_name": pool_name,
        "namespace": namespace,
        "actor_names": actor_names,
        "n_workers": n_workers,
        "call_timeout": call_timeout,
    }


def attach_shared_mem0_pool(descriptor: dict[str, Any]) -> Mem0RayActorProxy:
    """Attach a rollout process to a driver-created named actor pool."""
    if not RAY_AVAILABLE or not ray.is_initialized():
        raise RuntimeError("attach_shared_mem0_pool requires an initialized Ray runtime")
    if int(descriptor.get("version", -1)) != _DESCRIPTOR_VERSION:
        raise ValueError(f"unsupported Mem0 pool descriptor: {descriptor!r}")
    names = descriptor.get("actor_names")
    n_workers = int(descriptor.get("n_workers", 0))
    if not isinstance(names, list) or len(names) != n_workers or n_workers < 1:
        raise ValueError(f"invalid Mem0 pool descriptor: {descriptor!r}")
    namespace = descriptor.get("namespace")
    proxy = Mem0RayActorProxy.__new__(Mem0RayActorProxy)
    proxy._n_workers = n_workers
    proxy._timeout = float(descriptor.get("call_timeout", 600.0))
    proxy._seen_run_ids = set()
    proxy._memory_id_to_run_id = {}
    proxy._state_lock = threading.Lock()
    proxy._actors = [ray.get_actor(name, namespace=namespace) for name in names]
    logger.info("Mem0 worker attached to shared pool: name=%s actors=%d", descriptor["pool_name"], n_workers)
    return proxy


def destroy_shared_mem0_pool(descriptor: dict[str, Any]) -> None:
    """Kill the driver-owned actors. Safe to call during launcher cleanup."""
    if not RAY_AVAILABLE or not ray.is_initialized():
        return
    namespace = descriptor.get("namespace")
    actors = []
    for name in descriptor.get("actor_names", []):
        try:
            actors.append(ray.get_actor(name, namespace=namespace))
        except Exception as exc:  # actor may already be gone during Ray shutdown
            logger.warning("Mem0 shared pool cleanup skipped actor %s: %s", name, exc)
    # Normal episode cleanup is worker-driven.  This covers interrupted
    # trajectories before the actors disappear and avoids leaving vectors in
    # the shared collection after a failed training job.
    if actors:
        try:
            ray.get([actor.cleanup_all.remote() for actor in actors], timeout=120)
        except Exception as exc:
            logger.warning("Mem0 shared pool cleanup_all failed: %s", exc)
    for actor in actors:
        try:
            ray.kill(actor)
        except Exception as exc:
            logger.warning("Mem0 shared pool kill failed: %s", exc)
