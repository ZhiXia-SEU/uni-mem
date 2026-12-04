"""``PhasedMemoryVerlBackend`` — two-phase ``generate_episodes`` for Mode C.

Subclasses the existing ``MemoryVerlBackend`` (so ALL its seams — global_step
plumb, overlong guard, drop-stats drain, merge-ratio monitor, credit dump — are
inherited unchanged) and overrides only ``generate_episodes`` to (re)build the
frozen ingestion pools BEFORE the query rollouts, each refresh epoch.

Why here and not lazily in the query workflow's reset: ``generate_episodes`` runs
at a clean batch boundary inside the single ``num_cpus=1`` TaskRunner actor, with
the rollout engine in hand and BEFORE the ``n_parallel_tasks`` async query
rollouts start — so the greedy ingestion pass can't reenter an in-flight rollout
or contend on a lock (see the plan's §3 Option-1 reasoning).

The pool epoch / rebuild decision is the pure, unit-tested logic in
``pool_manager`` (``should_rebuild`` / ``epoch_for_step`` / ``pool_run_id``); this
module only wires it to the rllm engine + ``Mem0Factory`` freeze/teardown.

BOX-ONLY: imports rllm/verl and drives the engine — validated on the A800. The
pure decisions it delegates to are tested locally (``test_phased_pool_manager``).
"""
from __future__ import annotations

import copy
import json
import logging

logger = logging.getLogger(__name__)

# Store key holding the last epoch whose pools were built.
STORE_POOL_EPOCH_KEY = "rl4mem_phased_pool_epoch"

# Store keys written by the phased entry before launcher.train() so the backend
# actor (Ray-serialised by value, NOT env-var forwarding) can read ni/nq/prefix.
STORE_ALT_INGEST_STEPS_KEY = "rl4mem_phased_alt_ingest_steps"
STORE_ALT_QUERY_STEPS_KEY = "rl4mem_phased_alt_query_steps"
STORE_POOL_PREFIX_KEY = "rl4mem_phased_pool_prefix"
STORE_POOL_FAILED_KEY = "rl4mem_phased_pool_failed_conversations"


def _phased_store_cfg(store) -> dict:
    """Read phased knobs from the Store (written by the phased entry).

    The Store is serialised by value into the Ray actor, so all siblings see
    the same static values without any env-var forwarding. Falls back to safe
    defaults (ni=nq=1, prefix="pool") when the Store is absent or a key is
    missing — matches the ctor defaults in ``PhasedMemoryAgentWorkflow``.
    """
    def _get(key, default):
        if store is None:
            return default
        try:
            v = store.get(key, default)
            return v if v is not None else default
        except Exception:  # noqa: BLE001 — store hiccup must not crash the actor
            return default
    return {
        "alt_ingest_steps": max(1, int(_get(STORE_ALT_INGEST_STEPS_KEY, 1))),
        "alt_query_steps": max(1, int(_get(STORE_ALT_QUERY_STEPS_KEY, 1))),
        "pool_run_id_prefix": str(_get(STORE_POOL_PREFIX_KEY, "pool")),
    }


# --- pure helpers (import-free of rllm; unit-tested locally) -----------------

def _coerce_row_value(v):
    """Normalise a non_tensor cell: JSON-decode a str, ndarray→list, else as-is.

    veRL stores non-tensors as numpy object arrays; a column cell may be a Python
    list already (turn list), a numpy array, or a JSON string round-tripped through
    the parquet. Coerce all three to a plain Python value so callers see uniform
    lists/dicts.
    """
    if isinstance(v, str):
        try:
            return json.loads(v)
        except (json.JSONDecodeError, ValueError):
            return v
    if isinstance(v, (list, dict)):
        return v
    tolist = getattr(v, "tolist", None)
    if tolist is not None:
        try:
            return tolist()
        except Exception:  # noqa: BLE001 — leave exotic cells untouched
            return v
    return v


def _iter_batch_rows(ntb: dict):
    """Yield per-row dicts by zipping EVERY non_tensor column — the DataProto
    fallback shape (each dataset field its own ``non_tensor_batch`` key).

    Only reached when a batch is NOT the rllm-native ``list[dict]`` (see
    ``_row_dicts``): a verl-native DataProto keeps each dataset column as its own
    key, so a per-row task is the i-th cell of every column. Any column that is
    itself a packed row dict (``extra_info`` / ``task`` / ``raw_task``) is merged
    in too, so we recover the fields whether the reader kept them flat OR packed.
    """
    keys = list(ntb.keys())
    if not keys:
        return
    try:
        n = min(len(ntb[k]) for k in keys)
    except TypeError:
        return
    for i in range(n):
        row: dict = {}
        for k in keys:
            try:
                row[k] = _coerce_row_value(ntb[k][i])
            except Exception:  # noqa: BLE001 — a bad column cell must not abort the row
                row[k] = None
        for packed_key in ("extra_info", "task", "raw_task"):
            packed = row.get(packed_key)
            if isinstance(packed, dict):
                for pk, pv in packed.items():
                    row.setdefault(pk, pv)
        yield row


def _row_dicts(batch):
    """Yield each task row dict from a ``generate_episodes`` batch.

    rllm 0.3.0-pre passes a plain ``list[dict]`` — each element a dataset row with
    ``conversation_id`` / ``conversation`` at the TOP LEVEL (the SAME object the
    workflow reads via ``task.get("conversation_id")``; rl4memory loads with the
    ``as_tasks=False`` default so rows are dicts, not ``Task`` objects). This is the
    real shape the on-box smoke had — the earlier ``non_tensor_batch`` reader
    assumed a verl DataProto that ``generate_episodes`` never receives here, so it
    read ``None`` and built 0 pools.

    Defensive across shapes: a ``list``/``tuple`` (or an object exposing ``.data``)
    is iterated as rows directly; a ``Task`` object carries its row in
    ``.metadata``; a JSON-string row is decoded. Only when the batch is NEITHER a
    row-list NOR carries ``.data`` do we fall back to zipping a DataProto's
    ``non_tensor_batch`` columns.
    """
    items = None
    if isinstance(batch, (list, tuple)):
        items = batch
    else:
        data = getattr(batch, "data", None)
        if isinstance(data, (list, tuple)):
            items = data
    if items is not None:
        for item in items:
            # Task object (as_tasks=True path) → its row dict lives in .metadata.
            if not isinstance(item, dict) and hasattr(item, "metadata"):
                item = item.metadata
            if isinstance(item, str):
                item = _coerce_row_value(item)
            if isinstance(item, dict):
                yield item
        return
    # Fallback: a verl-native DataProto with flat non_tensor columns.
    ntb = getattr(batch, "non_tensor_batch", None)
    if isinstance(ntb, dict) and ntb:
        yield from _iter_batch_rows(ntb)


def index_batch_conversations(batch) -> dict:
    """``{conversation_id: full turn list}`` for the batch's unique conversations.

    One pool per conversation → dedup by id, keep the first turn list seen. Reads
    each row's top-level fields (``list[dict]`` — the rllm-native batch), with a
    DataProto column fallback. A conversation whose turn list can't be recovered is
    skipped and the actual row keys are printed, so a silently-empty index
    (→ empty pools) is at least diagnosable in the logs.
    """
    index: dict = {}
    seen_a_row = False
    skipped = 0
    for row in _row_dicts(batch):
        seen_a_row = True
        cid = row.get("conversation_id")
        conv = row.get("conversation")
        if cid is None or conv is None:
            skipped += 1
            continue
        index.setdefault(str(cid), conv)
    if not index:
        # Every row failed to yield a (conversation_id, conversation) — the exact
        # empty-pool collapse. Print the batch shape + ACTUAL row keys so the next
        # mismatch is a one-glance fix, not another guess-the-key round.
        sample_keys = None
        for row in _row_dicts(batch):
            sample_keys = sorted(row.keys())
            break
        print(
            f"[phased] index_batch_conversations recovered 0 conversations "
            f"(batch type={type(batch).__name__}, saw_rows={seen_a_row}, "
            f"skipped={skipped}); first-row keys={sample_keys}", flush=True,
        )
    elif skipped:
        print(f"[phased] index_batch_conversations skipped {skipped} rows "
              f"(kept {len(index)} conversations)", flush=True)
    return index


def pool_build_tasks(conv_index, epoch, prefix) -> list[dict]:
    """Per-conversation pool-build task dicts (empty QA, phase-stamped)."""
    from ..environments.phased_memory_env import (
        PHASE_POOL_BUILD,
        PHASE_STAMP_FIELD,
        POOL_RUN_ID_STAMP_FIELD,
    )
    from .pool_manager import pool_run_id

    tasks: list[dict] = []
    for cid, conv in conv_index.items():
        tasks.append({
            "conversation_id": cid,
            "conversation": conv,
            "qa_pairs": [],
            "data_source": "locomo",
            PHASE_STAMP_FIELD: PHASE_POOL_BUILD,
            POOL_RUN_ID_STAMP_FIELD: pool_run_id(prefix, cid, epoch),
        })
    return tasks


def filter_pool_batch(batch, excluded: set[str]):
    """Filter whole conversations, preserving row types and batch metadata."""
    def keep(item):
        row = item.metadata if hasattr(item, "metadata") else item
        row = _coerce_row_value(row)
        return not isinstance(row, dict) or str(row.get("conversation_id")) not in excluded

    if isinstance(batch, (list, tuple)):
        rows = [item for item in batch if keep(item)]
        return tuple(rows) if isinstance(batch, tuple) else rows
    if isinstance(getattr(batch, "data", None), (list, tuple)):
        result = copy.copy(batch)
        result.data = filter_pool_batch(batch.data, excluded)
        return result
    if isinstance(getattr(batch, "non_tensor_batch", None), dict):
        indices = [i for i, row in enumerate(_row_dicts(batch)) if keep(row)]
        # DataProto.select_idxs selects tensors AND non-tensors in lockstep.
        return batch.select_idxs(indices)
    raise TypeError(f"Unsupported pool batch type: {type(batch).__name__}")


def pool_episode_failures(expected: dict, episode) -> list[str]:
    """Return every validation failure, also used on fallback attempts."""
    reason = getattr(episode, "termination_reason", None)
    reason = getattr(reason, "value", reason)
    failures = []
    if reason != "env_done":
        failures.append(f"termination={reason!r}")
    info = getattr(episode, "info", {}) or {}
    if isinstance(info, dict) and info.get("error"):
        failures.append(f"error={info['error']}")
    metadata = [getattr(episode, "metrics", {}) or {}, info]
    for traj in getattr(episode, "trajectories", []) or []:
        steps = getattr(traj, "steps", []) or []
        if steps:
            metadata.append(getattr(steps[-1], "info", {}) or {})
    for item in metadata:
        if not isinstance(item, dict):
            continue
        nested = item.get("metadata")
        for candidate in (item, nested if isinstance(nested, dict) else {}):
            if float(candidate.get("reward_error_flag", 0) or 0) != 0:
                failures.append("reward_error_flag=1")
    task = getattr(episode, "task", None)
    cid = task.get("conversation_id") if isinstance(task, dict) else None
    ep_id = getattr(episode, "task_id", None) or str(getattr(episode, "id", "")).split(":")[0]
    if cid is not None and str(cid) != str(expected["conversation_id"]):
        failures.append(f"task_id mismatch ({cid!r})")
    elif cid is None and ep_id and str(ep_id) != str(expected["conversation_id"]):
        failures.append(f"episode id mismatch ({ep_id!r})")
    return failures


def _pool_memory_count(run_id: str) -> int:
    """Count memories stored under ``run_id`` (0 on any error / empty store).

    ``top_k`` is EXPLICIT and matches ``AgenticMemoryEnv._final_memory_count``:
    mem0's ``get_all`` default page size truncates, so the un-parameterised call
    reported a flat 20 per pool while the very same stores measured ~500 at
    episode end — a number that reads as "the pool build barely wrote anything"
    when the build was in fact healthy.
    """
    from ..tools.mem0_factory import Mem0Factory

    try:
        mem = Mem0Factory.get_or_create(run_id)
        res = mem.get_all(filters={"run_id": run_id}, top_k=10_000)
    except Exception:  # noqa: BLE001
        return 0
    if isinstance(res, dict):
        res = res.get("results", [])
    return len(res) if isinstance(res, list) else 0


def _make_phased_backend_class():
    """Build the backend lazily so lifecycle tests do not need rllm/verl."""
    from .backend_ext import _make_backend_class
    from .pool_build_retry import (
        POOL_BUILD_TEMPERATURE_FIELD, STORE_POOL_RETRY_CONFIG_KEY,
        PoolBatchSkipped, pool_retry_config, execute_pool_attempt,
    )
    from ..tools.mem0_factory import Mem0Factory

    MemoryVerlBackend = _make_backend_class()

    class PhasedMemoryVerlBackend(MemoryVerlBackend):
        name = "verl_rl4mem_phased"

        def _blacklist(self, engine):
            # Backend-local state also works without a Store. Copy-on-write keeps
            # Store serialization from losing updates to a returned dictionary.
            result = dict(getattr(self, "_pool_blacklist", {}))
            store = getattr(engine, "store", None)
            if store is not None:
                result.update(store.get(STORE_POOL_FAILED_KEY, {}) or {})
            self._pool_blacklist = result
            return result

        def _exclude_failed(self, batch, engine):
            failed = self._blacklist(engine)
            if not failed:
                return batch
            return filter_pool_batch(batch, set(failed))

        async def generate_episodes(self, batch, agent_workflow_engine, is_validation=False, **kwargs):
            self._last_pool_build_stats = {"retries": 0, "failed": 0, "succeeded": 0,
                                           "skipped_tasks": 0, "skipped_batch": 0}
            try:
                return await self._generate_pool_episodes(
                    batch, agent_workflow_engine, is_validation=is_validation, **kwargs
                )
            except PoolBatchSkipped:
                self._last_pool_build_stats["skipped_batch"] = 1
                self._last_pool_build_stats["skipped_tasks"] = len(list(_row_dicts(batch)))
                # Pool execution bypassed base.generate_episodes, including its
                # KV-cache sleep. Preserve that lifecycle before on_batch_end's
                # weight sync, even when no query rollouts survived.
                manager = getattr(self, "checkpoint_manager", None)
                if manager is not None and not getattr(self, "is_separated", False):
                    await manager.sleep_replicas()
                raise

        async def on_batch_end(self, trainer_state):
            metrics = getattr(trainer_state, "metrics", None)
            if isinstance(metrics, dict):
                for key, value in getattr(self, "_last_pool_build_stats", {}).items():
                    metrics[f"phased/pool_build_{key}"] = value
                metrics["phased/pool_blacklist_size"] = len(getattr(self, "_pool_blacklist", {}))
            await super().on_batch_end(trainer_state)

        async def _generate_pool_episodes(self, batch, agent_workflow_engine, is_validation=False, **kwargs):
            from .backend_ext import resolve_global_step
            from .pool_manager import QUERY, active_phase

            engine = agent_workflow_engine
            cfg = _phased_store_cfg(getattr(engine, "store", None))
            is_query = active_phase(
                resolve_global_step(engine),
                alt_ingest_steps=cfg["alt_ingest_steps"],
                alt_query_steps=cfg["alt_query_steps"],
            ) == QUERY
            if not is_validation and is_query:
                # Filter whole conversations BEFORE upstream repeats tasks into n
                # siblings. Training grouping therefore still receives full groups.
                original_count = len(list(_row_dicts(batch)))
                batch = self._exclude_failed(batch, engine)
                if original_count and not list(_row_dicts(batch)):
                    raise PoolBatchSkipped("all conversations are blacklisted")
                await self._maybe_build_pools(batch, engine)
                batch = self._exclude_failed(batch, engine)
                retained_count = len(list(_row_dicts(batch)))
                self._last_pool_build_stats["skipped_tasks"] = original_count - retained_count
                print(f"[phased] query tasks retained={retained_count}/{original_count}, "
                      f"blacklisted={len(self._blacklist(engine))}", flush=True)
                if not retained_count:
                    raise PoolBatchSkipped("all pool builds failed; no query rollouts launched")
            return await super().generate_episodes(
                batch, agent_workflow_engine=engine, is_validation=is_validation, **kwargs
            )

        async def _maybe_build_pools(self, batch, engine):
            from .backend_ext import resolve_global_step
            from .pool_manager import QUERY, active_phase, epoch_for_step, should_rebuild

            step = int(resolve_global_step(engine) or 0)
            store = getattr(engine, "store", None)
            cfg = _phased_store_cfg(store)
            ni, nq = cfg["alt_ingest_steps"], cfg["alt_query_steps"]
            if active_phase(step, alt_ingest_steps=ni, alt_query_steps=nq) != QUERY:
                return
            last_epoch = getattr(self, "_pool_epoch", None)
            if store is not None:
                last_epoch = store.get(STORE_POOL_EPOCH_KEY, last_epoch)
            if not should_rebuild(step, last_epoch, alt_ingest_steps=ni, alt_query_steps=nq):
                return
            conv_index = index_batch_conversations(batch)
            if not conv_index:
                raise RuntimeError(
                    f"[phased] no valid conversations for pool build (step {step}); "
                    "query rollouts aborted; existing pools and pool epoch are unchanged."
                )
            conv_index = {cid: conv for cid, conv in conv_index.items()
                          if cid not in self._blacklist(engine)}
            if not conv_index:
                raise PoolBatchSkipped("all conversations are blacklisted")
            epoch = epoch_for_step(step, alt_ingest_steps=ni, alt_query_steps=nq)
            print(f"[phased] rebuilding {len(conv_index)} pools for epoch {epoch} "
                  f"(step {step}, ni={ni} nq={nq})", flush=True)
            Mem0Factory.cleanup_all()
            Mem0Factory.set_defer_cleanup(True)
            counts = await self._build_pools_greedy(engine, conv_index, epoch, cfg["pool_run_id_prefix"])
            if not counts:
                # The prior pools were torn down; their historical epoch must not
                # be advertised as reusable after an unsuccessful refresh.
                self._pool_epoch = None
                if store is not None:
                    store.set(STORE_POOL_EPOCH_KEY, None)
                raise PoolBatchSkipped(f"all {len(conv_index)} pools failed at step {step}")
            self._pool_epoch = int(epoch)
            if store is not None:
                store.set(STORE_POOL_EPOCH_KEY, int(epoch))

        async def _build_pools_greedy(self, engine, conv_index, epoch, prefix):
            """Build each pool from scratch; retries change only temperature.

            Successful pools are retained. Only the failed conversation's
            namespace is cleaned between attempts. Validate completion, identity,
            reward metadata and nonempty storage on EVERY attempt.
            """
            from ..environments.phased_memory_env import POOL_RUN_ID_STAMP_FIELD

            tasks = pool_build_tasks(conv_index, epoch, prefix)
            if not tasks:
                raise RuntimeError(f"[phased] no pool build tasks (epoch {epoch})")
            execute = getattr(engine, "execute_tasks", None)
            if execute is None:
                raise RuntimeError("[phased] engine has no execute_tasks")
            store = getattr(engine, "store", None)
            cfg = pool_retry_config(store.get(STORE_POOL_RETRY_CONFIG_KEY, {}) if store is not None else {})
            temperatures = [0.0, *cfg["pool_build_retry_temperatures"]]
            counts = {}
            retries = 0
            failures = {}
            for task in tasks:
                cid = task["conversation_id"]
                if cid in self._blacklist(engine):
                    continue
                run_id = task[POOL_RUN_ID_STAMP_FIELD]
                history = []
                for attempt, temperature in enumerate(temperatures, 1):
                    if attempt > 1:
                        retries += 1
                    print(f"[phased] pool build {cid} attempt {attempt}/{len(temperatures)} "
                          f"temperature={temperature}", flush=True)
                    attempt_task = dict(task, **{POOL_BUILD_TEMPERATURE_FIELD: temperature})
                    try:
                        episodes = await execute_pool_attempt(engine, attempt_task)
                        episodes = list(episodes) if episodes is not None else []
                        if len(episodes) != 1:
                            raise RuntimeError(f"execute_tasks returned {len(episodes)} episodes for one pool task")
                        problems = pool_episode_failures(task, episodes[0])
                        count = 0 if problems else _pool_memory_count(run_id)
                        if not problems and count <= 0:
                            problems = ["empty pool after env_done"]
                        if not problems:
                            counts[cid] = count
                            print(f"[phased] pool build {cid} succeeded, attempt={attempt}, "
                                  f"memories={count}", flush=True)
                            break
                        reason = "; ".join(problems)
                    except Exception as exc:
                        reason = f"{type(exc).__name__}: {exc}"
                    # Forced cleanup also runs after the LAST failed attempt.
                    # Do not continue a partial ingestion or combine two builds.
                    Mem0Factory.cleanup(run_id, force=True)
                    history.append({"attempt": attempt, "temperature": temperature, "reason": reason})
                    print(f"[phased] pool build {cid} failed: {reason}", flush=True)
                else:
                    record = {"reason": history[-1]["reason"], "attempts": len(history),
                              "epoch": int(epoch), "history": history}
                    failures[cid] = record
                    if cfg["pool_build_failure_mode"] == "raise":
                        for succeeded in counts:
                            Mem0Factory.cleanup(
                                next(t[POOL_RUN_ID_STAMP_FIELD] for t in tasks
                                     if t["conversation_id"] == succeeded), force=True
                            )
                        raise RuntimeError(f"pool build failed after retries: {cid}: {record['reason']}")
                    blacklist = dict(self._blacklist(engine))
                    blacklist[cid] = record
                    self._pool_blacklist = blacklist
                    if store is not None:
                        store.set(STORE_POOL_FAILED_KEY, blacklist)
                    print(f"[phased] {cid} added to pool/query blacklist for this training process",
                          flush=True)
            self._last_pool_build_stats = {
                "retries": retries, "failed": len(failures), "succeeded": len(counts),
                "skipped_tasks": 0, "skipped_batch": 0,
            }
            print(f"[phased] phased_pool_memory_count={sum(counts.values())}, "
                  f"per-pool={counts}, retries={retries}, failed={len(failures)}", flush=True)
            return counts

    return PhasedMemoryVerlBackend
def get_phased_backend_class():
    """Return ``PhasedMemoryVerlBackend`` (arms swanlab grouping like the base)."""
    from .swanlab_grouping_patch import arm_swanlab_local_grouping

    arm_swanlab_local_grouping()
    return _make_phased_backend_class()
