"""``save_best`` — keep the checkpoint with the best VALIDATION ``avg_A_strict``.

``save_freq`` fires on a fixed step cadence (100 by default), while ``test_freq``
validates far more often (5). With that pair, 20 validations pass between two
checkpoints, so the step where the policy actually peaked is almost never on
disk. This module adds a second, metric-driven save trigger: whenever a
validation produces a NEW BEST ``val/{data_source}/avg_A_strict``, the current
weights are written to ``rllm.checkpoint.save_best_dir``, replacing whatever was
there. That knob takes any path — absolute paths are welcome, so the best
checkpoint can live on a scratch disk rather than in the experiment tree; left
empty it defaults to ``<trainer.default_local_dir>/best``.

Design notes:

* **Trainer mixin, same shape as ``pool_build_retry.make_pool_skip_trainer``** —
  a factory returning a subclass of whatever trainer class it is handed, so the
  two compose (the phased path stacks this on top of the pool-skip wrapper).
* **Disabled → the base class is returned UNCHANGED** (identity, not an inert
  subclass), so ``save_best=0`` is byte-identical to before this existed.
* **Method names are probed, not assumed.** rllm lives only on the training box;
  the validation/save method names are resolved from candidate lists at
  construction and a miss raises with the full method listing, so a name change
  upstream surfaces immediately and names itself instead of silently no-op'ing.
* **Saving reuses the trainer's own save path** rather than reimplementing FSDP
  sharding: ``default_local_dir`` is temporarily repointed at a staging dir, the
  trainer's normal save runs, and the produced directory is renamed into place.
  The ``best/`` payload is therefore structurally identical to a ``global_step_N/``
  one, and the existing merge/eval tooling reads it with no changes.
* **fail-soft**: any error in the save path warns and training continues. A
  checkpoint-IO hiccup must not kill a run that is otherwise healthy (same
  posture as ``rllm.workflow.raise_on_error=false``).

The pure helpers (config parsing, metric extraction, new-best comparison) carry
no rllm/verl import and are unit-tested locally; only ``make_save_best_trainer``
touches the framework.
"""
from __future__ import annotations

import inspect
import json
import logging
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Validation entry points. rllm's UnifiedTrainer drives validation around
# unified_trainer.py:812-873 (on_validation_start -> generate -> val/{source}/{key}
# aggregation -> on_validation_end). Verified on the A800 (2026-09-18):
#   async _validate_async(self, trainer_state) -> dict
#   async _validate_async_with_pause(self, trainer_state, coordinator) -> dict
# EVERY name present on the class gets wrapped, not just the first: the
# `_with_pause` variant serves the separated/async-training path, and hooking one
# would leave the other silently unguarded. Double-firing (if one delegates to
# the other) is harmless — the second call carries the same value, which is not
# STRICTLY greater than the best just recorded, so it cannot re-save.
VALIDATE_METHOD_CANDIDATES = (
    "_validate_async",
    "_validate_async_with_pause",
    "validate_async",
    "_validate",
    "validate",
)
# Checkpoint entry points. Introspection on the 910B (2026-09-18) settled this:
#   * `UnifiedTrainer` has NO save method and never mentions save_freq /
#     save_checkpoint / actor_rollout_wg — the whole save path lives in the
#     BACKEND;
#   * the real caller is VerlBackend's batch-end hook
#     (rllm/trainer/verl/verl_backend.py:871-873):
#         if save_freq > 0 and trainer_state.global_step % save_freq == 0:
#             save_checkpoint(self.config, self.global_steps, self.actor_rollout_wg,
#                             train_dataloader=trainer_state.train_dataloader)
#   * `save_checkpoint` is a MODULE-LEVEL free function (verl/utils.py:222) that
#     builds `<config.trainer.default_local_dir>/global_step_{N}/actor` and calls
#     `actor_rollout_wg.save_checkpoint(...)`.
#
# So the call below REPRODUCES the framework's own call, with the same three
# arguments — not an interface we guessed, one rllm itself depends on. The one
# deliberate difference: we omit `train_dataloader`, so a `best/` carries weights
# only (dataloader state is for RESUMING, which is not what a best-eval checkpoint
# is for, and `data.pt` is large).
#
# The method-name candidates are kept only as a fallback for a relocation to a
# real method (on the trainer or its backend); the direct call is tried first.
SAVE_METHOD_CANDIDATES = (
    "_save_checkpoint",
    "save_checkpoint",
    "_save_ckpt",
    "save_ckpt",
    "_do_save_checkpoint",
)
# Attributes that may hold the actor+rollout worker group (the third argument of
# the free save_checkpoint). Verified on the 910B (2026-09-18): `VerlBackend`
# creates it in __init__ as ``self.actor_rollout_wg = None`` and assigns the real
# group later. The None is skipped, not accepted — a found-but-None value is
# treated as "not here, keep looking", so an unassigned backend slot does not
# mask a live one elsewhere. Used by both our backend subclasses too
# (backend_ext / phased_backend_ext inherit it).
WORKER_GROUP_ATTRS = (
    "actor_rollout_wg",
    "_actor_rollout_wg",
    "actor_rollout_worker_group",
    "worker_group",
    "_worker_group",
)
# Attributes on the trainer that may hold the backend, in preference order.
# `backend` is first because rllm's UnifiedTrainer takes `backend_cls` and keeps
# the instance under that name; the trailing spellings are cheap insurance.
SAVE_OWNER_ATTRS = ("backend", "_backend", "engine", "_engine")

# Printed with the failure when no save entry point is found, so the fix is one
# paste away instead of a round trip.
_INTROSPECT_HINT = (
    "Run this on the training box and update WORKER_GROUP_ATTRS / "
    "SAVE_METHOD_CANDIDATES in uni_mem/trainer/save_best.py:\n"
    "  python -c \"import inspect;"
    "from rllm.trainer.unified_trainer import UnifiedTrainer as T;"
    "import rllm.trainer.verl.utils as U;"
    "print(inspect.getsource(U.save_checkpoint));"
    "from rllm.trainer.verl.verl_backend import VerlBackend as B;"
    "print(inspect.getsource(B.__init__))\""
)

# Scratch dir the trainer's own save writes into before the result is renamed to
# the target. Placed BESIDE the target (not under the experiment dir) so the
# rename is same-filesystem — pointing save_best_dir at another disk would
# otherwise turn the publish step into a cross-device rename, which raises.
# Dot-prefixed so it never looks like a real checkpoint to tooling that globs
# ``global_step_*``.
STAGING_DIRNAME = ".best_staging"
# Displaced previous best, deleted right after the rename. Survives a crash in
# the tiny window between the two renames, so a best is never lost outright.
TRASH_PREFIX = ".best_trash_"
BEST_MANIFEST = "best.json"
# Used only when save_best_dir is left empty: <trainer.default_local_dir>/best.
DEFAULT_BEST_DIRNAME = "best"


@dataclass(frozen=True)
class SaveBestConfig:
    """Resolved save-best settings. Pure data — no OmegaConf, no rllm.

    ``target_dir`` is the FULL destination directory (already resolved), so the
    best checkpoint can be parked anywhere — a big scratch disk, a shared volume,
    another run's tree — not just under the experiment dir.

    ``ckpt_root`` is the run's real ``trainer.default_local_dir``. It is kept only
    to detect (and name) a leak if the save redirect fails; nothing is written
    there.
    """

    enabled: bool
    metric: str = "avg_A_strict"
    target_dir: str = ""
    ckpt_root: str = ""


def _as_bool(value, default: bool) -> bool:
    """Parse a yaml/CLI truthiness the way the launcher's env vars spell it.

    Hydra hands through ``true``/``false`` as real bools, but the shell override
    path spells the switch ``1``/``0`` as a STRING — and ``bool("0")`` is True,
    which would turn the documented off switch into an on switch.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    return default


def parse_save_best_config(config) -> SaveBestConfig:
    """Read ``rllm.checkpoint.*`` + ``trainer.default_local_dir`` off the config.

    Kept in its own namespace rather than ``rllm.trainer.*``: that block is
    mirrored into verl-native paths by rllm's ``sync_config`` against a
    ``_SHARED_KEYS`` whitelist, and putting unknown keys there is needless risk.

    ``save_best_dir`` is the destination, and it wins outright when set — give it
    an absolute path and the best checkpoint lands exactly there, on whatever
    disk you like (relative paths resolve against the CWD, same as
    ``trainer.default_local_dir`` itself does). Left empty it falls back to
    ``<default_local_dir>/best``, which needs a checkpoint root to exist; without
    either there is nowhere to write, so the feature disables itself.

    Enabled by default (the contract is ``save_best=1`` unless explicitly 0).
    """
    from omegaconf import OmegaConf

    enabled = _as_bool(
        OmegaConf.select(config, "rllm.checkpoint.save_best", default=True), True
    )
    metric = str(
        OmegaConf.select(config, "rllm.checkpoint.save_best_metric", default="avg_A_strict")
        or "avg_A_strict"
    )
    ckpt_root = str(OmegaConf.select(config, "trainer.default_local_dir", default="") or "")
    explicit = str(OmegaConf.select(config, "rllm.checkpoint.save_best_dir", default="") or "").strip()

    if explicit:
        target = Path(explicit).expanduser()
    elif ckpt_root:
        target = Path(ckpt_root).expanduser() / DEFAULT_BEST_DIRNAME
    else:
        if enabled:
            logger.warning(
                "save_best requested but neither rllm.checkpoint.save_best_dir nor "
                "trainer.default_local_dir is set; disabling."
            )
        enabled = False
        target = Path()

    return SaveBestConfig(
        enabled=enabled,
        metric=metric,
        target_dir=str(target),
        ckpt_root=ckpt_root,
    )


def extract_best_metric(metrics, metric: str = "avg_A_strict") -> float | None:
    """Mean of every ``val/{data_source}/{metric}`` entry, or None when absent.

    Validation metrics are namespaced per data source (``val/locomo/avg_A_strict``
    — unified_trainer.py:833-867), so with several sources there are several keys;
    averaging them gives one comparable scalar. A bare ``val/{metric}`` is also
    accepted for robustness.

    None means UNMEASURED (this validation reported nothing for the metric) and
    is never folded in as 0.0 — it must not clobber a real best, and it must not
    trigger a save. NaN is treated the same way.
    """
    if not isinstance(metrics, dict):
        return None
    suffix = f"/{metric}"
    values: list[float] = []
    for key, raw in metrics.items():
        key = str(key)
        if not key.startswith("val/"):
            continue
        if not (key.endswith(suffix) or key == f"val/{metric}"):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val):
            values.append(val)
    if not values:
        return None
    return sum(values) / len(values)


def is_new_best(value: float | None, best: float | None) -> bool:
    """Strictly greater than the running best. None (unmeasured) never wins.

    Strict ``>`` on purpose: a plateau re-saving the same score every validation
    would burn a full FSDP shard dump for no new information.
    """
    if value is None or not math.isfinite(value):
        return False
    if best is None or not math.isfinite(best):
        return True
    return value > best


def _resolve_methods(base, candidates, what: str) -> list[str]:
    """Every attribute of ``base`` present in ``candidates``, else raise loudly.

    Failing here (at trainer construction, before any GPU work) with the real
    method listing is the point: the alternative is a wrapper that silently
    never fires and a run that quietly saves no best checkpoint.
    """
    found = [n for n in candidates if callable(getattr(base, n, None))]
    if found:
        return found
    available = sorted(
        n for n in dir(base) if not n.startswith("__") and callable(getattr(base, n, None))
    )
    raise AttributeError(
        f"save_best: could not find the {what} method on {base.__name__}. "
        f"Tried {list(candidates)}. Available methods: {available}. "
        "Update the candidate list in uni_mem/trainer/save_best.py."
    )


def _read_global_step(trainer, trainer_state=None) -> int:
    """Current training step, preferring the state object handed to validation.

    rllm passes ``trainer_state`` straight into ``_validate_async``, and that is
    the authoritative step for this validation; the trainer attribute is the
    fallback (verl spells it ``global_steps``, rllm ``global_step``). Mirrors the
    same defensive read as ``backend_ext.resolve_global_step``.
    """
    if trainer_state is not None:
        for attr in ("global_step", "global_steps"):
            step = getattr(trainer_state, attr, None)
            if step is not None:
                try:
                    return int(step)
                except (TypeError, ValueError):
                    pass
    for attr in ("global_steps", "global_step"):
        step = getattr(trainer, attr, None)
        if step is not None:
            try:
                return int(step)
            except (TypeError, ValueError):
                continue
    return 0


def make_save_best_trainer(base, cfg: SaveBestConfig):
    """Return a ``base`` subclass that saves to ``cfg.target_dir`` on a new best.

    Composes with other trainer wrappers (the phased path stacks this on
    ``make_pool_skip_trainer``) because it only overrides the validation methods
    and forwards to the originals.
    """
    validate_names = _resolve_methods(base, VALIDATE_METHOD_CANDIDATES, "validation")

    class SaveBestTrainer(base):
        _save_best_cfg = cfg
        _save_best_validate_names = tuple(validate_names)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._best_metric_value: float | None = None
            self._best_metric_step: int | None = None
            # Latched off when the default_local_dir redirect is found not to
            # work (see _write_best_checkpoint); prevents repeated writes into
            # the real checkpoint series.
            self._save_best_disabled = False
            print(
                f"[save_best] armed: metric=val/*/{cfg.metric} "
                f"dir={cfg.target_dir} "
                f"(hooks {base.__name__}.{{{','.join(validate_names)}}}; "
                "save entry resolved on first new best)",
                flush=True,
            )

        def _candidate_owners(self):
            """[(label, object)] to search for save entry points / worker groups."""
            owners: list[tuple[str, object]] = [("trainer", self)]
            for attr in SAVE_OWNER_ATTRS:
                owner = getattr(self, attr, None)
                if owner is not None:
                    owners.append((attr, owner))
            return owners

        def _find_worker_group(self):
            """Locate the actor+rollout worker group for the free save function.

            Skips None deliberately: ``VerlBackend.__init__`` sets
            ``self.actor_rollout_wg = None`` up front and fills it in later, so a
            found-but-None slot means "not ready / not here", not "found". Being
            lenient here would hand ``save_checkpoint`` a None and fail the save
            while reporting success — and on the trainer side an unassigned slot
            could mask the backend's live one.
            """
            for owner_label, owner in self._candidate_owners():
                for attr in WORKER_GROUP_ATTRS:
                    group = getattr(owner, attr, None)
                    if group is not None:
                        return group, f"{owner_label}.{attr}"
            return None, None

        def _save_checkpoint_direct(self, dest: Path, step: int) -> str | None:
            """Call rllm's free ``save_checkpoint`` with our own destination.

            This reproduces VerlBackend's own save call (verl_backend.py:871-873)
            — same function, same three arguments — so it depends on nothing
            beyond what rllm itself relies on. Two deliberate differences:

            * we pass a COPY of the config pointed at our destination, so the
              live config keeps the real checkpoint root. That also keeps
              ``latest_checkpointed_iteration.txt`` (which save_checkpoint writes
              next to it, and resume reads) inside the staging dir, where it is
              discarded — a best-save must never move the resume pointer;
            * we omit ``train_dataloader``: ``best/`` holds weights only.

            Returns a label on success, or None if the route is unavailable here
            (no worker group, no such function) so the caller can fall back.
            """
            from omegaconf import OmegaConf

            try:
                from rllm.trainer.verl.utils import save_checkpoint as _rllm_save
            except Exception:  # noqa: BLE001 — relocated upstream; fall back
                return None
            group, group_label = self._find_worker_group()
            if group is None:
                return None

            cfg = OmegaConf.create(OmegaConf.to_container(self.config, resolve=True))
            cfg.trainer.default_local_dir = str(dest)
            if "default_hdfs_dir" in cfg.trainer:
                cfg.trainer.default_hdfs_dir = None
            # Cap retention at 1 INSIDE the staging dir: the staging step writes
            # exactly one step, and the target is replaced wholesale by
            # _swap_into_place, so pruning siblings there is a no-op. It also
            # keeps a leftover staging dir from accumulating steps if a crash
            # interrupts the publish.
            cfg.trainer.max_actor_ckpt_to_keep = 1
            _rllm_save(cfg, step, group)
            return f"rllm.trainer.verl.utils.save_checkpoint(config, {step}, {group_label})"

        def _call_save_method(self, dest: Path, step: int) -> str | None:
            """Fallback: a real save METHOD on the trainer or its backend.

            Also exercises the ``default_local_dir`` redirect, since a method
            takes no path argument and has to read the destination off the config.
            """
            save_fn, label = None, None
            for owner_label, owner in self._candidate_owners():
                for name in SAVE_METHOD_CANDIDATES:
                    fn = getattr(owner, name, None)
                    if callable(fn):
                        save_fn, label = fn, f"{owner_label}.{name}"
                        break
                if save_fn is not None:
                    break
            if save_fn is None:
                return None

            from omegaconf import open_dict

            targets, seen = [], set()
            for owner in (self, *(getattr(self, a, None) for a in SAVE_OWNER_ATTRS)):
                config = getattr(owner, "config", None) if owner is not None else None
                if config is None or id(config) in seen:
                    continue
                try:
                    original = config.trainer.default_local_dir
                except Exception:  # noqa: BLE001 — a config without that key isn't ours
                    continue
                seen.add(id(config))
                targets.append((config, original))
            if not targets:
                return None

            try:
                for config, _ in targets:
                    with open_dict(config):
                        config.trainer.default_local_dir = str(dest)
                save_fn()
            finally:
                for config, original in targets:
                    with open_dict(config):
                        config.trainer.default_local_dir = original
            return f"{label}() [default_local_dir redirected]"

        def _run_save_into(self, dest: Path, step: int) -> str:
            """Save the current weights under ``dest``. Returns what was called.

            Direct free-function call first (cleanest: explicit path, explicit
            step, no mutation of live state), then a method on the trainer or its
            backend. Raises when neither exists — the caller latches the feature
            off rather than retrying every validation.
            """
            label = self._save_checkpoint_direct(dest, step)
            if label is None:
                label = self._call_save_method(dest, step)
            if label is None:
                searched = ", ".join(lbl for lbl, _ in self._candidate_owners())
                self._save_best_disabled = True
                raise RuntimeError(
                    "save_best: no checkpoint-save route available — DISABLING for "
                    "this run. Tried rllm.trainer.verl.utils.save_checkpoint "
                    f"(needs one of {list(WORKER_GROUP_ATTRS)}) and "
                    f"{list(SAVE_METHOD_CANDIDATES)} on [{searched}]. "
                    f"{_INTROSPECT_HINT}"
                )
            return label

        # -------------------------------------------------- new-best bookkeeping

        def _consider_save_best(self, metrics, trainer_state=None) -> None:
            """Compare this validation's metric and save when it is a new best.

            Whole body is fail-soft: this is an observability/convenience feature
            layered on a training run, and a checkpoint IO failure must not take
            the run down with it.
            """
            if self._save_best_disabled:
                return
            try:
                value = extract_best_metric(metrics, self._save_best_cfg.metric)
                if value is None:
                    return
                if not is_new_best(value, self._best_metric_value):
                    return
                prev = self._best_metric_value
                step = _read_global_step(self, trainer_state)
                self._best_metric_value = value
                self._best_metric_step = step
                if step <= 0:
                    # val_before_train validates the BASE model at step 0. That is
                    # always the first value and so always a "new best", but the
                    # base weights already exist on disk — saving them would burn a
                    # full shard dump for a copy. Record it as the bar to beat.
                    print(
                        f"[save_best] step 0 baseline {self._save_best_cfg.metric}="
                        f"{value:.4f} recorded, not saved (base model already on disk); "
                        "later validations must beat it.",
                        flush=True,
                    )
                    return
                self._write_best_checkpoint(step=step, value=value, prev=prev)
            except Exception:  # noqa: BLE001 — never let this kill a training run
                logger.warning("save_best: skipped after an error", exc_info=True)

        def _write_best_checkpoint(self, *, step: int, value: float, prev) -> None:
            """Save current weights, then swap the result into the target dir.

            Reuses the trainer's OWN save by temporarily repointing
            ``default_local_dir`` at a staging dir — so the payload layout matches
            a regular ``global_step_N/`` checkpoint exactly and no FSDP/sharding
            logic is duplicated here.

            Staging sits BESIDE the target rather than under the experiment dir:
            with ``save_best_dir`` pointing at another disk, staging under the
            experiment tree would make the publish step a cross-device rename,
            which raises instead of moving.
            """
            best = Path(self._save_best_cfg.target_dir)
            root = best.parent
            staging = root / STAGING_DIRNAME

            root.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True, exist_ok=True)
            print(
                f"[save_best] new best {self._save_best_cfg.metric}={value:.4f} "
                f"(prev={prev if prev is None else f'{prev:.4f}'}) at step {step}; saving -> {best}",
                flush=True,
            )
            t0 = time.monotonic()
            called = self._run_save_into(staging, step)
            payload = self._staged_payload(staging, step=step)
            (payload / BEST_MANIFEST).write_text(
                json.dumps(
                    {
                        "step": step,
                        "metric": f"val/*/{self._save_best_cfg.metric}",
                        "value": value,
                        "prev_value": prev,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "save_call": called,
                        "source": f"global_step_{step}",
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            self._swap_into_place(payload, best, root)
            shutil.rmtree(staging, ignore_errors=True)
            print(
                f"[save_best] wrote {best} ({called}) in {time.monotonic() - t0:.1f}s",
                flush=True,
            )

        def _staged_payload(self, staging: Path, *, step: int) -> Path:
            """The directory to publish as the best checkpoint.

            The trainer writes ``<staging>/global_step_N/`` (possibly with an
            ``actor/`` layer inside, which we keep verbatim). Publishing that inner
            directory — rather than the staging root — keeps the result
            structurally identical to a normal checkpoint, so merge/eval tooling
            needs no special case. A save that wrote straight into the root is
            published as-is.

            An EMPTY staging dir means the ``default_local_dir`` redirect did not
            take — i.e. the trainer resolved its checkpoint path once at
            construction instead of reading the config per save. That is not just
            a failed best-save: the weights went into the REAL checkpoint series
            instead, adding an unscheduled ``global_step_N/`` on every new best.
            So this latches the feature off rather than repeating it each
            validation, and says exactly what to look at.
            """
            children = [p for p in staging.iterdir() if p.is_dir()]
            steps = [p for p in children if p.name.startswith("global_step_")]
            if len(steps) == 1:
                return steps[0]
            if len(children) == 1 and not steps:
                return children[0]
            if children or any(staging.iterdir()):
                return staging
            self._save_best_disabled = True
            ckpt_root = self._save_best_cfg.ckpt_root
            leaked = Path(ckpt_root) / f"global_step_{step}" if ckpt_root else None
            raise RuntimeError(
                f"save_best: the save wrote nothing into {staging} — the "
                "trainer.default_local_dir redirect did not take (the trainer "
                "likely caches its checkpoint path). save_best is now DISABLED for "
                "this run to avoid polluting the real checkpoint series"
                + (f" (check {leaked}, which this save probably created)."
                   if leaked is not None and leaked.exists() else ".")
            )

        @staticmethod
        def _swap_into_place(payload: Path, best: Path, root: Path) -> None:
            """Publish ``payload`` as ``best``, displacing any previous best.

            Two renames rather than one: ``os.rename``/``Path.rename`` will not
            overwrite a non-empty directory, so the incumbent is moved aside first.
            If the process dies between them the previous best survives as
            ``.best_trash_*`` and can be recovered by hand — strictly better than
            deleting it up front and crashing mid-copy with nothing left.
            """
            trash = None
            if best.exists():
                trash = root / f"{TRASH_PREFIX}{int(time.time())}"
                shutil.rmtree(trash, ignore_errors=True)
                best.rename(trash)
            try:
                payload.rename(best)
            except Exception:
                if trash is not None and not best.exists():
                    trash.rename(best)  # put the incumbent back
                raise
            if trash is not None:
                shutil.rmtree(trash, ignore_errors=True)

    # Install one override per matched validation entry point, each matching the
    # base's own sync/async spelling so the caller's `await` (or lack of it) keeps
    # working. A closure factory (not a loop body) so each wrapper binds its OWN
    # name — a plain loop would leave every wrapper pointing at the last one.
    def _install(name: str) -> None:
        original = getattr(base, name)
        # trainer_state is rllm's first positional arg to _validate_async; read it
        # opportunistically for the authoritative step, tolerating either
        # positional or keyword passing and any other signature entirely.
        def _state_of(args, kwargs):
            if "trainer_state" in kwargs:
                return kwargs["trainer_state"]
            return args[0] if args else None

        if inspect.iscoroutinefunction(original):
            async def wrapper(self, *args, **kwargs):
                metrics = await original(self, *args, **kwargs)
                self._consider_save_best(metrics, _state_of(args, kwargs))
                return metrics
        else:
            def wrapper(self, *args, **kwargs):  # type: ignore[misc]
                metrics = original(self, *args, **kwargs)
                self._consider_save_best(metrics, _state_of(args, kwargs))
                return metrics

        wrapper.__name__ = name
        wrapper.__qualname__ = f"SaveBest{base.__name__}.{name}"
        wrapper.__doc__ = (
            f"save_best wrapper around {base.__name__}.{name}: forwards the call "
            "verbatim, then saves when the returned metrics are a new best."
        )
        setattr(SaveBestTrainer, name, wrapper)

    for _name in validate_names:
        _install(_name)

    SaveBestTrainer.__name__ = f"SaveBest{base.__name__}"
    SaveBestTrainer.__qualname__ = SaveBestTrainer.__name__
    return SaveBestTrainer


def maybe_save_best(base, config):
    """Wrap ``base`` when save-best is on; otherwise hand back ``base`` itself.

    Returning the identity (not an inert subclass) when disabled is what makes
    ``save_best=0`` a true byte-level rollback of this feature.
    """
    cfg = parse_save_best_config(config)
    if not cfg.enabled:
        return base
    return make_save_best_trainer(base, cfg)
