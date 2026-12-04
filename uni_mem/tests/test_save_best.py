"""Tests for ``save_best`` — best-validation-metric checkpoint selection.

Everything except ``make_save_best_trainer`` is pure (no rllm/verl), so the
comparison logic, metric extraction, config parsing and the disabled-path
identity are all covered locally. The mixin itself is exercised against a fake
base trainer that stands in for ``UnifiedTrainer`` (stub validate + save), which
pins the parts that would otherwise only be observable on the A800: that a new
best triggers exactly one save, that step 0 does not, and that a save failure is
swallowed rather than killing the run.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from uni_mem.trainer.save_best import (
    BEST_MANIFEST,
    SaveBestConfig,
    extract_best_metric,
    is_new_best,
    make_save_best_trainer,
    maybe_save_best,
    parse_save_best_config,
)


# ------------------------------------------------------------ metric extraction


def test_extract_reads_the_namespaced_validation_key():
    metrics = {"val/locomo/avg_A_strict": 0.42, "batch/avg_A_strict": 0.99}
    # batch/* is the TRAINING channel — selecting on it would pick checkpoints by
    # train score, which is exactly the thing validation exists to avoid.
    assert extract_best_metric(metrics) == pytest.approx(0.42)


def test_extract_averages_across_data_sources():
    metrics = {"val/locomo/avg_A_strict": 0.4, "val/longmemeval/avg_A_strict": 0.6}
    assert extract_best_metric(metrics) == pytest.approx(0.5)


def test_extract_accepts_the_unnamespaced_form():
    assert extract_best_metric({"val/avg_A_strict": 0.3}) == pytest.approx(0.3)


def test_extract_returns_none_when_unmeasured():
    assert extract_best_metric({}) is None
    assert extract_best_metric({"val/locomo/avg_f1": 0.9}) is None      # other metric
    assert extract_best_metric({"avg_A_strict": 0.9}) is None           # not a val key
    assert extract_best_metric(None) is None
    assert extract_best_metric("nope") is None


def test_extract_skips_non_finite_and_unparseable_values():
    assert extract_best_metric({"val/a/avg_A_strict": float("nan")}) is None
    assert extract_best_metric({"val/a/avg_A_strict": "x"}) is None
    # A bad source must not poison a good one.
    assert extract_best_metric(
        {"val/a/avg_A_strict": "x", "val/b/avg_A_strict": 0.8}
    ) == pytest.approx(0.8)


def test_extract_honors_a_custom_metric_name():
    metrics = {"val/locomo/avg_A": 0.7, "val/locomo/avg_A_strict": 0.5}
    assert extract_best_metric(metrics, "avg_A") == pytest.approx(0.7)


# --------------------------------------------------------------- new-best rule


def test_is_new_best_requires_strict_improvement():
    assert is_new_best(0.5, None) is True       # first measured value
    assert is_new_best(0.6, 0.5) is True
    assert is_new_best(0.5, 0.5) is False       # a plateau must not re-save
    assert is_new_best(0.4, 0.5) is False


def test_unmeasured_never_wins_and_never_clobbers():
    assert is_new_best(None, 0.5) is False
    assert is_new_best(None, None) is False
    assert is_new_best(float("nan"), 0.5) is False


# ------------------------------------------------------------- config parsing


def _cfg(**checkpoint):
    return OmegaConf.create({
        "rllm": {"checkpoint": checkpoint} if checkpoint else {},
        "trainer": {"default_local_dir": "outputs/grpo_unified/exp"},
    })


def test_config_defaults_to_enabled():
    cfg = parse_save_best_config(_cfg())
    assert cfg.enabled is True
    assert cfg.metric == "avg_A_strict"
    assert Path(cfg.target_dir) == Path("outputs/grpo_unified/exp") / "best"
    assert cfg.ckpt_root == "outputs/grpo_unified/exp"


@pytest.mark.parametrize("raw", [0, "0", False, "false", "no", "off"])
def test_config_off_switch_parses(raw):
    """The shell spells it SAVE_BEST=0, which reaches hydra as the STRING "0" —
    and bool("0") is True, so a naive cast would invert the switch."""
    assert parse_save_best_config(_cfg(save_best=raw)).enabled is False


@pytest.mark.parametrize("raw", [1, "1", True, "true", "yes", "on"])
def test_config_on_switch_parses(raw):
    assert parse_save_best_config(_cfg(save_best=raw)).enabled is True


def test_explicit_dir_overrides_the_experiment_tree(tmp_path):
    """save_best_dir is the whole point of the knob: park the best anywhere,
    including another disk, rather than under the experiment dir."""
    target = tmp_path / "somewhere" / "else"
    cfg = parse_save_best_config(_cfg(save_best_dir=str(target)))
    assert Path(cfg.target_dir) == target
    # The real checkpoint root is still recorded — it is what a failed redirect
    # would have leaked into.
    assert cfg.ckpt_root == "outputs/grpo_unified/exp"


def test_explicit_dir_works_without_a_checkpoint_root():
    """An explicit destination is sufficient on its own."""
    cfg = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True, "save_best_dir": "/cache/ckpt/best"}},
        "trainer": {},
    })
    parsed = parse_save_best_config(cfg)
    assert parsed.enabled is True
    assert Path(parsed.target_dir) == Path("/cache/ckpt/best")


def test_blank_dir_falls_back_and_whitespace_is_ignored():
    cfg = parse_save_best_config(_cfg(save_best_dir="   "))
    assert Path(cfg.target_dir) == Path("outputs/grpo_unified/exp") / "best"


def test_config_disables_itself_with_neither_dir():
    cfg = OmegaConf.create({"rllm": {"checkpoint": {"save_best": True}}, "trainer": {}})
    assert parse_save_best_config(cfg).enabled is False


def test_config_custom_metric():
    assert parse_save_best_config(_cfg(save_best_metric="avg_A")).metric == "avg_A"


# ----------------------------------------------------- disabled path = identity


class _Base:
    def __init__(self, **kwargs):
        self.config = kwargs.get("config")

    def _validate(self):
        return {}

    def _save_checkpoint(self):
        pass


def test_disabled_returns_the_base_class_itself():
    """ROLLBACK RED LINE: off must mean the stock class, not an inert subclass."""
    assert maybe_save_best(_Base, _cfg(save_best=False)) is _Base


def test_enabled_returns_a_wrapper():
    wrapped = maybe_save_best(_Base, _cfg(save_best=True))
    assert wrapped is not _Base
    assert issubclass(wrapped, _Base)


def test_missing_methods_fail_loudly_with_the_listing():
    """A renamed upstream method must surface at construction, naming itself —
    the alternative is a wrapper that silently never fires."""
    class _NoHooks:
        def some_other_method(self):
            pass

    with pytest.raises(AttributeError, match="save_best.*some_other_method"):
        make_save_best_trainer(_NoHooks, SaveBestConfig(enabled=True))


# ------------------------------------------------------------- mixin behaviour


class FakeTrainer:
    """Stands in for UnifiedTrainer: records saves, writes a checkpoint-ish dir."""

    def __init__(self, *, config, verdicts):
        self.config = config
        self._verdicts = list(verdicts)
        self.global_steps = 0
        self.saves: list[tuple[int, str]] = []

    def _validate(self):
        return self._verdicts.pop(0)

    def _save_checkpoint(self):
        root = Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}"
        root.mkdir(parents=True, exist_ok=True)
        (root / "weights.bin").write_text(f"step{self.global_steps}", encoding="utf-8")
        self.saves.append((self.global_steps, str(root)))


def _drive(tmp_path, verdicts, steps):
    """Run one validation per (verdict, step) pair; return the trainer."""
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    cls = maybe_save_best(FakeTrainer, config)
    trainer = cls(config=config, verdicts=verdicts)
    for step in steps:
        trainer.global_steps = step
        trainer._validate()
    return trainer


def _v(value):
    return {"val/locomo/avg_A_strict": value}


def test_saves_on_a_new_best(tmp_path):
    t = _drive(tmp_path, [_v(0.3), _v(0.5)], [5, 10])
    assert len(t.saves) == 2
    best = tmp_path / "best"
    assert (best / "weights.bin").read_text(encoding="utf-8") == "step10"
    manifest = json.loads((best / BEST_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["step"] == 10
    assert manifest["value"] == pytest.approx(0.5)
    assert manifest["prev_value"] == pytest.approx(0.3)


def test_does_not_save_without_improvement(tmp_path):
    t = _drive(tmp_path, [_v(0.5), _v(0.4), _v(0.5)], [5, 10, 15])
    # Only the first validation is a new best; the plateau at 15 must not re-save.
    assert [s[0] for s in t.saves] == [5]
    assert json.loads((tmp_path / "best" / BEST_MANIFEST).read_text(encoding="utf-8"))["step"] == 5


def test_best_dir_is_replaced_not_accumulated(tmp_path):
    _drive(tmp_path, [_v(0.1), _v(0.2), _v(0.3)], [5, 10, 15])
    assert (tmp_path / "best" / "weights.bin").read_text(encoding="utf-8") == "step15"
    # One best dir, no staging/trash residue.
    leftovers = sorted(p.name for p in tmp_path.iterdir() if p.is_dir())
    assert leftovers == ["best"]


def test_step_zero_records_the_baseline_without_saving(tmp_path):
    """val_before_train scores the BASE model, whose weights are already on disk.

    0.6 at step 0 is the first value and so a "new best", but it must only set
    the bar; 0.5 at step 5 then loses to that bar, and only 0.7 at step 10 saves.
    """
    t = _drive(tmp_path, [_v(0.6), _v(0.5), _v(0.7)], [0, 5, 10])
    assert [s[0] for s in t.saves] == [10]
    manifest = json.loads((tmp_path / "best" / BEST_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["step"] == 10
    assert manifest["prev_value"] == pytest.approx(0.6)   # the step-0 baseline


def test_unmeasured_validation_is_a_no_op(tmp_path):
    t = _drive(tmp_path, [_v(0.5), {}, {"val/locomo/avg_f1": 0.9}], [5, 10, 15])
    assert [s[0] for s in t.saves] == [5]        # neither later run touched the best
    assert json.loads((tmp_path / "best" / BEST_MANIFEST).read_text(encoding="utf-8"))["value"] == 0.5


def test_save_failure_is_swallowed_and_training_continues(tmp_path):
    """A checkpoint IO fault must not take down an otherwise healthy run."""
    class Exploding(FakeTrainer):
        def _save_checkpoint(self):
            raise OSError("disk full")

    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    trainer = maybe_save_best(Exploding, config)(config=config, verdicts=[_v(0.5), _v(0.6)])
    trainer.global_steps = 5
    assert trainer._validate() == _v(0.5)     # returns normally, no raise
    trainer.global_steps = 10
    assert trainer._validate() == _v(0.6)
    assert not (tmp_path / "best").exists()


def test_default_local_dir_is_restored_after_a_save(tmp_path):
    """The redirect is temporary — a leaked staging path would send every
    subsequent save_freq checkpoint into .best_staging/."""
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    trainer = maybe_save_best(FakeTrainer, config)(config=config, verdicts=[_v(0.5)])
    trainer.global_steps = 5
    trainer._validate()
    assert config.trainer.default_local_dir == str(tmp_path)


def test_validation_return_value_passes_through(tmp_path):
    """The wrapper must stay transparent: the trainer's own logging consumes
    whatever validate() returns, so the metrics dict has to come back intact."""
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    metrics = {"val/locomo/avg_A_strict": 0.5, "val/locomo/avg_f1": 0.3}
    trainer = maybe_save_best(FakeTrainer, config)(config=config, verdicts=[metrics])
    trainer.global_steps = 5
    assert trainer._validate() == metrics


def test_async_validation_is_wrapped_as_async(tmp_path):
    """rllm's unified path is async throughout (fit_async / _train_batch_async),
    so the validation hook is most likely a coroutine. The wrapper must match the
    base's signature — wrapping an async method with a sync one would hand the
    caller a coroutine it never awaits, and the save would never run."""
    import asyncio

    class AsyncTrainer(FakeTrainer):
        async def _validate(self):
            return self._verdicts.pop(0)

    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    trainer = maybe_save_best(AsyncTrainer, config)(config=config, verdicts=[_v(0.5)])
    trainer.global_steps = 5
    assert asyncio.iscoroutinefunction(type(trainer)._validate)
    assert asyncio.run(trainer._validate()) == _v(0.5)
    assert [s[0] for s in trainer.saves] == [5]
    assert (tmp_path / "best" / "weights.bin").exists()


def test_save_writing_straight_into_the_root_is_published_as_is(tmp_path):
    """Not every backend nests the payload under global_step_N/. When the save
    writes flat into the redirected dir, that content is what becomes best/."""
    class FlatTrainer(FakeTrainer):
        def _save_checkpoint(self):
            root = Path(self.config.trainer.default_local_dir)
            root.mkdir(parents=True, exist_ok=True)
            (root / "weights.bin").write_text("flat", encoding="utf-8")
            self.saves.append((self.global_steps, str(root)))

    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    trainer = maybe_save_best(FlatTrainer, config)(config=config, verdicts=[_v(0.5)])
    trainer.global_steps = 5
    trainer._validate()
    assert (tmp_path / "best" / "weights.bin").read_text(encoding="utf-8") == "flat"
    assert (tmp_path / "best" / BEST_MANIFEST).exists()


def test_custom_dir_is_honored(tmp_path):
    """The directory knob end to end: weights land exactly where asked, and
    nothing is written under the experiment tree."""
    exp = tmp_path / "exp"
    target = tmp_path / "elsewhere" / "my_best"
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True, "save_best_dir": str(target)}},
        "trainer": {"default_local_dir": str(exp)},
    })
    trainer = maybe_save_best(FakeTrainer, config)(config=config, verdicts=[_v(0.5)])
    trainer.global_steps = 5
    trainer._validate()
    assert (target / "weights.bin").read_text(encoding="utf-8") == "step5"
    assert (target / BEST_MANIFEST).exists()
    assert not (exp / "best").exists()
    # Staging lands beside the target (same filesystem, so the publish rename
    # works across disks) and is cleaned up.
    assert not (target.parent / ".best_staging").exists()


def test_custom_dir_is_replaced_on_each_new_best(tmp_path):
    target = tmp_path / "out" / "best"
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True, "save_best_dir": str(target)}},
        "trainer": {"default_local_dir": str(tmp_path / "exp")},
    })
    trainer = maybe_save_best(FakeTrainer, config)(
        config=config, verdicts=[_v(0.1), _v(0.2), _v(0.3)]
    )
    for step in (5, 10, 15):
        trainer.global_steps = step
        trainer._validate()
    assert (target / "weights.bin").read_text(encoding="utf-8") == "step15"
    assert sorted(p.name for p in target.parent.iterdir()) == ["best"]


def test_custom_dir_parents_are_created(tmp_path):
    target = tmp_path / "a" / "b" / "c" / "best"
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True, "save_best_dir": str(target)}},
        "trainer": {"default_local_dir": str(tmp_path / "exp")},
    })
    trainer = maybe_save_best(FakeTrainer, config)(config=config, verdicts=[_v(0.5)])
    trainer.global_steps = 5
    trainer._validate()
    assert (target / "weights.bin").exists()


def test_failed_redirect_latches_the_feature_off(tmp_path):
    """If the trainer caches its checkpoint path instead of reading the config
    per save, the redirect silently fails and the weights land in the REAL
    checkpoint series — an unscheduled global_step_N/ on every new best. One
    such save must disable the feature rather than repeat every validation."""
    class IgnoresRedirect(FakeTrainer):
        def __init__(self, *, config, verdicts):
            super().__init__(config=config, verdicts=verdicts)
            self._pinned = Path(config.trainer.default_local_dir)   # resolved once

        def _save_checkpoint(self):
            out = self._pinned / f"global_step_{self.global_steps}"
            out.mkdir(parents=True, exist_ok=True)
            (out / "weights.bin").write_text("leaked", encoding="utf-8")
            self.saves.append((self.global_steps, str(out)))

    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    trainer = maybe_save_best(IgnoresRedirect, config)(
        config=config, verdicts=[_v(0.5), _v(0.6), _v(0.7)]
    )
    for step in (5, 10, 15):
        trainer.global_steps = step
        trainer._validate()          # fail-soft: no raise escapes

    assert trainer._save_best_disabled is True
    # Exactly one leaked save, not one per validation.
    assert [s[0] for s in trainer.saves] == [5]
    assert not (tmp_path / "best").exists()


# ----------------------------------------- runtime resolution of the save entry
# Introspection on the training box (2026-09-18) showed UnifiedTrainer carries NO
# save method — it lives on the backend. So the save entry point is resolved at
# runtime, against the trainer first and then its backend attribute.


class _NoSaveTrainer:
    """A trainer with validation but no save method of its own — the real shape."""

    def __init__(self, *, config, verdicts, backend=None):
        self.config = config
        self._verdicts = list(verdicts)
        self.global_steps = 0
        self.backend = backend

    def _validate(self):
        return self._verdicts.pop(0)


class _SavingBackend:
    def __init__(self):
        self.calls = 0
        self.config = None

    def save_checkpoint(self):
        self.calls += 1
        root = Path(self.config.trainer.default_local_dir) / "global_step_7"
        root.mkdir(parents=True, exist_ok=True)
        (root / "weights.bin").write_text("from-backend", encoding="utf-8")


def test_save_entry_is_found_on_the_backend(tmp_path):
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    backend = _SavingBackend()
    backend.config = config
    trainer = maybe_save_best(_NoSaveTrainer, config)(
        config=config, verdicts=[_v(0.5)], backend=backend
    )
    trainer.global_steps = 7
    trainer._validate()
    assert backend.calls == 1
    assert (tmp_path / "best" / "weights.bin").read_text(encoding="utf-8") == "from-backend"


def test_no_save_entry_anywhere_latches_off_without_raising(tmp_path):
    """Missing save entry must not kill the run — it disables itself and says so
    once, rather than warning on every validation."""
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    trainer = maybe_save_best(_NoSaveTrainer, config)(
        config=config, verdicts=[_v(0.5), _v(0.6)], backend=None
    )
    trainer.global_steps = 5
    assert trainer._validate() == _v(0.5)     # returns normally
    assert trainer._save_best_disabled is True
    trainer.global_steps = 10
    assert trainer._validate() == _v(0.6)
    assert not (tmp_path / "best").exists()


def test_validation_hook_is_installed_even_without_a_save_entry(tmp_path):
    """Class construction must not depend on the save entry existing — resolving
    it is deferred to the first new best."""
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    cls = maybe_save_best(_NoSaveTrainer, config)   # must not raise
    assert cls is not _NoSaveTrainer


def test_backend_with_its_own_config_is_also_redirected(tmp_path):
    """The save runs on the backend, so if the backend holds its OWN config
    object, redirecting only the trainer's would leave it writing to the real
    checkpoint dir. Both must be repointed, and both restored afterwards."""
    trainer_cfg = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path / "exp")},
    })
    backend_cfg = OmegaConf.create({
        "trainer": {"default_local_dir": str(tmp_path / "exp")},
    })

    class OwnConfigBackend:
        def __init__(self, config):
            self.config = config

        def save_checkpoint(self):
            root = Path(self.config.trainer.default_local_dir) / "global_step_3"
            root.mkdir(parents=True, exist_ok=True)
            (root / "weights.bin").write_text("backend-own-config", encoding="utf-8")

    backend = OwnConfigBackend(backend_cfg)
    trainer = maybe_save_best(_NoSaveTrainer, trainer_cfg)(
        config=trainer_cfg, verdicts=[_v(0.5)], backend=backend
    )
    trainer.global_steps = 3
    trainer._validate()

    best = tmp_path / "exp" / "best"
    assert (best / "weights.bin").read_text(encoding="utf-8") == "backend-own-config"
    # Both configs restored — a leaked staging path would send every later
    # save_freq checkpoint into .best_staging/.
    assert trainer_cfg.trainer.default_local_dir == str(tmp_path / "exp")
    assert backend_cfg.trainer.default_local_dir == str(tmp_path / "exp")


def test_shared_config_is_redirected_once_and_restored(tmp_path):
    """The normal case: trainer and backend share one config object. The dedup
    must not turn that into a double patch/restore that loses the original."""
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    backend = _SavingBackend()
    backend.config = config          # same object as the trainer's
    trainer = maybe_save_best(_NoSaveTrainer, config)(
        config=config, verdicts=[_v(0.5)], backend=backend
    )
    trainer.global_steps = 7
    trainer._validate()
    assert (tmp_path / "best" / "weights.bin").read_text(encoding="utf-8") == "from-backend"
    assert config.trainer.default_local_dir == str(tmp_path)


# ------------------------------------- the real route: rllm's free save_checkpoint
# Introspection on the 910B (2026-09-18) settled where the save actually lives:
#   rllm.trainer.verl.utils.save_checkpoint(config, global_steps, actor_rollout_wg)
# — a MODULE-LEVEL function. Neither UnifiedTrainer nor VerlBackend has a save
# method. Its signature takes path+step as parameters, so this module calls it
# directly with our own destination rather than mutating the trainer's config.
# These tests stand in for it by injecting a fake `rllm.trainer.verl.utils`
# into sys.modules, which is exactly the module the real code imports from.


@pytest.fixture
def fake_rllm_utils(monkeypatch):
    """Install a fake ``rllm.trainer.verl.utils.save_checkpoint`` and record calls."""
    import sys
    import types

    calls: list[dict] = []
    pkg_rllm = types.ModuleType("rllm")
    pkg_trainer = types.ModuleType("rllm.trainer")
    pkg_verl = types.ModuleType("rllm.trainer.verl")
    mod_utils = types.ModuleType("rllm.trainer.verl.utils")

    def save_checkpoint(config, global_steps, actor_rollout_wg, train_dataloader=None):
        calls.append({
            "local_dir": str(config.trainer.default_local_dir),
            "step": global_steps,
            "wg": actor_rollout_wg,
            "dataloader": train_dataloader,
            "max_keep": config.trainer.get("max_actor_ckpt_to_keep", None),
            "hdfs": config.trainer.get("default_hdfs_dir", None),
        })
        root = Path(config.trainer.default_local_dir) / f"global_step_{global_steps}"
        (root / "actor").mkdir(parents=True, exist_ok=True)
        (root / "actor" / "weights.bin").write_text(f"step{global_steps}", encoding="utf-8")
        # save_checkpoint writes this next to local_dir and resume reads it.
        (Path(config.trainer.default_local_dir) / "latest_checkpointed_iteration.txt").write_text(
            str(global_steps), encoding="utf-8"
        )

    mod_utils.save_checkpoint = save_checkpoint
    for name, mod in (
        ("rllm", pkg_rllm),
        ("rllm.trainer", pkg_trainer),
        ("rllm.trainer.verl", pkg_verl),
        ("rllm.trainer.verl.utils", mod_utils),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


class _WithWorkerGroup:
    """Trainer shape closest to the real one: a worker group, no save method."""

    def __init__(self, *, config, verdicts, actor_rollout_wg=None, backend=None, **kwargs):
        self.config = config
        self._verdicts = list(verdicts)
        self.global_steps = 0
        self.actor_rollout_wg = actor_rollout_wg
        self.backend = backend

    def _validate(self):
        return self._verdicts.pop(0)


def test_free_save_function_is_called_with_our_own_destination(tmp_path, fake_rllm_utils):
    """The direct route hands rllm's own save our staging path and the REAL step
    number — so nothing on the live trainer is mutated and best/ records the true
    step, not wherever default_local_dir happened to point."""
    exp = tmp_path / "exp"
    target = tmp_path / "best_here"
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True, "save_best_dir": str(target)}},
        "trainer": {"default_local_dir": str(exp)},
    })
    wg = object()
    trainer = maybe_save_best(_WithWorkerGroup, config)(
        config=config, verdicts=[_v(0.5)], actor_rollout_wg=wg
    )
    trainer.global_steps = 35
    trainer._validate()

    assert len(fake_rllm_utils) == 1
    call = fake_rllm_utils[0]
    assert call["step"] == 35
    assert call["wg"] is wg
    # Written into the staging dir that lives beside the target...
    assert Path(call["local_dir"]).name == ".best_staging"
    assert Path(call["local_dir"]).parent == target.parent
    # ...and published as the target, keeping the real step in the layout.
    assert (target / "actor" / "weights.bin").read_text(encoding="utf-8") == "step35"
    manifest = json.loads((target / BEST_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["step"] == 35
    assert "save_checkpoint" in manifest["save_call"]
    # The run's real checkpoint root is untouched.
    assert config.trainer.default_local_dir == str(exp)
    assert not (exp / "global_step_35").exists()


def test_best_save_never_moves_the_resume_pointer(tmp_path, fake_rllm_utils):
    """save_checkpoint writes latest_checkpointed_iteration.txt next to its
    local_dir, and resume reads it to find the newest checkpoint. Because we pass
    a config COPY pointed at staging, that file lands in staging and is discarded
    with it — a best-save must never redirect the resume pointer."""
    exp = tmp_path / "exp"
    exp.mkdir()
    (exp / "latest_checkpointed_iteration.txt").write_text("100", encoding="utf-8")
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(exp)},
    })
    trainer = maybe_save_best(_WithWorkerGroup, config)(
        config=config, verdicts=[_v(0.5)], actor_rollout_wg=object()
    )
    trainer.global_steps = 35
    trainer._validate()
    assert (exp / "latest_checkpointed_iteration.txt").read_text(encoding="utf-8") == "100"
    assert not (exp / ".best_staging").exists()


def test_best_payload_carries_weights_only(tmp_path, fake_rllm_utils):
    """train_dataloader is deliberately not forwarded: best/ is an eval artifact,
    not a resume point, and data.pt is large."""
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path), "max_actor_ckpt_to_keep": 5},
    })
    trainer = maybe_save_best(_WithWorkerGroup, config)(
        config=config, verdicts=[_v(0.5)], actor_rollout_wg=object()
    )
    trainer.global_steps = 12
    trainer._validate()
    call = fake_rllm_utils[0]
    assert call["dataloader"] is None
    # Retention is capped to 1 inside staging (the target is replaced wholesale),
    # and any hdfs mirror is suppressed so nothing leaves the box.
    assert call["max_keep"] == 1
    assert call["hdfs"] is None
    # The live config's own retention setting is untouched.
    assert config.trainer.max_actor_ckpt_to_keep == 5


def test_free_save_function_wins_over_a_save_method(tmp_path, fake_rllm_utils, monkeypatch):
    """The direct route is preferred when both exist — a method would need the
    config mutated and restored, which is strictly more to go wrong."""
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })

    class Both(FakeTrainer):
        actor_rollout_wg = object()

        def _save_checkpoint(self):
            raise AssertionError("the method route must not be used when the "
                                 "free function is available")

    trainer = maybe_save_best(Both, config)(config=config, verdicts=[_v(0.5)])
    trainer.global_steps = 5
    trainer._validate()
    assert len(fake_rllm_utils) == 1
    assert (tmp_path / "best" / "actor" / "weights.bin").exists()


def test_falls_back_to_a_save_method_when_the_free_function_is_gone(tmp_path, monkeypatch):
    """If upstream relocates save_checkpoint out of that module, the method
    fallback keeps working rather than latching the feature off."""
    import sys
    import types

    empty = types.ModuleType("rllm.trainer.verl.utils")   # no save_checkpoint
    monkeypatch.setitem(sys.modules, "rllm.trainer.verl.utils", empty)
    monkeypatch.setitem(sys.modules, "rllm", types.ModuleType("rllm"))
    monkeypatch.setitem(sys.modules, "rllm.trainer", types.ModuleType("rllm.trainer"))
    monkeypatch.setitem(sys.modules, "rllm.trainer.verl", types.ModuleType("rllm.trainer.verl"))

    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    trainer = maybe_save_best(FakeTrainer, config)(config=config, verdicts=[_v(0.5)])
    trainer.global_steps = 5
    trainer._validate()
    assert (tmp_path / "best" / "weights.bin").read_text(encoding="utf-8") == "step5"
    assert config.trainer.default_local_dir == str(tmp_path)


def test_worker_group_on_the_backend_is_found(tmp_path, fake_rllm_utils):
    """The worker group may hang off the backend rather than the trainer."""
    class Backend:
        def __init__(self):
            self.actor_rollout_wg = "backend-wg"

    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    trainer = maybe_save_best(_WithWorkerGroup, config)(
        config=config, verdicts=[_v(0.5)], backend=Backend()
    )
    trainer.global_steps = 9
    trainer._validate()
    assert fake_rllm_utils[0]["wg"] == "backend-wg"
    assert (tmp_path / "best" / "actor" / "weights.bin").read_text(encoding="utf-8") == "step9"


def test_a_none_worker_group_is_skipped_not_accepted(tmp_path, fake_rllm_utils):
    """VerlBackend.__init__ sets self.actor_rollout_wg = None and fills it in
    later. Treating a found-but-None slot as found would hand save_checkpoint a
    None and fail the save while reporting success."""
    class Backend:
        def __init__(self):
            self.actor_rollout_wg = "live-backend-wg"

    class TrainerWithEmptySlot(_WithWorkerGroup):
        def __init__(self, *, config, verdicts, backend=None, **kwargs):
            super().__init__(config=config, verdicts=verdicts, backend=backend, **kwargs)
            self.actor_rollout_wg = None      # the unassigned trainer-side slot

    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    trainer = maybe_save_best(TrainerWithEmptySlot, config)(
        config=config, verdicts=[_v(0.5)], backend=Backend()
    )
    trainer.global_steps = 4
    trainer._validate()
    # The live backend group was used, not the trainer's None.
    assert fake_rllm_utils[0]["wg"] == "live-backend-wg"


def test_all_worker_group_slots_none_latches_off(tmp_path, fake_rllm_utils):
    """No live group anywhere → disable rather than call save with None."""
    config = OmegaConf.create({
        "rllm": {"checkpoint": {"save_best": True}},
        "trainer": {"default_local_dir": str(tmp_path)},
    })
    trainer = maybe_save_best(_WithWorkerGroup, config)(
        config=config, verdicts=[_v(0.5), _v(0.6)], actor_rollout_wg=None
    )
    trainer.global_steps = 5
    trainer._validate()
    assert trainer._save_best_disabled is True
    assert fake_rllm_utils == []
