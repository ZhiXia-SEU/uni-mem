"""Hydra entry for SFT training on verl 0.8's native engine ``SFTTrainer``.

We do NOT go through rllm's ``AgentSFTTrainer``. On rllm-main its signature is
``AgentSFTTrainer(spec: SFTSpec, backend="tinker")`` — it no longer accepts a
``config=`` DictConfig at all, so the old hand-off raises
``TypeError: unexpected keyword argument 'config'`` (A800, 2026-07-31). Instead
``main`` mirrors verl's own ``run_sft`` entry and constructs
``RLLMEngineSFTTrainer`` (a thin ``SFTTrainer`` subclass, ``sft/verl_sft_trainer.py``)
that swaps verl's ``MultiTurnSFTDataset`` for rllm's ``RLLMSFTDataset`` (cumulative
loss masking), so training stays consistent with the RL/inference ChatTemplateParser.

Probed on the A800 against the installed stack (verl 0.8.0 + rllm-main, 2026-07-31):
``verl.trainer.sft_trainer.SFTTrainer`` exists with ``__init__(self, config)`` and a
``_build_dataset`` hook; ``verl.utils.device.auto_set_device`` and
``verl.utils.distributed.{initialize,destroy}_global_process_group`` exist;
``RLLMSFTDataset.__init__(parquet_files, tokenizer, config=None, processor=None,
max_samples=-1)`` matches our call. verl 0.8 ships only the
``sft_trainer_engine`` config group (the older ``sft_trainer`` group is gone), which
is what ``configs/memory_sft_trainer.yaml`` inherits — hence engine schema keys:
``model.path`` (not ``partial_pretrain``), ``engine.*``, top-level ``n_gpus_per_node``.

Launch via the companion shell script::

    EVALS_PER_EPOCH=1 bash uni_mem/sft/train_sft.sh \\
        data.train_files=outputs/sft/sft_r02_train.parquet \\
        data.val_files=outputs/sft/sft_r02_val.parquet \\
        model.path=/path/to/Qwen3-4B-Instruct-2507 \\
        trainer.experiment_name=sft-4b-v2_2-YYYYMMDD-HHMM

save_freq/test_freq are derived at launch from ``EVALS_PER_EPOCH`` and the train
parquet row count (see ``compute_save_freq`` / ``_apply_dynamic_save_freq``).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import hydra
from omegaconf import DictConfig

from ..harness import manifest as harness_manifest

logger = logging.getLogger(__name__)

# Resolve the configs directory relative to this file so the script works from
# any working directory (torchrun changes cwd inconsistently).
_CONFIG_DIR = (Path(__file__).resolve().parents[2] / "configs").as_posix()


def _resolve_data_dir(train_files) -> Path:
    """Directory that carries ``harness.json`` beside the SFT parquet.

    ``generate_sft_data`` writes the manifest into ``args.output.parent`` — i.e.
    the parent of the parquet file. ``data.train_files`` is that parquet path
    (config sample: ``outputs/sft/sft_data.parquet``), or a list/ListConfig of
    shards (verl multi-file), or a bare directory. Take the first shard, then
    resolve a file path to its parent and a directory to itself.
    """
    first = train_files
    if not isinstance(train_files, (str, Path)):
        try:  # list / tuple / omegaconf ListConfig of shard paths
            first = train_files[0]
        except (TypeError, KeyError, IndexError):
            first = train_files
    p = Path(str(first))
    return p if p.is_dir() else p.parent


def copy_harness_manifest(train_files, dest_dir) -> Path | None:
    """Transfer ``harness.json`` from the SFT data dir into the checkpoint dir.

    Phase B of the harness-versioning refactor: the RL entry
    (``train_memory_agent``) hard-checks the harness binding from ``harness.json``
    beside the checkpoint it resumes from, but the manifest is written next to the
    SFT *data* (``generate_sft_data``). This carries it across so the
    data→checkpoint→RL chain can actually fire. Byte-identical pass-through.

    Returns the written path, or ``None`` when the data dir carries no manifest
    (warn + skip — mirrors the RL side's tolerance for pre-Phase-B data).
    """
    src = _resolve_data_dir(train_files) / harness_manifest.MANIFEST_FILENAME
    if not src.exists():
        logger.warning("no harness manifest beside SFT data %s; skipping copy", src.parent)
        return None
    dst_dir = Path(str(dest_dir))
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / harness_manifest.MANIFEST_FILENAME
    dst.write_bytes(src.read_bytes())
    logger.info("copied harness manifest %s -> %s", src, dst)
    return dst


def compute_save_freq(n_rows: int, train_batch_size: int, evals_per_epoch: int) -> int:
    """Checkpoint/eval cadence (in optimizer steps) for ``evals_per_epoch`` evals per epoch.

    ``steps_per_epoch = n_rows // train_batch_size`` (FLOOR): verl's SFT dataloader
    uses ``DistributedSampler(drop_last=True)``, so a partial final global batch is
    dropped and ``len(dataloader) == floor(n_rows / global_batch_size)`` — matching
    ``train_batch_size`` here (the engine schema's ``data.train_batch_size`` is the
    GLOBAL batch size). save_freq is that divided by the evals wanted per epoch. The
    ``max(1, ...)`` floors it at 1 so that when ``evals_per_epoch`` exceeds
    ``steps_per_epoch`` we degrade to "save every step" (capped by the step total).
    ``evals_per_epoch <= 0`` is treated as 1.
    """
    steps_per_epoch = max(1, int(n_rows) // max(1, int(train_batch_size)))
    evals = max(1, int(evals_per_epoch))
    return max(1, steps_per_epoch // evals)


def _parquet_num_rows(train_files) -> int:
    """Row count of the (first) train parquet WITHOUT loading it into memory.

    Reads only the file's footer metadata via pyarrow. ``train_files`` may be a
    path, a list/ListConfig of shards (sum all), or a directory (sum *.parquet).
    Returns 0 if nothing readable — caller then leaves the YAML save_freq as-is.
    """
    import pyarrow.parquet as pq  # lazy: only needed on the training host

    def _paths(tf):
        if isinstance(tf, (str, Path)):
            p = Path(str(tf))
            if p.is_dir():
                return sorted(p.glob("*.parquet"))
            return [p]
        try:
            out: list[Path] = []
            for item in tf:  # list / tuple / omegaconf ListConfig
                out.extend(_paths(item))
            return out
        except TypeError:
            return [Path(str(tf))]

    total = 0
    for path in _paths(train_files):
        try:
            total += pq.ParquetFile(str(path)).metadata.num_rows
        except (OSError, ValueError) as e:  # missing / empty-marker / not-parquet
            logger.warning("could not read row count from %s: %s", path, e)
    return total


def _apply_dynamic_save_freq(cfg: DictConfig) -> None:
    """Set ``cfg.trainer.save_freq`` (and ``test_freq``) from EVALS_PER_EPOCH.

    ``EVALS_PER_EPOCH`` (env var, default 1) = how many checkpoint+eval points per
    epoch. Resolved to steps via ``compute_save_freq`` over the train parquet's row
    count and ``cfg.data.train_batch_size``. test_freq is set equal so val-loss lands
    at the same points as each checkpoint. A row count of 0 (unreadable) leaves the
    YAML defaults untouched. All ranks compute the same value (deterministic).

    This is what makes ``sweep_ckpt_select.sh`` viable: the sweep needs SEVERAL
    checkpoints per epoch to pick from, and the YAML's static save_freq can't know
    the row count of whichever parquet the run was pointed at.
    """
    evals_per_epoch = int(os.environ.get("EVALS_PER_EPOCH", "1") or "1")
    n_rows = _parquet_num_rows(cfg.data.train_files)
    if n_rows <= 0:
        logger.warning(
            "dynamic save_freq skipped: could not determine train row count; "
            "keeping YAML save_freq=%s test_freq=%s",
            cfg.trainer.get("save_freq"), cfg.trainer.get("test_freq"),
        )
        return
    batch = int(cfg.data.train_batch_size)
    steps_per_epoch = max(1, n_rows // max(1, batch))
    save_freq = compute_save_freq(n_rows, batch, evals_per_epoch)
    cfg.trainer.save_freq = save_freq
    cfg.trainer.test_freq = save_freq
    logger.info(
        "dynamic save_freq: n_rows=%d train_batch_size=%d steps_per_epoch=%d "
        "evals_per_epoch=%d -> save_freq=test_freq=%d",
        n_rows, batch, steps_per_epoch, evals_per_epoch, save_freq,
    )


@hydra.main(config_path=_CONFIG_DIR, config_name="memory_sft_trainer", version_base=None)
def main(cfg: DictConfig) -> None:
    # Drive verl 0.8's NATIVE engine SFTTrainer directly — see module docstring for
    # why rllm's AgentSFTTrainer is not an option on rllm-main. verl imports are lazy
    # (remote-only); the module stays importable on the verl-less dev box.
    from verl.utils.device import auto_set_device  # type: ignore  # remote-only
    from verl.utils.distributed import (  # type: ignore  # remote-only
        destroy_global_process_group,
        initialize_global_process_group,
    )

    from .verl_sft_trainer import RLLMEngineSFTTrainer  # lazy: imports verl at module load

    # Derive save_freq (and matching test_freq) from EVALS_PER_EPOCH so the user
    # controls checkpoint cadence in epoch units, independent of dataset size.
    _apply_dynamic_save_freq(cfg)

    # Mirror verl's own main(): set trainer.device, init the process
    # group, train, then tear down. auto_set_device populates cfg.trainer.device.
    auto_set_device(cfg)
    initialize_global_process_group()
    trainer = RLLMEngineSFTTrainer(config=cfg)
    trainer.fit()

    # Phase B: bind the freshly-written checkpoint to the harness that produced
    # its data. Only rank 0 writes (the file is identical across ranks and
    # ``default_local_dir`` exists once training has saved); done before teardown
    # so ``trainer.rank`` is still authoritative. NOTE: this lands at
    # ``default_local_dir``; if RL's ``model.path`` points at a nested
    # ``global_step_N`` subdir, the hard check still warn-skips — see
    # docs/refactor_harness_versioning Phase B caveat.
    if getattr(trainer, "rank", 0) == 0:
        copy_harness_manifest(cfg.data.train_files, cfg.trainer.default_local_dir)

    destroy_global_process_group()


if __name__ == "__main__":  # pragma: no cover
    main()
