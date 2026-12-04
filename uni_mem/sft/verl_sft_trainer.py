"""verl engine ``SFTTrainer`` subclass that trains on rllm's ``RLLMSFTDataset``.

Written against verl 0.7.1 (legacy stack) and re-probed unchanged on verl 0.8.0
(A800, 2026-07-31): ``SFTTrainer.__init__(self, config)``, the ``_build_dataset``
hook, and ``RLLMSFTDataset.__init__(parquet_files, tokenizer, config=None,
processor=None, max_samples=-1)`` all still match the calls below.

verl's ``SFTTrainer._build_dataset`` builds ``MultiTurnSFTDataset`` (via
``create_sft_dataset``). We override that one method to build rllm's
``RLLMSFTDataset`` instead, keeping everything else (engine, dataloader, checkpoint,
fit loop) native to verl 0.7.1. ``RLLMSFTDataset`` applies the ``cumulative``
tokenize-and-mask method (``data.rllm.tokenize_and_mask_method``): it renders each
message with rllm's ``ChatTemplateParser`` — the SAME parser used at RL/inference
time — and masks loss onto assistant tokens only, keeping SFT masking consistent
with rollout rendering.

This module imports verl at load time, so it is REMOTE-ONLY — ``train_sft.py``
imports it lazily inside ``main`` to stay importable on the (verl-less) dev box.

Caveat: ``RLLMSFTDataset`` overrides the ``_tokenize_and_mask`` hook of the verl
``MultiTurnSFTDataset`` base. If verl 0.7.1's base no longer routes ``__getitem__``
through that hook, the cumulative override silently does not fire and verl's own
assistant-only masking applies instead (still correct for our think-free,
tool-calls-as-text data — only the tokenization boundary differs). The
``RLLMSFTDataset.__init__`` log line ``Using cumulative tokenization and masking
method`` confirms construction, not that the hook is invoked; verify masking on the
first smoke run if exactness matters.
"""
from __future__ import annotations

from verl.trainer.sft_trainer import SFTTrainer  # type: ignore  # remote-only (verl 0.7.1)


class RLLMEngineSFTTrainer(SFTTrainer):
    """SFTTrainer that swaps verl's dataset for rllm's cumulative-masking dataset."""

    def _build_dataset(self) -> None:
        # Mirror verl 0.7.1 SFTTrainer._build_dataset: tokenizer/processor come from
        # the already-built HFModelConfig (self.model_config), NOT re-created here.
        from rllm.trainer.verl.sft_dataset import RLLMSFTDataset  # type: ignore  # remote-only

        config = self.config
        tokenizer = self.model_config.tokenizer
        processor = self.model_config.processor

        def _make(files, max_samples_key: str):
            return RLLMSFTDataset(
                parquet_files=files,
                tokenizer=tokenizer,
                config=config.data,
                processor=processor,
                max_samples=config.data.get(max_samples_key, -1),
            )

        self.train_dataset = _make(config.data.train_files, "train_max_samples")
        self.val_dataset = (
            _make(config.data.val_files, "val_max_samples")
            if config.data.val_files
            else None
        )
