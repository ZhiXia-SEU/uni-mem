"""Store/task-field protocol constants shared by the workflow and the backend.

A deliberately side-effect-free leaf module: ``trainer/backend_ext.py`` needs
``STORE_GLOBAL_STEP_KEY`` (the writer side of the R-5 global_step plumb) without
importing ``memory_workflow`` — whose import arms parser_fix and registers
estimators — and without forming a trainer↔workflow import cycle. The workflow
re-exports these names, so either import path sees the same strings.

The string VALUES are cross-package byte contracts — the ``_rl_*`` task fields
are consumed by ``MemoryEnv._sample_qa`` byte-identically to the old
resample_patch (memory_env.py:235,246-250). Do not rename.
"""
from __future__ import annotations

# Cross-episode Store key the backend writes the trainer's global_step under
# (P1d backend plumb). The workflow reads it to seed QA resampling.
STORE_GLOBAL_STEP_KEY = "rl4mem_global_step"

# Task-dict fields consumed by MemoryEnv._sample_qa.
RESAMPLE_KEY_FIELD = "_rl_resample_key"
VALIDATE_FIELD = "_rl_validate"
VALIDATE_STEP_FIELD = "_rl_validate_step"
