"""Uni-Mem: a unified agentic memory manager trained with Stage-Decoupled GRPO.

This package is the reference implementation of the two-stage recipe: a single
tool-using policy performs memory construction (ingest events) and retrieval
(query events) over a Mem0/Qdrant memory bank, and GRPO alternates between the
two stages so each gets a stage-specific learning signal.

Layout:
  harness/       versioned harness spec (prompt + tools + env/reward defaults).
                 ``versions/v4_3`` is the version this repo ships.
  environments/  the event-driven agentic env (single-stage and phased).
  tools/         model-facing tool schemas + Mem0 plumbing.
  prompts/       legacy default prompt bundle + external answerer prompts.
  rewards/       F1/EM reward fn with format bonus.
  eval/          inference drivers (local vLLM + OpenAI-compatible relay).
  entry/         GRPO training entries (single-stage, phased, phased-evindex).
  workflow/      rollout orchestration (episode commit modes).
  trainer/       rllm/verl launcher + backend extensions.
  rl/credit/     per-event credit assignment policies.
  sft/           teacher rollout, SFT data generation, verl SFT wrapper.
  data/          LoCoMo / LongMemEval normalizers.
  utils/         answerer, judge, mem0 config, preflight, retries.

Import is deliberately light: ``import uni_mem`` must not pull in rllm/torch,
so unit tests run without a GPU. Training/eval entries import those lazily.

Side-effect contract (``lib_grpo_next.sh``'s preflight relies on the order):
  1. ``_dotenv``      — load repo-root .env (airgapped sanitize runs first).
  2. ``MEM0_TELEMETRY`` setdefault — must precede any ``import mem0``.
  3. ``_corp_network`` — opt-in proxy routing (RL4MEMORY_CORP_NETWORK=1).
"""
from __future__ import annotations

# Side-effect import: load .env from repo root (no-op if the file or
# python-dotenv is missing). See uni_mem/_dotenv.py for semantics.
from . import _dotenv as _dotenv  # noqa: F401

# Default-off mem0's posthog telemetry. mem0/memory/telemetry.py reads
# MEM0_TELEMETRY at import time, so this must run BEFORE any `import mem0`
# (patched_mem0_memory does a top-level `from mem0 import ...`).
import os as _os

_os.environ.setdefault("MEM0_TELEMETRY", "False")

# Side-effect import (after _dotenv so the env can toggle it). No-op unless
# RL4MEMORY_CORP_NETWORK=1. See uni_mem/_corp_network.py for semantics.
from . import _corp_network as _corp_network  # noqa: F401

__all__ = ["__version__"]

__version__ = "0.1.0"
