"""Pluggable event-level credit-assignment framework.

Public surface:
- ``CreditContext`` / ``RolloutSignals`` / ``SiblingGroup`` / ``StepRow`` — data
  the rllm seam hands every strategy.
- ``CreditAssigner`` — strategy base class (implement ``event_advantages``).
- ``register_credit_assigner`` / ``get_credit_assigner`` — name-based registry.
- ``grpo_normalize`` — group-relative advantage helper (verl-style).
- ``make_event_key`` / ``parse_event_key`` — event-key string convention.

Importing this package registers the built-in strategies (episode_broadcast,
per_event_grpo, per_event_retrieval, episode_redistribute, per_event_conditional).
"""
from __future__ import annotations

from .base import (
    CREDIT_ASSIGNERS,
    CreditAssigner,
    get_credit_assigner,
    grpo_normalize,
    register_credit_assigner,
)
from .context import (
    CreditContext,
    RolloutSignals,
    SiblingGroup,
    StepRow,
    make_event_key,
    parse_event_key,
)
from .drop import DropStats, plan_row_drop
from . import strategies as _strategies  # noqa: F401  (registers built-ins on import)

__all__ = [
    "CreditContext",
    "RolloutSignals",
    "SiblingGroup",
    "StepRow",
    "make_event_key",
    "parse_event_key",
    "CreditAssigner",
    "register_credit_assigner",
    "get_credit_assigner",
    "grpo_normalize",
    "CREDIT_ASSIGNERS",
    "plan_row_drop",
    "DropStats",
]
