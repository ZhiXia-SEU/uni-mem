"""Credit-assignment strategy interface + registry + GRPO helper.

A strategy decides how a batch's per-step advantages are computed. Most strategies
only need to implement :meth:`CreditAssigner.event_advantages` (one scalar per
``(rollout_idx, event_key)``); the default :meth:`assign` broadcasts each event's
advantage to all of that event's step rows. Override :meth:`assign` directly only
when you need per-step or cross-group control.

Add a new scheme = subclass + ``@register_credit_assigner("name")`` + set
``rllm.credit.strategy: name`` in the GRPO yaml. No plumbing changes.

Pure Python — safe to import on the local Mac (no rllm / torch).
"""
from __future__ import annotations

from abc import ABC
from typing import Callable

from .context import CreditContext, SiblingGroup


def grpo_normalize(
    values_by_idx: dict[int, float],
    *,
    norm_by_std: bool = True,
    eps: float = 1e-6,
) -> dict[int, float]:
    """Group-relative advantage, mirroring verl's GRPO: ``(v - mean) / (std + eps)``.

    ``values_by_idx`` maps rollout idx -> scalar reward within one comparison group
    (e.g. the n siblings' F1 on the same QA). Returns the same keys mapped to
    advantages. Uses sample std (ddof=1) to match verl's ``torch.std`` default.
    Degenerate groups (n < 2, or all values equal so std≈0) return all-zeros —
    the correct GRPO behaviour: no relative signal, no gradient.

    Set ``norm_by_std=False`` to only center (matches verl with
    ``norm_adv_by_std_in_grpo=false``).
    """
    if not values_by_idx:
        return {}
    keys = list(values_by_idx)
    vals = [float(values_by_idx[k]) for k in keys]
    n = len(vals)
    mean = sum(vals) / n
    centered = {k: float(values_by_idx[k]) - mean for k in keys}
    if not norm_by_std:
        return centered
    if n < 2:
        return {k: 0.0 for k in keys}
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    std = var ** 0.5
    if std < eps:
        return {k: 0.0 for k in keys}
    return {k: c / (std + eps) for k, c in centered.items()}


class CreditAssigner(ABC):
    """Base class for event-level credit strategies."""

    def event_advantages(self, group: SiblingGroup) -> dict[tuple[int, str], float]:
        """Return ``{(rollout_idx, event_key): advantage}`` for one prompt group.

        Override this for the common case. The default :meth:`assign` expands the
        result to step rows. Raising here (the default) is only reached if a
        subclass overrides neither method.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement event_advantages() or override assign()"
        )

    def assign(self, ctx: CreditContext) -> dict[int, float]:
        """Return ``{row_index: advantage}`` for every step row in the batch.

        Default: compute per-event advantages per group, then give each step row
        the advantage of the event it belongs to (0.0 if the strategy produced
        none for that event).
        """
        out: dict[int, float] = {}
        for group in ctx.groups:
            ev_adv = self.event_advantages(group)
            for sr in group.step_rows:
                out[sr.row_index] = float(ev_adv.get((sr.idx, sr.event_key), 0.0))
        return out

    def droppable_events(self, group: SiblingGroup) -> set[str]:
        """Event keys whose rows can be HARD-DROPPED before the forward passes.

        Used only when ``rllm.credit.drop_zero_advantage_events`` is on. Return the
        set of ``event_key``s in this group whose step rows this strategy can prove
        will receive advantage 0.0 for EVERY sibling — so deleting them does not
        change any surviving row's advantage (it only saves compute).

        Contract — MUST hold for correctness:
          * Decide using the REWARD signal only (per_qa_f1 / attribution). When this
            runs, rllm has not computed the episode GRPO advantage A_ep yet, so
            ``RolloutSignals.episode_advantage`` is unset/stale — do not read it.
          * Drop is all-or-nothing across the group's siblings: an event key is
            either droppable for the whole group or kept for all. A per-rollout zero
            that coexists with a non-zero sibling is an informative negative and is
            NOT droppable.

        The default (empty set) keeps every row — strategies that broadcast to all
        steps (episode_broadcast) or whose per-event advantage depends on the full
        event set (episode_redistribute) opt out by not overriding this.
        """
        return set()


# ----------------------------------------------------------------- registry
CREDIT_ASSIGNERS: dict[str, type[CreditAssigner]] = {}


def register_credit_assigner(name: str) -> Callable[[type[CreditAssigner]], type[CreditAssigner]]:
    """Class decorator registering a strategy under ``name``."""

    def deco(cls: type[CreditAssigner]) -> type[CreditAssigner]:
        if name in CREDIT_ASSIGNERS and CREDIT_ASSIGNERS[name] is not cls:
            raise ValueError(f"credit strategy {name!r} already registered to {CREDIT_ASSIGNERS[name]!r}")
        CREDIT_ASSIGNERS[name] = cls
        return cls

    return deco


def get_credit_assigner(name: str, **kwargs) -> CreditAssigner:
    """Instantiate the registered strategy ``name`` (raises with the known names)."""
    if name not in CREDIT_ASSIGNERS:
        raise KeyError(
            f"unknown credit strategy {name!r}; registered: {sorted(CREDIT_ASSIGNERS)}"
        )
    return CREDIT_ASSIGNERS[name](**kwargs)
