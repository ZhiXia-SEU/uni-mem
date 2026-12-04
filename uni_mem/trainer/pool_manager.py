"""Pure-Python helpers for the phased-training memory-pool lifecycle.

This module is IMPORT-FREE (no rllm / torch / mem0) so every decision function
here is unit-testable on the local Mac — same discipline as
``backend_ext.resolve_global_step`` / ``grouping``'s pure helpers. The rllm-facing
side (running greedy ingestion through the engine, ``Mem0Factory`` freeze /
teardown) lives in ``phased_backend_ext.py`` and ``phased_workflow.py``; those
consume the plain values computed here.

Phased training is **alternating-only**: ``alt_ingest_steps`` ingest steps then
``alt_query_steps`` query steps, cycling forever (default 1:1 → even step ingest,
odd step query). Two orthogonal concerns are modeled:

1. **Phase schedule** — which phase ("ingest" | "query") a given ``global_step``
   trains. All n GRPO siblings of one prompt read the SAME ``global_step`` from the
   cross-episode Store, so every sibling computes an identical phase — the fairness
   invariant the whole design rests on.

2. **Pool epoch / rebuild** — the deterministic run_id a query rollout attaches to,
   and when the backend must (re)build pools. Query siblings sharing a
   ``conversation_id`` at one step must derive the SAME pool run_id (else they'd
   query different frozen stores and the group-relative advantage is unfair again).

Phase / pool conventions:
- Phase strings: ``"ingest"`` | ``"query"`` (matches the env's ``event_type``).
- ``pool_build`` is a separate env action, not a schedule phase — see the env.
- Pool run_id: ``f"{prefix}_{conversation_id}_{epoch}"``. ``epoch`` is the
  ``global_step`` itself, so every query step builds and owns its own pools: the
  sharing unit is the GRPO group, and a group lives inside exactly one step.
"""
from __future__ import annotations

INGEST = "ingest"
QUERY = "query"


def schedule_index(global_step: int) -> int:
    """Convert the trainer's 1-based step to a zero-based schedule position.

    rllm increments ``global_step`` before the first training batch, therefore
    the first batch is observed as step 1 while the alternating schedule starts
    at ingest position 0.  Pool epochs continue to use the real step.
    """
    return max(0, int(global_step) - 1)


def active_phase(
    global_step: int,
    *,
    alt_ingest_steps: int = 1,
    alt_query_steps: int = 1,
) -> str:
    """Return the phase ("ingest" | "query") that ``global_step`` trains.

    Cycles ``alt_ingest_steps`` ingest steps, then ``alt_query_steps`` query steps
    (default 1:1 → even step ingest, odd step query). Deterministic in
    ``global_step`` alone, so all n siblings at one step agree.
    """
    ni = max(1, int(alt_ingest_steps))
    nq = max(1, int(alt_query_steps))
    pos = schedule_index(global_step) % (ni + nq)
    return INGEST if pos < ni else QUERY


def epoch_for_step(
    global_step: int,
    *,
    alt_ingest_steps: int = 1,
    alt_query_steps: int = 1,
) -> int:
    """The pool generation a query rollout at ``global_step`` attaches to.

    This IS ``global_step``: pool identity is per-STEP, because the invariant the
    design needs is "the n GRPO siblings updated together share one pool", and a
    GRPO group lives inside exactly one step.

    It used to be the query-BLOCK index ``global_step // cycle``, which was wrong
    whenever ``alt_query_steps > 1``: steps 2..nq of a block reused the block's
    epoch, so ``should_rebuild`` skipped them — but the dataloader had already
    advanced to DIFFERENT conversations, whose ``pool_{conv}_{epoch}`` was never
    built. Those siblings queried an empty store (reward 0 for all → group
    dropped → no gradient) and the non-empty assert never fired, because it only
    runs inside an actual build. Keying on the step makes a stale/missing pool
    structurally impossible: a new step is always a new pool id, so every query
    step builds exactly the pools its own batch needs.

    ``alt_ingest_steps`` / ``alt_query_steps`` are accepted and ignored, kept so
    every call site can pass the phased knobs uniformly.
    """
    return int(global_step)


def pool_run_id(prefix: str, conversation_id: str, epoch: int) -> str:
    """Deterministic frozen-pool run_id: ``f"{prefix}_{conversation_id}_{epoch}"``.

    Same (prefix, conversation_id, epoch) → same string, so every query sibling of
    one conversation at one step attaches to the identical frozen store.
    """
    return f"{prefix}_{conversation_id}_{epoch}"


def should_rebuild(
    global_step: int,
    last_built_epoch: int | None,
    *,
    alt_ingest_steps: int = 1,
    alt_query_steps: int = 1,
) -> bool:
    """Decide whether the backend must (re)build the frozen pools at this step.

    Only relevant when the active phase is ``query`` (ingest steps never build a
    pool). Returns True when the pool epoch for this step differs from the last
    epoch actually built (``None`` = nothing built yet → build). Since the epoch
    IS the ``global_step`` (see ``epoch_for_step``), this rebuilds on EVERY query
    step — the pool a GRPO group shares is built from that group's own batch. The
    comparison is kept (rather than a bare ``phase == QUERY``) so a second call
    within one step is idempotent and cannot tear down pools already in use.
    """
    if active_phase(
        global_step,
        alt_ingest_steps=alt_ingest_steps,
        alt_query_steps=alt_query_steps,
    ) != QUERY:
        return False
    epoch = epoch_for_step(
        global_step,
        alt_ingest_steps=alt_ingest_steps,
        alt_query_steps=alt_query_steps,
    )
    return last_built_epoch is None or int(last_built_epoch) != int(epoch)
