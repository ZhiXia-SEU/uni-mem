"""Unit tests for the phased-training pure helpers (``trainer/pool_manager.py``).

Import-free logic (no rllm / mem0), so these run on the local Mac. Phased training
is alternating-only — ``alt_ingest_steps`` ingest steps then ``alt_query_steps``
query steps — and the fairness-critical property is that every value is a pure
function of ``global_step`` (so all n GRPO siblings agree).
"""
from __future__ import annotations

from uni_mem.trainer.pool_manager import (
    INGEST,
    QUERY,
    active_phase,
    epoch_for_step,
    pool_run_id,
    should_rebuild,
)


# ------------------------------------------------------------- active_phase

def test_alternating_1_1_even_ingest_odd_query():
    # Default 1:1 → even step ingest, odd step query.
    assert active_phase(1) == INGEST
    assert active_phase(2) == QUERY
    assert active_phase(3) == INGEST
    assert active_phase(4) == QUERY


def test_alternating_3_1_ratio():
    # 3 ingest steps then 1 query step, cycle=4.
    phases = [
        active_phase(s, alt_ingest_steps=3, alt_query_steps=1)
        for s in range(1, 9)
    ]
    assert phases == [INGEST, INGEST, INGEST, QUERY, INGEST, INGEST, INGEST, QUERY]


def test_alternating_1_2_ratio():
    # 1 ingest step then 2 query steps, cycle=3.
    phases = [
        active_phase(s, alt_ingest_steps=1, alt_query_steps=2)
        for s in range(1, 7)
    ]
    assert phases == [INGEST, QUERY, QUERY, INGEST, QUERY, QUERY]


def test_active_phase_ni_nq_floor_at_1():
    # 0 / negative config floors to 1 (no divide-by-zero, no empty cycle).
    assert active_phase(1, alt_ingest_steps=0, alt_query_steps=0) == INGEST
    assert active_phase(2, alt_ingest_steps=0, alt_query_steps=0) == QUERY


def test_active_phase_deterministic_across_siblings():
    # The whole design rests on this: the phase depends ONLY on global_step, so
    # every sibling that reads the same step computes the same phase.
    for step in range(1, 21):
        vals = {
            active_phase(step, alt_ingest_steps=2, alt_query_steps=1)
            for _ in range(8)
        }
        assert len(vals) == 1


# ------------------------------------------------------------- epoch_for_step

def test_epoch_is_the_global_step():
    # Pool identity is per-STEP: the sharing unit is the GRPO group, and a group
    # lives inside exactly one step. Ratio knobs are accepted but ignored.
    got = [epoch_for_step(s, alt_ingest_steps=1, alt_query_steps=1) for s in range(6)]
    assert got == [0, 1, 2, 3, 4, 5]


def test_epoch_ignores_ratio():
    for ni, nq in ((1, 1), (3, 1), (1, 3), (2, 5)):
        got = [epoch_for_step(s, alt_ingest_steps=ni, alt_query_steps=nq) for s in range(8)]
        assert got == list(range(8)), f"ni={ni} nq={nq}"


# ------------------------------------------------------------- pool_run_id

def test_pool_run_id_deterministic():
    a = pool_run_id("pool", "conv_42", 3)
    b = pool_run_id("pool", "conv_42", 3)
    assert a == b == "pool_conv_42_3"


def test_pool_run_id_distinct_per_epoch_and_conv():
    assert pool_run_id("pool", "c1", 0) != pool_run_id("pool", "c1", 1)
    assert pool_run_id("pool", "c1", 0) != pool_run_id("pool", "c2", 0)


# ------------------------------------------------------------- should_rebuild

def test_no_rebuild_on_ingest_step():
    # Alternating even step is an ingest step → never rebuild.
    assert not should_rebuild(0, last_built_epoch=None)


def test_alternating_rebuilds_each_query_step():
    # 1:1 → every query step is its own pool epoch → always rebuild.
    assert should_rebuild(2, last_built_epoch=None)
    assert should_rebuild(4, last_built_epoch=2)
    assert should_rebuild(6, last_built_epoch=4)
    # An ingest step in between never rebuilds.
    assert not should_rebuild(3, last_built_epoch=2)


def test_every_query_step_rebuilds_when_nq_gt_1():
    """Regression: with nq>1 the old query-BLOCK epoch made steps 2..nq skip the
    rebuild, while the dataloader had moved to other conversations — those
    siblings then queried a pool that was never built (silent empty store, whole
    group dropped). Every query step must now rebuild."""
    ni, nq = 1, 3  # trainer steps 2,3,4 are query; step 1 is ingest
    last = None
    for step in (2, 3, 4):
        assert should_rebuild(step, last, alt_ingest_steps=ni, alt_query_steps=nq), step
        last = epoch_for_step(step, alt_ingest_steps=ni, alt_query_steps=nq)
    assert not should_rebuild(5, last, alt_ingest_steps=ni, alt_query_steps=nq)  # ingest


def test_rebuild_is_idempotent_within_one_step():
    # Second call at the same step must NOT tear down pools already in use.
    assert should_rebuild(4, last_built_epoch=None)
    assert not should_rebuild(4, last_built_epoch=4)


def test_alternating_3_1_rebuild_only_at_query_step():
    # cycle=4: only step 3 (pos==3) is a query step → rebuild there, not before.
    assert not should_rebuild(1, None, alt_ingest_steps=3, alt_query_steps=1)
    assert not should_rebuild(3, None, alt_ingest_steps=3, alt_query_steps=1)
    assert should_rebuild(4, None, alt_ingest_steps=3, alt_query_steps=1)
    assert not should_rebuild(4, last_built_epoch=4, alt_ingest_steps=3, alt_query_steps=1)
    assert should_rebuild(8, last_built_epoch=4, alt_ingest_steps=3, alt_query_steps=1)
