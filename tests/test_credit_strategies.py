"""Unit tests for the event-level credit-assignment strategies.

Pure Python — no rllm/torch. This file is the landing point for iterating on new
credit schemes: add a strategy in rl4memory/rl/credit/strategies.py, then assert
its per-row advantages here against a constructed CreditContext.
"""
from __future__ import annotations

import math

import pytest

from uni_mem.rl.credit import (
    CreditContext,
    RolloutSignals,
    SiblingGroup,
    StepRow,
    get_credit_assigner,
    grpo_normalize,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _group(specs):
    """specs: list of (idx, event_keys, per_qa_f1, episode_reward, episode_advantage).

    Returns a SiblingGroup whose step_rows are one row per (rollout, event_key)
    occurrence in declaration order, row_index = a running int.
    """
    rollouts = {}
    rows = []
    rid = 0
    for idx, event_keys, per_qa_f1, ep_r, ep_adv in specs:
        rollouts[idx] = RolloutSignals(
            idx=idx,
            prompt_uid="p",
            event_keys=list(event_keys),
            per_qa_f1=list(per_qa_f1),
            episode_reward=ep_r,
            episode_advantage=ep_adv,
        )
        for ek in event_keys:
            rows.append(StepRow(row_index=rid, idx=idx, event_key=ek))
            rid += 1
    return SiblingGroup(prompt_uid="p", rollouts=rollouts, step_rows=rows)


# --------------------------------------------------------------------------- #
# grpo_normalize
# --------------------------------------------------------------------------- #
def test_grpo_normalize_basic():
    adv = grpo_normalize({0: 0.8, 1: 0.2})
    # mean 0.5, sample std sqrt(0.18) ≈ 0.4243 → ±0.3/std ≈ ±0.7071
    assert math.isclose(adv[0], 0.7071, abs_tol=1e-3)
    assert math.isclose(adv[1], -0.7071, abs_tol=1e-3)
    assert math.isclose(adv[0] + adv[1], 0.0, abs_tol=1e-9)


def test_grpo_normalize_all_equal_is_zero():
    assert grpo_normalize({0: 0.5, 1: 0.5, 2: 0.5}) == {0: 0.0, 1: 0.0, 2: 0.0}


def test_grpo_normalize_singleton_is_zero():
    assert grpo_normalize({7: 0.9}) == {7: 0.0}


def test_grpo_normalize_no_std_only_centers():
    adv = grpo_normalize({0: 1.0, 1: 0.0}, norm_by_std=False)
    assert adv == {0: 0.5, 1: -0.5}


def test_grpo_normalize_empty():
    assert grpo_normalize({}) == {}


# --------------------------------------------------------------------------- #
# episode_broadcast — the Phase-1-equivalent baseline
# --------------------------------------------------------------------------- #
def test_episode_broadcast_gives_every_step_its_episode_advantage():
    group = _group([
        (0, ["i0", "q0", "q1"], [0.4, 0.6], 0.5, 1.5),
        (1, ["i0", "q0", "q1"], [0.1, 0.2], 0.15, -1.5),
    ])
    out = get_credit_assigner("episode_broadcast").assign(CreditContext([group]))
    # every row of rollout 0 -> 1.5, rollout 1 -> -1.5
    by_idx = {}
    for sr in group.step_rows:
        by_idx.setdefault(sr.idx, set()).add(out[sr.row_index])
    assert by_idx == {0: {1.5}, 1: {-1.5}}


# --------------------------------------------------------------------------- #
# per_event_grpo — A-shape, per-event baseline differs from episode broadcast
# --------------------------------------------------------------------------- #
def test_per_event_grpo_normalizes_within_each_event():
    # Rollout 0 aces Q0/flunks Q1; rollout 1 the opposite. Episode rewards tie, so
    # episode broadcast would give zero signal — but per-event GRPO separates them.
    group = _group([
        (0, ["i0", "q0", "q1"], [1.0, 0.0], 0.5, 0.0),
        (1, ["i0", "q0", "q1"], [0.0, 1.0], 0.5, 0.0),
    ])
    out = get_credit_assigner("per_event_grpo").assign(CreditContext([group]))
    rows = {(sr.idx, sr.event_key): out[sr.row_index] for sr in group.step_rows}
    # q0: rollout0 high, rollout1 low
    assert math.isclose(rows[(0, "q0")], 0.7071, abs_tol=1e-3)
    assert math.isclose(rows[(1, "q0")], -0.7071, abs_tol=1e-3)
    # q1: reversed
    assert math.isclose(rows[(0, "q1")], -0.7071, abs_tol=1e-3)
    assert math.isclose(rows[(1, "q1")], 0.7071, abs_tol=1e-3)
    # ingest placeholder = episode_reward; both tie (0.5) -> zero advantage
    assert rows[(0, "i0")] == 0.0
    assert rows[(1, "i0")] == 0.0


def test_per_event_grpo_handles_event_present_in_only_some_rollouts():
    # rollout 1 truncated before q1; q1 group has a single member -> zero advantage.
    group = _group([
        (0, ["q0", "q1"], [0.9, 0.3], 0.6, 0.0),
        (1, ["q0"], [0.1], 0.1, 0.0),
    ])
    out = get_credit_assigner("per_event_grpo").assign(CreditContext([group]))
    rows = {(sr.idx, sr.event_key): out[sr.row_index] for sr in group.step_rows}
    assert rows[(0, "q1")] == 0.0  # singleton group
    # q0 has both members -> non-zero, opposite signs
    assert rows[(0, "q0")] > 0 and rows[(1, "q0")] < 0


# --------------------------------------------------------------------------- #
# per_event_retrieval — B2: query events scored by retrieval recall R, ingest
# events left byte-for-byte episode_broadcast.
# --------------------------------------------------------------------------- #
def _retrieval_group(specs):
    """specs: list of (idx, event_keys, per_qa_evidence_chunks,
    per_qa_retrieved_chunks, episode_advantage).

    Builds a SiblingGroup carrying the Phase-B provenance signals the
    per_event_retrieval strategy consumes. One step row per (rollout, event_key).
    """
    rollouts = {}
    rows = []
    rid = 0
    for idx, event_keys, ev_chunks, rt_chunks, ep_adv in specs:
        rollouts[idx] = RolloutSignals(
            idx=idx,
            prompt_uid="p",
            event_keys=list(event_keys),
            per_qa_evidence_chunks=list(ev_chunks),
            per_qa_retrieved_chunks=list(rt_chunks),
            episode_advantage=ep_adv,
        )
        for ek in event_keys:
            rows.append(StepRow(row_index=rid, idx=idx, event_key=ek))
            rid += 1
    return SiblingGroup(prompt_uid="p", rollouts=rollouts, step_rows=rows)


def test_per_event_retrieval_query_scored_by_recall():
    # q0: rollout0 retrieves the evidence chunk (recall 1.0), rollout1 misses it
    # (recall 0.0) -> GRPO normalizes 1.0 vs 0.0 to ±0.7071.
    group = _retrieval_group([
        (0, ["i0", "q0"], [[0]], [[0]], 1.5),
        (1, ["i0", "q0"], [[0]], [[7]], -1.5),
    ])
    out = get_credit_assigner("per_event_retrieval").assign(CreditContext([group]))
    rows = {(sr.idx, sr.event_key): out[sr.row_index] for sr in group.step_rows}
    assert math.isclose(rows[(0, "q0")], 0.7071, abs_tol=1e-3)
    assert math.isclose(rows[(1, "q0")], -0.7071, abs_tol=1e-3)


def test_per_event_retrieval_ingest_is_byte_for_byte_broadcast():
    # ingest events must be IDENTICAL to episode_broadcast (write-side untouched).
    group = _retrieval_group([
        (0, ["i0", "i1", "q0"], [[0]], [[0]], 1.5),
        (1, ["i0", "i1", "q0"], [[0]], [[7]], -1.5),
    ])
    ctx = CreditContext([group])
    bcast = get_credit_assigner("episode_broadcast").assign(ctx)
    retr = get_credit_assigner("per_event_retrieval").assign(ctx)
    for sr in group.step_rows:
        if sr.event_key.startswith("i"):
            assert retr[sr.row_index] == bcast[sr.row_index]


def test_per_event_retrieval_continuous_partial_recall():
    # evidence spans two chunks {0,1}; rollout0 retrieves both (1.0), rollout1 only
    # one (0.5). GRPO of {1.0, 0.5}: mean 0.75, std sqrt(0.125)≈0.3536 -> ±0.7071.
    group = _retrieval_group([
        (0, ["q0"], [[0, 1]], [[0, 1]], 0.0),
        (1, ["q0"], [[0, 1]], [[0]], 0.0),
    ])
    out = get_credit_assigner("per_event_retrieval").assign(CreditContext([group]))
    rows = {(sr.idx, sr.event_key): out[sr.row_index] for sr in group.step_rows}
    assert math.isclose(rows[(0, "q0")], 0.7071, abs_tol=1e-3)
    assert math.isclose(rows[(1, "q0")], -0.7071, abs_tol=1e-3)


def test_per_event_retrieval_empty_evidence_excluded_not_zero():
    # No evidence chunks for q0 -> recall undefined -> excluded -> rows get 0.0
    # (NOT scored as a retrieval failure). q1 has evidence and is scored.
    group = _retrieval_group([
        (0, ["q0", "q1"], [[], [0]], [[5], [0]], 0.0),
        (1, ["q0", "q1"], [[], [0]], [[5], [9]], 0.0),
    ])
    out = get_credit_assigner("per_event_retrieval").assign(CreditContext([group]))
    rows = {(sr.idx, sr.event_key): out[sr.row_index] for sr in group.step_rows}
    # q0 excluded for both -> default 0.0
    assert rows[(0, "q0")] == 0.0 and rows[(1, "q0")] == 0.0
    # q1 scored: rollout0 hit (1.0), rollout1 miss (0.0) -> opposite signs
    assert rows[(0, "q1")] > 0 and rows[(1, "q1")] < 0


def test_per_event_retrieval_none_signals_safe():
    # None placeholders (excluded category / unjudged) must not crash or be scored
    # as 0 recall. q0 has None evidence in both -> excluded -> 0.0.
    group = _retrieval_group([
        (0, ["q0"], [None], [None], 0.0),
        (1, ["q0"], [None], [[3]], 0.0),
    ])
    out = get_credit_assigner("per_event_retrieval").assign(CreditContext([group]))
    rows = {(sr.idx, sr.event_key): out[sr.row_index] for sr in group.step_rows}
    assert rows[(0, "q0")] == 0.0 and rows[(1, "q0")] == 0.0


def test_per_event_retrieval_missing_retrieved_is_zero_recall():
    # Evidence present but retrieved set empty/None -> genuine retrieval miss,
    # recall 0.0 (kept, not excluded). rollout0 hits, rollout1 has empty retrieved.
    group = _retrieval_group([
        (0, ["q0"], [[0]], [[0]], 0.0),
        (1, ["q0"], [[0]], [[]], 0.0),
    ])
    out = get_credit_assigner("per_event_retrieval").assign(CreditContext([group]))
    rows = {(sr.idx, sr.event_key): out[sr.row_index] for sr in group.step_rows}
    # both scored (1.0 vs 0.0) -> opposite signs, not both zero
    assert rows[(0, "q0")] > 0 and rows[(1, "q0")] < 0


def test_per_event_retrieval_constant_recall_zero_advantage():
    # Both siblings retrieve identically (recall 1.0 each) -> GRPO of a constant
    # group is all-zeros (no relative signal).
    group = _retrieval_group([
        (0, ["q0"], [[0]], [[0]], 0.0),
        (1, ["q0"], [[0]], [[0]], 0.0),
    ])
    out = get_credit_assigner("per_event_retrieval").assign(CreditContext([group]))
    rows = {(sr.idx, sr.event_key): out[sr.row_index] for sr in group.step_rows}
    assert rows[(0, "q0")] == 0.0 and rows[(1, "q0")] == 0.0


def test_per_event_retrieval_no_droppable_events():
    # B2 does not implement drop (ingest broadcast never droppable; query deferred).
    group = _retrieval_group([
        (0, ["i0", "q0"], [[0]], [[0]], 0.0),
        (1, ["i0", "q0"], [[0]], [[0]], 0.0),
    ])
    assert get_credit_assigner("per_event_retrieval").droppable_events(group) == set()


# --------------------------------------------------------------------------- #
# per_event_conditional — B3: full conditional attribution (W / R / A / cost).
# The design's "三个 QA 例子" are the spec these tests pin down.
# --------------------------------------------------------------------------- #
def _cond_group(specs):
    """specs: list of dicts with keys idx, event_keys, and any of:
    W, A, category, evidence_chunks, retrieved_chunks, num_chunks, episode_advantage.

    Builds a SiblingGroup carrying the Phase A–D signals per_event_conditional reads.
    One step row per (rollout, event_key), row_index a running int.
    """
    rollouts = {}
    rows = []
    rid = 0
    for s in specs:
        idx = s["idx"]
        eks = s["event_keys"]
        rollouts[idx] = RolloutSignals(
            idx=idx,
            prompt_uid="p",
            event_keys=list(eks),
            per_qa_W=list(s.get("W", [])),
            per_qa_A=list(s.get("A", [])),
            per_qa_category=list(s.get("category", [])),
            per_qa_evidence_chunks=list(s.get("evidence_chunks", [])),
            per_qa_retrieved_chunks=list(s.get("retrieved_chunks", [])),
            num_chunks=s.get("num_chunks", 0),
            episode_advantage=s.get("episode_advantage", 0.0),
        )
        for ek in eks:
            rows.append(StepRow(row_index=rid, idx=idx, event_key=ek))
            rid += 1
    return SiblingGroup(prompt_uid="p", rollouts=rollouts, step_rows=rows)


def _cond_rows(group):
    out = get_credit_assigner("per_event_conditional").assign(CreditContext([group]))
    return {(sr.idx, sr.event_key): out[sr.row_index] for sr in group.step_rows}


def test_per_event_conditional_example1_wrote_but_not_retrieved():
    # Example 1 (W=1, R=0): ingest wrote the fact (W=1) but this query missed it.
    # Write loop: I_e POSITIVE (job done, not blamed for downstream miss).
    # Retrieval loop: e∈{W=1}, scored, miss → S_q NEGATIVE.
    # Sibling 0 = the W=1/R=0 case; sibling 1 = W=1 and retrieved (recall 1) so it
    # gives the write event a constant group (both W=1) but the retrieval event a
    # contrast (0.0 vs 1.0 recall).
    group = _cond_group([
        {"idx": 0, "event_keys": ["i0", "q0"], "W": [1.0], "A": [0.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[7]]},
        {"idx": 1, "event_keys": ["i0", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0]]},
    ])
    rows = _cond_rows(group)
    # retrieval: sibling0 missed (recall 0), sibling1 hit (recall 1) → opposite signs,
    # sibling0 (the miss) NEGATIVE.
    assert rows[(0, "q0")] < 0 < rows[(1, "q0")]
    # write: both W=1 → constant base; sibling1 additionally W∧R so +anchor →
    # sibling1 write > sibling0 write (sibling0 has no anchor: R=0).
    assert rows[(1, "i0")] > rows[(0, "i0")]


def test_per_event_conditional_example2_never_wrote():
    # Example 2 (W=0): nothing written → ingest NEGATIVE; retrieval NOT scored
    # (e∉{W=1}, can't blame retrieval for an empty store).
    # Sibling 0 = W=0 (miss write); sibling 1 = W=1 (wrote) → write contrast.
    group = _cond_group([
        {"idx": 0, "event_keys": ["i0", "q0"], "W": [0.0], "A": [0.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[]]},
        {"idx": 1, "event_keys": ["i0", "q0"], "W": [1.0], "A": [0.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0]]},
    ])
    rows = _cond_rows(group)
    # write: sibling0 W=0 (reward 0) vs sibling1 W=1 (reward 1+anchor) → sibling0 NEG.
    assert rows[(0, "i0")] < 0 < rows[(1, "i0")]
    # retrieval: sibling0 has W=0 → excluded; sibling1 W=1 recall 1 → singleton group
    # → grpo zero. Both end at 0.0 (sibling0 not scored, sibling1 singleton).
    assert rows[(0, "q0")] == 0.0
    assert rows[(1, "q0")] == 0.0


def test_per_event_conditional_example3_noise_floor_per_category():
    # Example 3 (W=1, R=1, A=0): wrote AND retrieved but answered wrong.
    # single-hop → noise-floor EXEMPT (treated as success, +λ, no penalty);
    # cat 2/3/4 → NOT exempt (+0 → relative penalty vs a correct sibling).
    # Group: sibling0 = W∧R∧¬A on the QA under test; sibling1 = W∧R∧A (correct).
    def build(category):
        return _cond_group([
            {"idx": 0, "event_keys": ["q0"], "W": [1.0], "A": [0.0],
             "category": [category], "evidence_chunks": [[0]], "retrieved_chunks": [[0]]},
            {"idx": 1, "event_keys": ["q0"], "W": [1.0], "A": [1.0],
             "category": [category], "evidence_chunks": [[0]], "retrieved_chunks": [[0]]},
        ])
    # single-hop (cat 1): both effective A=1, identical reward (recall1+λ) → constant
    # group → grpo zero → NOT penalized.
    rows_single = _cond_rows(build(1))
    assert rows_single[(0, "q0")] == 0.0 and rows_single[(1, "q0")] == 0.0
    # multi-hop (cat 2): sibling0 effective A=0 (+0), sibling1 A=1 (+λ) → sibling0 NEG.
    rows_multi = _cond_rows(build(2))
    assert rows_multi[(0, "q0")] < 0 < rows_multi[(1, "q0")]


def test_per_event_conditional_w_none_excluded_from_both_loops():
    # W=None (unmeasured: no probe / excluded / no gold / fail-soft) must be EXCLUDED
    # from the write loop, never folded in as W=0. sibling0 W=None, sibling1 W=1 →
    # write event group = {sibling1} singleton (grpo 0); None sibling never scored.
    group = _cond_group([
        {"idx": 0, "event_keys": ["i0", "q0"], "W": [None], "A": [None],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0]]},
        {"idx": 1, "event_keys": ["i0", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0]]},
    ])
    rows = _cond_rows(group)
    assert rows[(0, "i0")] == 0.0 and rows[(1, "i0")] == 0.0
    assert rows[(0, "q0")] == 0.0 and rows[(1, "q0")] == 0.0


def test_per_event_conditional_outcome_is_additive_not_multiplicative():
    # The anchor is additive (W base + λ·A) on a W∧R QA, not a multiplier on W.
    strat = get_credit_assigner("per_event_conditional")
    sig_correct = RolloutSignals(
        idx=0, prompt_uid="p", per_qa_W=[1.0], per_qa_A=[1.0], per_qa_category=[1],
        per_qa_evidence_chunks=[[0]], per_qa_retrieved_chunks=[[0]],
    )
    sig_wrong_multi = RolloutSignals(
        idx=1, prompt_uid="p", per_qa_W=[1.0], per_qa_A=[0.0], per_qa_category=[2],
        per_qa_evidence_chunks=[[0]], per_qa_retrieved_chunks=[[0]],
    )
    assert math.isclose(strat._write_reward(sig_correct, 0), 1.5)       # W + λ
    assert math.isclose(strat._write_reward(sig_wrong_multi, 0), 1.0)   # W + 0
    # anchor zero when R not hit (recall 0) even if A=1 (additive only on W∧R).
    sig_no_r = RolloutSignals(
        idx=2, prompt_uid="p", per_qa_W=[1.0], per_qa_A=[1.0], per_qa_category=[1],
        per_qa_evidence_chunks=[[0]], per_qa_retrieved_chunks=[[9]],
    )
    assert math.isclose(strat._write_reward(sig_no_r, 0), 1.0)


def test_per_event_conditional_preserves_per_event_baseline():
    # Per-event GRPO baseline preserved (not absolute reward): W=1 vs W=0 on the
    # same ingest event → centered, opposite signs, sum 0.
    group = _cond_group([
        {"idx": 0, "event_keys": ["i0", "q0"], "W": [1.0], "A": [0.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[]]},
        {"idx": 1, "event_keys": ["i0", "q0"], "W": [0.0], "A": [0.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[]]},
    ])
    rows = _cond_rows(group)
    assert math.isclose(rows[(0, "i0")] + rows[(1, "i0")], 0.0, abs_tol=1e-9)
    assert rows[(0, "i0")] > 0 > rows[(1, "i0")]


def test_per_event_conditional_cost_lands_on_last_event_and_not_dropped():
    # cost_coeff>0 + injected volume that varies across siblings → cost advantage
    # lands on each rollout's LAST event, which is never droppable.
    strat = get_credit_assigner(
        "per_event_conditional", cost_coeff=1.0, write_volume_fn=lambda sig: sig.num_chunks,
    )
    group = _cond_group([
        {"idx": 0, "event_keys": ["i0", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0]],
         "num_chunks": 10},
        {"idx": 1, "event_keys": ["i0", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0]],
         "num_chunks": 2},
    ])
    out = strat.assign(CreditContext([group]))
    rows = {(sr.idx, sr.event_key): out[sr.row_index] for sr in group.step_rows}
    # last event q0 carries the cost: bigger volume (sibling0) → more negative.
    assert rows[(0, "q0")] < 0 < rows[(1, "q0")]
    drop = strat.droppable_events(group)
    assert "q0" not in drop          # last event never droppable (carries cost)
    assert "i0" in drop              # constant ingest group → droppable


def test_per_event_conditional_droppable_excludes_last_event():
    # Default (cost OFF): a constant non-last event is droppable; each rollout's last
    # event is force-excluded from the drop set.
    group = _cond_group([
        {"idx": 0, "event_keys": ["i0", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0]]},
        {"idx": 1, "event_keys": ["i0", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0]]},
    ])
    drop = get_credit_assigner("per_event_conditional").droppable_events(group)
    assert "q0" not in drop
    assert "i0" in drop


def test_per_event_conditional_droppable_consistent_with_assign_zeros():
    # Whatever droppable_events flags, assign() gives those rows exactly 0.0.
    group = _cond_group([
        {"idx": 0, "event_keys": ["i0", "i1", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0]]},
        {"idx": 1, "event_keys": ["i0", "i1", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0]]},
    ])
    assigner = get_credit_assigner("per_event_conditional")
    drop = assigner.droppable_events(group)
    out = assigner.assign(CreditContext([group]))
    for sr in group.step_rows:
        if sr.event_key in drop:
            assert out[sr.row_index] == 0.0, f"{sr.event_key} droppable but advantage != 0"


# --------------------------------------------------------------------------- #
# Phase F — precision@k cost pricing + G4 evidence-coverage hard gate + λ knob.
# --------------------------------------------------------------------------- #
def _cost_last_event_advantages(strat):
    """A 2-sibling group where the ONLY signal is the cost term: both siblings ace
    the QA (W∧R∧A, constant) so write/retrieval/anchor contribute zero variance →
    every non-cost advantage is 0 and q0 (the last event) carries the cost alone."""
    group = _cond_group([
        {"idx": 0, "event_keys": ["i0", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0, 5, 6]],
         "num_chunks": 10},
        {"idx": 1, "event_keys": ["i0", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0]],
         "num_chunks": 10},
    ])
    out = strat.assign(CreditContext([group]))
    return {(sr.idx, sr.event_key): out[sr.row_index] for sr in group.step_rows}


def test_phase_f_precision_at_k_prices_pollution_when_gate_clears():
    # cost_mode=precision_at_k with evidence_coverage clearing the gate → cost is the
    # pollution rate. Sibling0 retrieved {0,5,6}: only chunk 0 covers evidence {0} →
    # 2/3 polluting; sibling1 retrieved {0}: 0/1 polluting. Higher pollution (sib0)
    # → more negative cost advantage on its last event.
    strat = get_credit_assigner(
        "per_event_conditional", cost_coeff=1.0,
        cost_mode="precision_at_k", evidence_coverage=1.0,
        precision_at_k_coverage_gate=0.9,
    )
    assert strat._effective_cost_mode == "precision_at_k"
    rows = _cost_last_event_advantages(strat)
    assert rows[(0, "q0")] < 0 < rows[(1, "q0")]  # sib0 pollutes more → penalized


def test_phase_f_precision_at_k_pollution_rate_value():
    # _default_pollution_rate: pool every QA's retrieved chunks, count those covering
    # no evidence chunk. retrieved {0,5,6} vs evidence {0} → 2/3.
    strat = get_credit_assigner("per_event_conditional")
    sig = RolloutSignals(
        idx=0, prompt_uid="p",
        per_qa_evidence_chunks=[[0]], per_qa_retrieved_chunks=[[0, 5, 6]],
    )
    assert math.isclose(strat._default_pollution_rate(sig), 2.0 / 3.0)
    # nothing retrieved → no pollution to price → 0.0 (not a divide-by-zero).
    sig_empty = RolloutSignals(
        idx=1, prompt_uid="p",
        per_qa_evidence_chunks=[[0]], per_qa_retrieved_chunks=[[]],
    )
    assert strat._default_pollution_rate(sig_empty) == 0.0


def test_phase_f_g4_gate_falls_back_to_volume_when_coverage_insufficient():
    # evidence_coverage below the gate → forced back to volume + RuntimeWarning.
    with pytest.warns(RuntimeWarning, match="G4 gate"):
        strat = get_credit_assigner(
            "per_event_conditional", cost_coeff=1.0,
            cost_mode="precision_at_k", evidence_coverage=0.4,
            precision_at_k_coverage_gate=0.9,
        )
    assert strat.cost_mode == "precision_at_k"        # requested mode preserved
    assert strat._effective_cost_mode == "volume"     # but effective is volume


def test_phase_f_g4_gate_unmeasured_coverage_never_clears():
    # evidence_coverage=None (unmeasured) must NOT clear the gate (fail-closed).
    with pytest.warns(RuntimeWarning, match="G4 gate"):
        strat = get_credit_assigner(
            "per_event_conditional", cost_coeff=1.0,
            cost_mode="precision_at_k", evidence_coverage=None,
        )
    assert strat._effective_cost_mode == "volume"


def test_phase_f_g4_fallback_uses_volume_signal_not_pollution():
    # After fallback, the priced quantity is the volume proxy (num_chunks), not the
    # pollution rate. Siblings differ only in num_chunks → volume drives the cost.
    with pytest.warns(RuntimeWarning):
        strat = get_credit_assigner(
            "per_event_conditional", cost_coeff=1.0,
            cost_mode="precision_at_k", evidence_coverage=0.0,
            write_volume_fn=lambda sig: sig.num_chunks,
        )
    group = _cond_group([
        {"idx": 0, "event_keys": ["i0", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0, 9]],
         "num_chunks": 10},
        {"idx": 1, "event_keys": ["i0", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0, 9]],
         "num_chunks": 2},
    ])
    out = strat.assign(CreditContext([group]))
    rows = {(sr.idx, sr.event_key): out[sr.row_index] for sr in group.step_rows}
    # Identical pollution across siblings (both {0,9} vs {0}); only volume differs →
    # bigger volume (sib0) penalized. If pollution had driven it, both equal → zero.
    assert rows[(0, "q0")] < 0 < rows[(1, "q0")]


def test_phase_f_volume_default_mode_unchanged_by_phase_e():
    # Default cost_mode is volume and behaves exactly as Phase E (regression).
    strat = get_credit_assigner(
        "per_event_conditional", cost_coeff=1.0,
        write_volume_fn=lambda sig: sig.num_chunks,
    )
    assert strat.cost_mode == "volume"
    assert strat._effective_cost_mode == "volume"


def test_phase_f_unknown_cost_mode_raises():
    with pytest.raises(ValueError, match="unknown cost_mode"):
        get_credit_assigner("per_event_conditional", cost_mode="bogus")


def test_phase_f_outcome_lambda_knob_scales_anchor():
    # outcome_lambda controls the additive W∧R anchor magnitude.
    strat_default = get_credit_assigner("per_event_conditional")
    strat_high = get_credit_assigner("per_event_conditional", outcome_lambda=0.9)
    sig = RolloutSignals(
        idx=0, prompt_uid="p", per_qa_W=[1.0], per_qa_A=[1.0], per_qa_category=[1],
        per_qa_evidence_chunks=[[0]], per_qa_retrieved_chunks=[[0]],
    )
    assert math.isclose(strat_default._write_reward(sig, 0), 1.5)   # W + 0.5
    assert math.isclose(strat_high._write_reward(sig, 0), 1.9)      # W + 0.9


def test_phase_f_precision_at_k_inert_when_cost_coeff_zero():
    # cost_coeff=0 (default) → cost term fully INERT regardless of cost_mode (no
    # advantage contribution), even when the G4 gate clears.
    strat = get_credit_assigner(
        "per_event_conditional", cost_mode="precision_at_k", evidence_coverage=1.0,
    )
    rows = _cost_last_event_advantages(strat)
    assert rows[(0, "q0")] == 0.0 and rows[(1, "q0")] == 0.0


# --------------------------------------------------------------------------- #
def test_episode_redistribute_mock_equals_broadcast():
    group = _group([
        (0, ["i0", "q0", "q1"], [0.4, 0.6], 0.5, 1.5),
        (1, ["i0", "q0", "q1"], [0.1, 0.2], 0.15, -1.5),
    ])
    ctx = CreditContext([group])
    b = get_credit_assigner("episode_broadcast").assign(ctx)
    r = get_credit_assigner("episode_redistribute").assign(ctx)
    assert b == r


# --------------------------------------------------------------------------- #
# droppable_events — which events the drop-rows feature may hard-delete
# --------------------------------------------------------------------------- #
def test_droppable_events_default_is_empty():
    # episode_broadcast / episode_redistribute opt out (train all steps).
    group = _group([
        (0, ["i0", "q0"], [0.0], 0.0, 0.0),
        (1, ["i0", "q0"], [0.0], 0.0, 0.0),
    ])
    assert get_credit_assigner("episode_broadcast").droppable_events(group) == set()
    assert get_credit_assigner("episode_redistribute").droppable_events(group) == set()


def test_per_event_grpo_droppable_all_zero_and_constant():
    # q0: both siblings 0.0 -> droppable. q1: both 0.5 (constant) -> droppable.
    # i0: ingest reward = episode_reward, both 0.3 (constant) -> droppable.
    group = _group([
        (0, ["i0", "q0", "q1"], [0.0, 0.5], 0.3, 0.0),
        (1, ["i0", "q0", "q1"], [0.0, 0.5], 0.3, 0.0),
    ])
    assert get_credit_assigner("per_event_grpo").droppable_events(group) == {"i0", "q0", "q1"}


def test_per_event_grpo_keeps_events_with_signal():
    # q0 differs across siblings -> informative, NOT droppable.
    # q1 is constant 0.0 -> droppable. i0: episode_reward differs -> NOT droppable.
    group = _group([
        (0, ["i0", "q0", "q1"], [1.0, 0.0], 0.6, 0.0),
        (1, ["i0", "q0", "q1"], [0.0, 0.0], 0.1, 0.0),
    ])
    drop = get_credit_assigner("per_event_grpo").droppable_events(group)
    assert drop == {"q1"}


def test_per_event_grpo_singleton_event_is_droppable():
    # q1 present in only one rollout -> singleton GRPO group -> advantage 0 -> droppable.
    group = _group([
        (0, ["q0", "q1"], [0.9, 0.3], 0.6, 0.0),
        (1, ["q0"], [0.1], 0.1, 0.0),
    ])
    drop = get_credit_assigner("per_event_grpo").droppable_events(group)
    assert "q1" in drop          # singleton
    assert "q0" not in drop      # 0.9 vs 0.1 -> real signal


def test_droppable_events_consistent_with_assign_zeros():
    # Whatever droppable_events flags, assign() must give those rows exactly 0.0.
    group = _group([
        (0, ["i0", "q0", "q1"], [1.0, 0.5], 0.3, 0.0),
        (1, ["i0", "q0", "q1"], [0.0, 0.5], 0.3, 0.0),
    ])
    assigner = get_credit_assigner("per_event_grpo")
    drop = assigner.droppable_events(group)
    out = assigner.assign(CreditContext([group]))
    for sr in group.step_rows:
        if sr.event_key in drop:
            assert out[sr.row_index] == 0.0, f"{sr.event_key} flagged droppable but advantage != 0"


# --------------------------------------------------------------------------- #
# multiple prompt groups in one batch stay independent
# --------------------------------------------------------------------------- #
def test_multiple_groups_independent():
    g1 = _group([(0, ["q0"], [1.0], 1.0, 0.0), (1, ["q0"], [0.0], 0.0, 0.0)])
    # second group: shift row_index space so handles don't collide
    g2 = SiblingGroup(
        prompt_uid="p2",
        rollouts={
            10: RolloutSignals(idx=10, prompt_uid="p2", event_keys=["q0"], per_qa_f1=[0.5], episode_advantage=2.0),
            11: RolloutSignals(idx=11, prompt_uid="p2", event_keys=["q0"], per_qa_f1=[0.5], episode_advantage=-2.0),
        },
        step_rows=[StepRow(row_index=100, idx=10, event_key="q0"), StepRow(row_index=101, idx=11, event_key="q0")],
    )
    out = get_credit_assigner("episode_broadcast").assign(CreditContext([g1, g2]))
    assert out[100] == 2.0 and out[101] == -2.0
    # per_event for g1's q0 normalizes 1.0 vs 0.0
    out2 = get_credit_assigner("per_event_grpo").assign(CreditContext([g1, g2]))
    assert out2[0] > 0 and out2[1] < 0
