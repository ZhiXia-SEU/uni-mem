"""Direct tests for uni_mem.rl.credit — row-drop planner + advantage-replay.

拆迁来源（旧包留守测试的 next 侧镜像，逻辑逐字节等价、import 全部改指
``uni_mem.rl.credit``）：
  - tests/test_credit_drop.py   -> plan_row_drop / DropStats 纯用例 +
    per_event_conditional.droppable_events -> plan_row_drop 接线用例
  - tests/test_credit_replay.py -> replay 序列化往返 / replay==online assign
    一致性 / 指标正确性 / report 构建用例

未搬用例及原因（credit_patch / pack 专属，留守旧包 tests/）：
  - test_credit_drop.py 的 Phase F loss-agg guard 5 例
    （test_drop_guard_*）—— 依赖 rl4memory.rl.credit_patch._check_drop_loss_agg_guard。
  - test_credit_replay.py 的 dump-hook null-regression 4 例
    （test_dump_hook_*）—— 依赖 rl4memory.rl.credit_patch._maybe_dump_context；
    next 侧 dump hook 是 trainer/credit_dump.py，由
    uni_mem/tests/test_credit_dump.py 直接覆盖。
"""
from __future__ import annotations

import json
import math
import os

import pytest

from uni_mem.rl.credit import (
    CreditContext,
    RolloutSignals,
    SiblingGroup,
    StepRow,
    get_credit_assigner,
    plan_row_drop,
)
from uni_mem.rl.credit import replay


# =========================================================================== #
# Part 1 — row-drop planner (uni_mem/rl/credit/drop.py)
#
# Pure Python — verifies the two load-bearing invariants of hard-dropping
# zero-advantage event rows: last-step rows are never dropped, and repeat_counts
# is rewritten to match the surviving rows in episode-major order.
# =========================================================================== #

# --------------------------------------------------------------------------- #
# helpers — build row-aligned arrays for a batch of episodes.
# --------------------------------------------------------------------------- #
def _rows(episodes):
    """episodes: list of (idx, uid, [(event_type, event_index, is_last), ...]).

    Returns the five row-aligned lists in episode-major order, as the DataProto's
    non_tensor_batch would hold them.
    """
    idxs, uids, ets, eis, last = [], [], [], [], []
    for idx, uid, steps in episodes:
        for et, ei, is_last in steps:
            idxs.append(idx)
            uids.append(uid)
            ets.append(et)
            eis.append(ei)
            last.append(is_last)
    return idxs, uids, ets, eis, last


def _plan(episodes, droppable_by_uid):
    idxs, uids, ets, eis, last = _rows(episodes)
    return plan_row_drop(
        idxs=idxs,
        uids=uids,
        event_types=ets,
        event_indices=eis,
        is_last_step=last,
        droppable_by_uid=droppable_by_uid,
    )


# --------------------------------------------------------------------------- #
# nothing droppable -> identity
# --------------------------------------------------------------------------- #
def test_no_droppable_keeps_everything():
    episodes = [
        (0, "p", [("ingest", 0, False), ("query", 0, True)]),
        (1, "p", [("ingest", 0, False), ("query", 0, True)]),
    ]
    keep, counts, stats = _plan(episodes, droppable_by_uid={})
    assert keep == [0, 1, 2, 3]
    assert counts == [2, 2]
    assert stats.dropped_rows == 0
    assert stats.kept_rows == 4
    assert stats.episodes == 2


# --------------------------------------------------------------------------- #
# drops dead ingest rows, rewrites counts
# --------------------------------------------------------------------------- #
def test_drops_dead_ingest_rows():
    # i0 droppable for uid "p"; episode 0 has 2 ingest rows + 1 query (last).
    episodes = [
        (0, "p", [("ingest", 0, False), ("ingest", 0, False), ("query", 0, True)]),
        (1, "p", [("ingest", 0, False), ("query", 0, True)]),
    ]
    keep, counts, stats = _plan(episodes, droppable_by_uid={"p": {"i0"}})
    # rows 0,1 dropped (ep0 ingest), row 3 dropped (ep1 ingest); queries kept.
    assert keep == [2, 4]
    assert counts == [1, 1]
    assert stats.dropped_rows == 3
    assert stats.kept_rows == 2


# --------------------------------------------------------------------------- #
# last-step guard — never drop a last step even if its event is droppable
# --------------------------------------------------------------------------- #
def test_last_step_never_dropped():
    # The whole episode is one droppable event, and its final step is last.
    episodes = [
        (0, "p", [("query", 0, False), ("query", 0, True)]),
    ]
    keep, counts, stats = _plan(episodes, droppable_by_uid={"p": {"q0"}})
    assert keep == [1]               # only the last step survives
    assert counts == [1]             # episode never zeroed
    assert stats.dropped_rows == 1
    assert stats.dropped_last_step_saved == 1  # last-step row would've been dropped by event


def test_every_episode_keeps_at_least_one_row():
    # All events droppable across both episodes; each must retain its last step.
    episodes = [
        (0, "p", [("ingest", 0, False), ("query", 0, True)]),
        (1, "p", [("ingest", 0, False), ("ingest", 1, False), ("query", 0, True)]),
    ]
    keep, counts, stats = _plan(episodes, droppable_by_uid={"p": {"i0", "i1", "q0"}})
    assert counts == [1, 1]
    assert all(c >= 1 for c in counts)
    # kept rows are exactly the two last steps
    assert keep == [1, 4]


# --------------------------------------------------------------------------- #
# per-uid droppable sets are independent across prompt groups
# --------------------------------------------------------------------------- #
def test_droppable_is_per_uid():
    # i0 droppable only for uid "a"; uid "b"'s i0 rows are kept.
    episodes = [
        (0, "a", [("ingest", 0, False), ("query", 0, True)]),
        (1, "b", [("ingest", 0, False), ("query", 0, True)]),
    ]
    keep, counts, stats = _plan(episodes, droppable_by_uid={"a": {"i0"}})
    assert keep == [1, 2, 3]   # ep0 ingest dropped; ep1 (uid b) ingest kept
    assert counts == [1, 2]


# --------------------------------------------------------------------------- #
# repeat_counts ordering matches idx-sorted episode order, sums to kept rows
# --------------------------------------------------------------------------- #
def test_repeat_counts_order_and_sum():
    episodes = [
        (0, "p", [("ingest", 0, False), ("ingest", 1, False), ("query", 0, True)]),
        (1, "p", [("ingest", 0, False), ("query", 0, True), ("query", 1, True)]),
    ]
    keep, counts, stats = _plan(episodes, droppable_by_uid={"p": {"i0"}})
    # ep0: drop i0 (row0), keep i1 + q0 -> 2;  ep1: drop i0 (row3), keep q0,q1 -> 2
    assert counts == [2, 2]
    assert sum(counts) == len(keep) == stats.kept_rows
    assert len(counts) == stats.episodes == 2


# --------------------------------------------------------------------------- #
# guards
# --------------------------------------------------------------------------- #
def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        plan_row_drop(
            idxs=[0, 0],
            uids=["p"],            # too short
            event_types=["ingest", "query"],
            event_indices=[0, 0],
            is_last_step=[False, True],
            droppable_by_uid={},
        )


def test_empty_batch():
    keep, counts, stats = plan_row_drop(
        idxs=[], uids=[], event_types=[], event_indices=[], is_last_step=[],
        droppable_by_uid={"p": {"i0"}},
    )
    assert keep == []
    assert counts == []
    assert stats.total_rows == 0 and stats.episodes == 0


# --------------------------------------------------------------------------- #
# drop takes effect on ingest events (per_event_conditional).
# With real ingest attribution, a constant-across-siblings ingest event is
# droppable; its rows are planned out while every last-step query row survives.
# --------------------------------------------------------------------------- #
def _cond_group(specs):
    rollouts, rows, rid = {}, [], 0
    for s in specs:
        idx, eks = s["idx"], s["event_keys"]
        rollouts[idx] = RolloutSignals(
            idx=idx, prompt_uid="p", event_keys=list(eks),
            per_qa_W=list(s.get("W", [])), per_qa_A=list(s.get("A", [])),
            per_qa_category=list(s.get("category", [])),
            per_qa_evidence_chunks=list(s.get("evidence_chunks", [])),
            per_qa_retrieved_chunks=list(s.get("retrieved_chunks", [])),
        )
        for ek in eks:
            rows.append(StepRow(row_index=rid, idx=idx, event_key=ek))
            rid += 1
    return SiblingGroup(prompt_uid="p", rollouts=rollouts, step_rows=rows)


def test_drop_on_ingest_plans_out_constant_ingest_rows():
    # Both siblings ace the QA (W∧R∧A constant) → ingest i0 is a constant group →
    # droppable. Feed that droppable set into plan_row_drop and confirm the ingest
    # rows are dropped while each rollout's last-step query row survives.
    group = _cond_group([
        {"idx": 0, "event_keys": ["i0", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0]]},
        {"idx": 1, "event_keys": ["i0", "q0"], "W": [1.0], "A": [1.0],
         "category": [1], "evidence_chunks": [[0]], "retrieved_chunks": [[0]]},
    ])
    droppable = get_credit_assigner("per_event_conditional").droppable_events(group)
    assert "i0" in droppable and "q0" not in droppable

    episodes = [
        (0, "p", [("ingest", 0, False), ("query", 0, True)]),
        (1, "p", [("ingest", 0, False), ("query", 0, True)]),
    ]
    keep, counts, stats = _plan(episodes, droppable_by_uid={"p": set(droppable)})
    # ingest rows (0, 2) dropped; query last-step rows (1, 3) kept.
    assert keep == [1, 3]
    assert counts == [1, 1]
    assert stats.dropped_rows == 2


# =========================================================================== #
# Part 2 — offline advantage-replay harness (uni_mem.rl.credit.replay)
#
# Pure Python — no rllm/torch. Covers three contracts:
#   1. serialization round-trip: synthetic ctx -> dump -> load is field-equivalent
#   2. replay consistency: replay's per-row advantage == online assign(ctx) (no bias)
#   3. metric correctness: zero-variance ratio + query-adv↔R correlation on known data
# =========================================================================== #

# --------------------------------------------------------------------------- #
# builders — mirror the strategy tests so synthetic ctx matches the real
# RolloutSignals shape the seam produces.
# --------------------------------------------------------------------------- #
def _retrieval_group(specs, uid="p", rid_start=0):
    """specs: (idx, event_keys, evidence_chunks, retrieved_chunks, ep_adv).

    One step row per (rollout, event_key); row_index a running int from rid_start.
    """
    rollouts = {}
    rows = []
    rid = rid_start
    for idx, event_keys, ev, rt, ep_adv in specs:
        rollouts[idx] = RolloutSignals(
            idx=idx,
            prompt_uid=uid,
            event_keys=list(event_keys),
            per_qa_evidence_chunks=list(ev),
            per_qa_retrieved_chunks=list(rt),
            episode_advantage=ep_adv,
        )
        for ek in event_keys:
            rows.append(StepRow(row_index=rid, idx=idx, event_key=ek))
            rid += 1
    return SiblingGroup(prompt_uid=uid, rollouts=rollouts, step_rows=rows)


def _f1_group(specs, uid="p", rid_start=0):
    """specs: (idx, event_keys, per_qa_f1, episode_reward, episode_advantage)."""
    rollouts = {}
    rows = []
    rid = rid_start
    for idx, event_keys, f1, ep_r, ep_adv in specs:
        rollouts[idx] = RolloutSignals(
            idx=idx,
            prompt_uid=uid,
            event_keys=list(event_keys),
            per_qa_f1=list(f1),
            episode_reward=ep_r,
            episode_advantage=ep_adv,
        )
        for ek in event_keys:
            rows.append(StepRow(row_index=rid, idx=idx, event_key=ek))
            rid += 1
    return SiblingGroup(prompt_uid=uid, rollouts=rollouts, step_rows=rows)


def _tuple_handle_group():
    """A group whose row_index handles are (tag, i) tuples — the real seam shape."""
    rollouts = {
        0: RolloutSignals(idx=0, prompt_uid="p", per_qa_evidence_chunks=[[0]],
                          per_qa_retrieved_chunks=[[0]], per_qa_A=[1.0], episode_advantage=1.5),
        1: RolloutSignals(idx=1, prompt_uid="p", per_qa_evidence_chunks=[[0]],
                          per_qa_retrieved_chunks=[[7]], per_qa_A=[0.0], episode_advantage=-1.5),
    }
    rows = [
        StepRow(row_index=("other", 0), idx=0, event_key="i0"),
        StepRow(row_index=("last", 0), idx=0, event_key="q0"),
        StepRow(row_index=("other", 1), idx=1, event_key="i0"),
        StepRow(row_index=("last", 1), idx=1, event_key="q0"),
    ]
    return SiblingGroup(prompt_uid="p", rollouts=rollouts, step_rows=rows)


def _signals_equal(a: RolloutSignals, b: RolloutSignals) -> bool:
    return all(getattr(a, f) == getattr(b, f) for f in replay._SIGNAL_FIELDS)


def _groups_equal(a: SiblingGroup, b: SiblingGroup) -> bool:
    if a.prompt_uid != b.prompt_uid:
        return False
    if set(a.rollouts) != set(b.rollouts):
        return False
    if not all(_signals_equal(a.rollouts[k], b.rollouts[k]) for k in a.rollouts):
        return False
    ar = [(sr.row_index, sr.idx, sr.event_key) for sr in a.step_rows]
    br = [(sr.row_index, sr.idx, sr.event_key) for sr in b.step_rows]
    return ar == br


# --------------------------------------------------------------------------- #
# 1. serialization round-trip
# --------------------------------------------------------------------------- #
def test_group_dict_roundtrip_int_handles():
    g = _retrieval_group([
        (0, ["i0", "q0", "q1"], [[0], [1]], [[0], [9]], 1.5),
        (1, ["i0", "q0", "q1"], [[0], [1]], [[7], [1]], -1.5),
    ])
    g2 = replay.group_from_dict(replay.group_to_dict(g))
    assert _groups_equal(g, g2)


def test_group_dict_roundtrip_tuple_handles():
    # row_index = (tag, i) tuples must survive JSON (which has no tuple type).
    g = _tuple_handle_group()
    d = replay.group_to_dict(g)
    # JSON-encode/decode to prove it's actually JSON-safe, not just dict-safe.
    g2 = replay.group_from_dict(json.loads(json.dumps(d)))
    assert _groups_equal(g, g2)
    assert all(isinstance(sr.row_index, tuple) for sr in g2.step_rows)


def test_group_dict_roundtrip_phase_d_signals():
    # per_qa_W / per_qa_category (Phase D) must persist + round-trip through the
    # buffer so the offline (a)-(d) validation can read W/category. None entries in
    # per_qa_W survive JSON (null) intact.
    g = _retrieval_group([(0, ["q0", "q1"], [[0], [1]], [[0], [1]], 0.0)])
    g.rollouts[0].per_qa_W = [1.0, None]
    g.rollouts[0].per_qa_category = [1, 3]
    g2 = replay.group_from_dict(json.loads(json.dumps(replay.group_to_dict(g))))
    assert g2.rollouts[0].per_qa_W == [1.0, None]
    assert g2.rollouts[0].per_qa_category == [1, 3]
    assert "per_qa_W" in replay._SIGNAL_FIELDS
    assert "per_qa_category" in replay._SIGNAL_FIELDS


def test_dump_load_context_roundtrip(tmp_path):
    ctx = CreditContext(groups=[
        _retrieval_group([
            (0, ["i0", "q0"], [[0]], [[0]], 1.5),
            (1, ["i0", "q0"], [[0]], [[7]], -1.5),
        ]),
        _tuple_handle_group(),
    ])
    path = str(tmp_path / "ctx_0.jsonl")
    replay.dump_context(ctx, path)
    assert os.path.isfile(path)
    assert not os.path.exists(path + ".tmp")  # atomic rename cleaned up
    loaded = replay.load_context(path)
    assert len(loaded.groups) == len(ctx.groups)
    for a, b in zip(ctx.groups, loaded.groups):
        assert _groups_equal(a, b)


def test_per_qa_retrieved_dropped_by_default(tmp_path):
    g = _retrieval_group([(0, ["q0"], [[0]], [[0]], 0.0)])
    g.rollouts[0].per_qa_retrieved = [{"id": "m1", "memory": "big raw dict"}]
    # default: dropped
    d = replay.group_to_dict(g)
    assert "per_qa_retrieved" not in d["rollouts"]["0"]
    # gated on: kept
    d2 = replay.group_to_dict(g, include_retrieved=True)
    assert d2["rollouts"]["0"]["per_qa_retrieved"] == [{"id": "m1", "memory": "big raw dict"}]
    g2 = replay.group_from_dict(d2)
    assert g2.rollouts[0].per_qa_retrieved == [{"id": "m1", "memory": "big raw dict"}]


def test_load_buffer_flattens_multiple_files(tmp_path):
    ctx1 = CreditContext(groups=[_retrieval_group([(0, ["q0"], [[0]], [[0]], 0.0)])])
    ctx2 = CreditContext(groups=[
        _retrieval_group([(0, ["q0"], [[0]], [[0]], 0.0)]),
        _retrieval_group([(0, ["q0"], [[0]], [[0]], 0.0)]),
    ])
    replay.dump_context(ctx1, str(tmp_path / "a.jsonl"))
    replay.dump_context(ctx2, str(tmp_path / "b.jsonl"))
    groups = replay.load_buffer(replay.resolve_buffer_paths(str(tmp_path)))
    assert len(groups) == 3


# --------------------------------------------------------------------------- #
# 2. replay consistency — replay output == online assign(ctx), per row, per strat.
# --------------------------------------------------------------------------- #
def _online_assign(group, strategy):
    return get_credit_assigner(strategy).assign(CreditContext(groups=[group]))


def test_replay_matches_online_assign_all_strategies(tmp_path):
    # Mixed buffer: a retrieval group (R signal) + an f1 group (per_event_grpo split).
    ctx = CreditContext(groups=[
        _retrieval_group([
            (0, ["i0", "q0", "q1"], [[0], [1]], [[0], [9]], 1.5),
            (1, ["i0", "q0", "q1"], [[0], [1]], [[7], [1]], -1.5),
        ]),
        _f1_group([
            (10, ["q0", "q1"], [1.0, 0.0], 0.5, 0.0),
            (11, ["q0", "q1"], [0.0, 1.0], 0.5, 0.0),
        ], uid="p2", rid_start=100),
    ])
    path = str(tmp_path / "ctx.jsonl")
    replay.dump_context(ctx, path)
    groups = replay.load_buffer([path])

    for strat in replay._default_strategies():
        rep = replay.replay_strategy(groups, strat)
        for gi, group in enumerate(groups):
            online = _online_assign(group, strat)
            replayed = rep["by_group"][gi]
            assert online == replayed, f"{strat} group {gi} replay != online assign"


def test_replay_consistency_after_disk_roundtrip_tuple_handles(tmp_path):
    # Tuple (tag, i) handles must replay identically after a disk round-trip.
    ctx = CreditContext(groups=[_tuple_handle_group()])
    path = str(tmp_path / "ctx.jsonl")
    replay.dump_context(ctx, path)
    groups = replay.load_buffer([path])
    rep = replay.replay_strategy(groups, "per_event_retrieval")
    online = _online_assign(ctx.groups[0], "per_event_retrieval")
    assert rep["by_group"][0] == online


# --------------------------------------------------------------------------- #
# 3. metric correctness on known synthetic data
# --------------------------------------------------------------------------- #
def test_query_advantage_correlates_with_recall_positive():
    # Many groups where the higher-recall sibling gets the higher advantage. Pearson
    # of (query advantage, R) under per_event_retrieval must be strongly positive —
    # the offline form of the Phase-C "query adv strongly correlates with R" check.
    groups = []
    for i in range(6):
        groups.append(_retrieval_group([
            (0, ["q0"], [[0, 1]], [[0, 1]], 0.0),   # recall 1.0
            (1, ["q0"], [[0, 1]], [[0]], 0.0),       # recall 0.5
        ], uid=f"p{i}", rid_start=i * 10))
    rep = replay.analyze_strategy(groups, "per_event_retrieval")
    corr = rep["query_correlations"]["R"]
    assert corr["n"] == 12
    assert corr["pearson"] is not None and corr["pearson"] > 0.99


def test_broadcast_query_correlation_with_recall_is_none_or_weak():
    # episode_broadcast ignores R (every row = A_ep), so query adv has no relation to
    # recall. With A_ep constant per sibling and R varying, corr is defined but ~0,
    # or None if A_ep is constant across the sample.
    groups = [_retrieval_group([
        (0, ["q0"], [[0, 1]], [[0, 1]], 0.5),
        (1, ["q0"], [[0, 1]], [[0]], 0.5),
    ], uid="p0")]
    rep = replay.analyze_strategy(groups, "episode_broadcast")
    # broadcast gives both rows 0.5 -> constant adv -> pearson undefined (None)
    assert rep["query_correlations"]["R"]["pearson"] is None


def test_zero_variance_ratio_ingest_vs_query():
    # per_event_retrieval: ingest = broadcast (A_ep differs ±1.5 -> NOT zero), query
    # recall differs (1.0 vs 0.0 -> nonzero adv -> NOT zero). So 0% zero-variance.
    groups = [_retrieval_group([
        (0, ["i0", "q0"], [[0]], [[0]], 1.5),
        (1, ["i0", "q0"], [[0]], [[7]], -1.5),
    ])]
    zv = replay.analyze_strategy(groups, "per_event_retrieval")["zero_variance_events"]
    assert zv["ingest"]["total"] == 1 and zv["ingest"]["zero"] == 0
    assert zv["query"]["total"] == 1 and zv["query"]["zero"] == 0

    # Now make recall identical across siblings -> query GRPO is all-zero -> counted.
    groups2 = [_retrieval_group([
        (0, ["i0", "q0"], [[0]], [[0]], 0.0),
        (1, ["i0", "q0"], [[0]], [[0]], 0.0),
    ])]
    zv2 = replay.analyze_strategy(groups2, "per_event_retrieval")["zero_variance_events"]
    assert zv2["query"]["zero"] == 1  # constant recall -> zero advantage
    assert zv2["ingest"]["zero"] == 1  # A_ep both 0.0 -> zero too


def test_pearson_and_distribution_primitives():
    assert replay._pearson([1, 2, 3], [2, 4, 6]) is not None
    assert math.isclose(replay._pearson([1, 2, 3], [2, 4, 6]), 1.0, abs_tol=1e-9)
    assert math.isclose(replay._pearson([1, 2, 3], [6, 4, 2]), -1.0, abs_tol=1e-9)
    assert replay._pearson([1, 1, 1], [2, 4, 6]) is None  # constant -> undefined
    assert replay._pearson([5.0], [3.0]) is None           # n<2 -> undefined
    d = replay._distribution([0.0, 1.0, 2.0, 3.0, 4.0])
    assert d["n"] == 5 and math.isclose(d["mean"], 2.0) and math.isclose(d["p50"], 2.0)


def test_cross_strategy_divergence_identical_is_zero(tmp_path):
    # episode_redistribute with mock w≡1 == episode_broadcast -> zero divergence.
    groups = [_f1_group([
        (0, ["i0", "q0", "q1"], [0.4, 0.6], 0.5, 1.5),
        (1, ["i0", "q0", "q1"], [0.1, 0.2], 0.15, -1.5),
    ])]
    report = replay.build_report(groups, ["episode_broadcast", "episode_redistribute"])
    div = report["cross_strategy_divergence"]["episode_broadcast__vs__episode_redistribute"]
    assert math.isclose(div["mean_abs_diff"], 0.0, abs_tol=1e-12)


def test_cross_strategy_divergence_nonzero_when_strategies_differ():
    # per_event_retrieval vs broadcast must diverge on query rows.
    groups = [_retrieval_group([
        (0, ["i0", "q0"], [[0]], [[0]], 1.5),
        (1, ["i0", "q0"], [[0]], [[7]], -1.5),
    ])]
    report = replay.build_report(groups, ["episode_broadcast", "per_event_retrieval"])
    div = report["cross_strategy_divergence"]["episode_broadcast__vs__per_event_retrieval"]
    assert div["mean_abs_diff"] > 0.0


def test_build_report_shape_and_render():
    groups = [_retrieval_group([
        (0, ["i0", "q0"], [[0]], [[0]], 1.5),
        (1, ["i0", "q0"], [[0]], [[7]], -1.5),
    ])]
    report = replay.build_report(groups, replay._default_strategies())
    assert report["buffer"]["n_groups"] == 1
    assert report["buffer"]["n_ingest_events"] == 1
    assert report["buffer"]["n_query_events"] == 1
    assert set(report["strategies"]) == set(replay._default_strategies())
    # _by_group must be stripped before returning (JSON-serializable)
    for rep in report["strategies"].values():
        assert "_by_group" not in rep
    json.dumps(report)  # must not raise
    text = replay.render_report(report)
    assert "advantage-replay report" in text and "per_event_retrieval" in text
