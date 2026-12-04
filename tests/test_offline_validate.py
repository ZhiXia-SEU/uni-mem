"""Unit tests for the offline (a)-(d) credit-label validation harness.

Pure Python — synthetic SiblingGroups with known W/R/A/F1/category, asserting the
report numbers are exactly right. Mirrors test_credit_replay's builders.
"""
from __future__ import annotations

from uni_mem.rl.credit import RolloutSignals, SiblingGroup, StepRow
from uni_mem.rl.credit import offline_validate as ov


def _group(specs, uid="p"):
    """specs: (idx, [(qa_index, evidence_chunks, retrieved_chunks, W, A, f1, em, cat)]).

    Builds one query step row per qa_index. ingest rows omitted (the validator
    skips them). evidence/retrieved drive the R recall; W/A/f1/em/cat are direct.
    """
    rollouts = {}
    rows = []
    rid = 0
    for idx, qas in specs:
        n = (max(q[0] for q in qas) + 1) if qas else 0
        ev = [[] for _ in range(n)]
        rt = [[] for _ in range(n)]
        W = [None] * n
        A = [None] * n
        f1 = [0.0] * n
        em = [0.0] * n
        cat = [0] * n
        eks = []
        for qi, e, r, w, a, ff, ee, cc in qas:
            ev[qi] = list(e)
            rt[qi] = list(r)
            W[qi] = w
            A[qi] = a
            f1[qi] = ff
            em[qi] = ee
            cat[qi] = cc
            eks.append(f"q{qi}")
        rollouts[idx] = RolloutSignals(
            idx=idx, prompt_uid=uid, event_keys=eks,
            per_qa_evidence_chunks=ev, per_qa_retrieved_chunks=rt,
            per_qa_W=W, per_qa_A=A, per_qa_f1=f1, per_qa_em=em, per_qa_category=cat,
        )
        for ek in eks:
            rows.append(StepRow(row_index=rid, idx=idx, event_key=ek))
            rid += 1
    return SiblingGroup(prompt_uid=uid, rollouts=rollouts, step_rows=rows)


def test_per_qa_records_flatten_and_recall():
    # one rollout, two QAs: q0 hit (retrieved∩evidence), q1 miss.
    g = _group([(0, [
        (0, [0], [0], 1.0, 1.0, 0.9, 1.0, 1),
        (1, [1], [5], 0.0, 0.0, 0.1, 0.0, 2),
    ])])
    recs = ov.per_qa_records([g])
    assert len(recs) == 2
    r0 = next(r for r in recs if r["qa_index"] == 0)
    r1 = next(r for r in recs if r["qa_index"] == 1)
    assert r0["recall"] == 1.0 and r0["R_hit"] is True and r0["W"] == 1.0 and r0["category"] == 1
    assert r1["recall"] == 0.0 and r1["R_hit"] is False and r1["W"] == 0.0


def test_a_separability_gap_and_correlation():
    # A=1 rows have high F1, A=0 rows low F1 → positive gap + positive correlation.
    g = _group([(0, [
        (0, [0], [0], 1.0, 1.0, 0.9, 1.0, 1),
        (1, [0], [0], 1.0, 0.0, 0.1, 0.0, 1),
    ])])
    rep = ov.report_a_separability(ov.per_qa_records([g]))
    assert rep["n_paired"] == 2 and rep["n_A1"] == 1 and rep["n_A0"] == 1
    assert rep["f1_given_A1"] == 0.9 and rep["f1_given_A0"] == 0.1
    assert abs(rep["f1_gap"] - 0.8) < 1e-9
    assert rep["pearson_A_F1"] == 1.0  # perfectly aligned 2-point series


def test_c_stage_predicts_a_confusion():
    # build a confusion: WR∧A (tp), WR∧¬A (fp), ¬WR∧A (fn), ¬WR∧¬A (tn).
    g = _group([(0, [
        (0, [0], [0], 1.0, 1.0, 0, 0, 1),  # W=1,R=1,A=1 → tp
        (1, [0], [0], 1.0, 0.0, 0, 0, 1),  # W=1,R=1,A=0 → fp
        (2, [0], [9], 1.0, 1.0, 0, 0, 1),  # W=1,R=0,A=1 → fn (not WR)
        (3, [0], [9], 0.0, 0.0, 0, 0, 1),  # W=0,R=0,A=0 → tn
    ])])
    rep = ov.report_c_stage_predicts_a(ov.per_qa_records([g]))
    assert (rep["tp"], rep["fp"], rep["fn"], rep["tn"]) == (1, 1, 1, 1)
    assert rep["precision_WR_for_A"] == 0.5
    assert rep["recall_WR_for_A"] == 0.5
    assert rep["accuracy"] == 0.5


def test_d_noise_floor_by_category():
    # cat 1: one WR∧A, one WR∧¬A → ratio 0.5. cat 2: one WR∧¬A → ratio 1.0.
    g = _group([(0, [
        (0, [0], [0], 1.0, 1.0, 0, 0, 1),  # WR, A → not in residual
        (1, [0], [0], 1.0, 0.0, 0, 0, 1),  # WR, ¬A → residual (cat 1)
        (2, [0], [0], 1.0, 0.0, 0, 0, 2),  # WR, ¬A → residual (cat 2)
        (3, [0], [9], 1.0, 0.0, 0, 0, 2),  # not WR (R miss) → excluded from bucket
    ])])
    rep = ov.report_d_noise_floor_by_category(ov.per_qa_records([g]))
    assert rep["1"]["wr_total"] == 2 and rep["1"]["wr_not_a"] == 1 and rep["1"]["ratio"] == 0.5
    assert rep["2"]["wr_total"] == 1 and rep["2"]["wr_not_a"] == 1 and rep["2"]["ratio"] == 1.0
    assert rep["overall"]["wr_total"] == 3 and rep["overall"]["wr_not_a"] == 2


def test_none_signals_excluded_from_reports():
    # W=None (unmeasured) rows must NOT enter the W∧R confusion / residual.
    g = _group([(0, [
        (0, [0], [0], None, 1.0, 0.9, 1.0, 1),  # W unmeasured → excluded from (c)/(d)
        (1, [0], [0], 1.0, 1.0, 0.9, 1.0, 1),   # measured
    ])])
    recs = ov.per_qa_records([g])
    c = ov.report_c_stage_predicts_a(recs)
    assert c["n"] == 1  # only the measured row
    cov = ov.report_coverage(recs)
    assert cov["W"]["n"] == 1 and cov["A"]["n"] == 2


def test_spot_check_sample_is_stratified_and_deterministic():
    g = _group([(0, [
        (i, [0], [0], 1.0, 1.0, 0, 0, (i % 3) + 1) for i in range(9)
    ])])
    recs = ov.per_qa_records([g])
    s1 = ov.spot_check_sample(recs, n=3)
    s2 = ov.spot_check_sample(recs, n=3)
    assert len(s1) == 3
    # deterministic
    assert [r["qa_index"] for r in s1] == [r["qa_index"] for r in s2]
    # stratified: 3 categories, first 3 picks hit each category once (round-robin)
    assert {r["category"] for r in s1} == {1, 2, 3}


def test_score_human_agreement_hook():
    g = _group([(0, [
        (0, [0], [0], 1.0, 1.0, 0, 0, 1),
        (1, [0], [9], 0.0, 0.0, 0, 0, 1),
    ])])
    recs = ov.per_qa_records([g])
    # human agrees with machine on q0's W, disagrees on q1's R.
    labels = {
        (0, 0, 0): {"W": 1, "R": 1},   # machine W=1 (agree), R_hit True (agree)
        (0, 0, 1): {"W": 0, "R": 1},   # machine W=0 (agree), R_hit False (DISAGREE)
    }
    out = ov.score_human_agreement(recs, labels)
    assert out["W"]["n"] == 2 and out["W"]["agree"] == 2 and out["W"]["rate"] == 1.0
    assert out["R"]["n"] == 2 and out["R"]["agree"] == 1 and out["R"]["rate"] == 0.5


def test_build_report_renders():
    g = _group([(0, [(0, [0], [0], 1.0, 1.0, 0.9, 1.0, 1)])])
    rep = ov.build_validation_report([g], sample_n=5)
    assert rep["buffer"]["n_qa_records"] == 1
    txt = ov.render_validation_report(rep)
    assert "offline credit-label validation" in txt
    assert "(d) W" in txt
