"""Reward for the memory-augmented multi-turn QA episode.

Phase 2 — full reward function:

- Apply :func:`extract_answer` to each predicted answer so wrappers like
  ``\\boxed{...}`` / ``**...**`` / chain-of-thought leakage don't dilute F1.
- Per-QA F1 / EM (max over reference answers if list).
- Average F1 / EM across the (sub-sampled) QA set, optionally skipping QAs
  whose ``category`` is in ``exclude_categories`` (mem0-aligned default
  drops cat=5 = adversarial; those QAs are unscorable by design).
- Format bonus, weight configurable via ``bonus_weight`` kwarg, granted only
  when the agent submitted at least num_qa answers AND the episode was not
  truncated by max_steps.
- ``reward = outcome + format_bonus + heuristic_bonus``, where ``outcome`` is
  ``avg_f1`` by default or ``avg_A_strict`` (judge verdicts summed over
  n_scored — unreached QAs count as 0, denominator parity with avg_f1) when
  ``use_judge_outcome=True`` (Phase A / B1 signal-flip, default OFF). The flip
  changes ONLY the reward's outcome anchor; ``per_qa_f1`` keeps its F1 meaning
  for ``report.build_eval_records``. ``per_qa_A`` / ``avg_A`` (diagnostic,
  over n_judged) ride the metadata regardless of the flag.
- ``is_correct = avg_em > 0.5`` — coarse logging signal.

Heuristic shaping (Path b, tmp3 §七③) — opt-in, default OFF (weights 0.0):
- ``write_bonus_weight``: subtract it when the agent wrote NO memory the whole
  episode (signal ``info["agentic_ingest_write_tool_calls"] == 0``). Boolean
  gate (>0), not per-write — so spamming create_memory earns nothing.
- ``write_cost_weight``: subtract ``weight × (num ingest write calls)`` — a
  PER-WRITE cost, the counter-gradient the boolean write_bonus lacks. Its point
  is to give GRPO a reason NOT to indiscriminately transcribe under an
  add-over-update / capture-everything prompt (v2_x): without any store-size or
  write cost the reward-consistent degenerate policy is "write everything".
  Default 0.0 = OFF (a bake param, hot-switchable per RL run without a re-bake).
  Absent write signal (structured/baseline) → 0 writes → 0 cost, like below.
- ``skip_penalty_weight``: subtract it when the agent submitted ZERO answers.
  Such episodes already have avg_f1≈0, so this only deepens the negative on a
  degenerate sample; a high-F1 episode always has answers, so it never fires.
- Additive + gated, never multiplicative: a multiplier would scale F1 too and
  break the "new≈old ±0.05" regression invariant on normal episodes.
- Degradation: when the write signal is ABSENT (structured/baseline paths,
  where writes are env-forced, not an RL decision) ``wrote_memory`` defaults to
  True → no penalty. The default-off weights mean existing callers are unchanged.

Metadata mirrors the fields rllm trainer / eval typically log plus the
extracted answers for SFT-data debugging. ``per_qa_f1`` / ``per_qa_em`` /
``extracted_answers`` are emitted at the **sampled-qa positional length**
(skipped QAs get 0.0 / "" placeholders) so downstream report builders that
align by index against ``task["qa_pairs"]`` keep working. ``raw_answers`` carries
the un-extracted prose answer at the same positional length (the REAL submitted
string even at excluded indices) so report.build_eval_records can set
EvalRecord.pred_raw and the LLM judge scores prose, not a date-collapsed token.
"""
from __future__ import annotations

from typing import Any, Iterable

from .._rllm_shim import RewardOutput
from ..utils.metrics import best_score, exact_match, extract_answer, f1_score

DEFAULT_FORMAT_BONUS = 0.05
DEFAULT_MAX_PRED_LEN = 200
DEFAULT_EXCLUDE_CATEGORIES: frozenset[int] = frozenset({5})
# Heuristic shaping weights default to 0.0 = OFF (opt-in via training yaml).
DEFAULT_WRITE_BONUS = 0.0
DEFAULT_WRITE_COST = 0.0
DEFAULT_SKIP_PENALTY = 0.0


def _to_int_category(raw: Any) -> int:
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if s.isdigit():
            return int(s)
    return 0


def memory_reward_fn(
    task_info: dict,
    action: Any,
    info: dict | None = None,
    *,
    bonus_weight: float = DEFAULT_FORMAT_BONUS,
    max_pred_len: int = DEFAULT_MAX_PRED_LEN,
    exclude_categories: Iterable[int] | None = None,
    write_bonus_weight: float = DEFAULT_WRITE_BONUS,
    write_cost_weight: float = DEFAULT_WRITE_COST,
    skip_penalty_weight: float = DEFAULT_SKIP_PENALTY,
    use_judge_outcome: bool = False,
) -> RewardOutput:
    qa_pairs = task_info.get("qa_pairs", []) or []
    answers = action if isinstance(action, list) else ([action] if action else [])
    excluded: set[int] = set(
        DEFAULT_EXCLUDE_CATEGORIES if exclude_categories is None else exclude_categories
    )

    # Per-QA retrieval evidence captured by the agentic env (parallel to
    # qa_pairs). May be shorter than qa_pairs if the episode truncated mid-QA;
    # we pad below so the emitted lists stay positionally aligned with per_qa_f1.
    # Absent (structured/baseline paths) → empty placeholders throughout.
    info = info or {}
    in_retrieved = info.get("qa_retrieved_memories") or []
    # Uncompacted twin of the above, present ONLY when the env ran with
    # stash_raw_retrieval on (eval/run_eval_search_quality.py). We keep the
    # ABSENT-vs-EMPTY distinction (None, not `or []`) so the emission below is
    # opt-in: on every default path the key is missing and the metadata dict is
    # byte-identical to before this passthrough existed.
    in_retrieved_raw = info.get("qa_retrieved_memories_raw")
    in_queries = info.get("qa_search_queries") or []
    in_top_k = info.get("qa_search_top_k") or []
    in_evid_chunks = info.get("qa_evidence_chunks") or []
    # Retrieval-side credit provenance (B2 / Phase B R probe), parallel to
    # qa_pairs: the ingest chunk(s) the QA's retrieval set actually surfaced
    # (recovered by joining retrieved memory ids back to their write-time
    # chunk_idx via a live-store get_all). Paired with qa_evidence_chunks, a
    # future retrieval-credit strategy computes R recall = |retrieved ∩ evidence|
    # / |evidence|. Absent on the structured/self-answer path → [].
    in_retr_chunks = info.get("qa_retrieved_chunks") or []
    # Reward-side graded-judge outcome A(q), parallel to qa_pairs. None entries
    # where no judge ran (no judge wired or excluded category). Absent on the
    # structured/self-answer path → [], so per_A stays all-None and avg_A=0.0.
    in_qa_A = info.get("qa_A") or []
    # Strict-W write-fidelity outcome W(q) (Phase D / B3), parallel to qa_pairs.
    # None entries where the probe didn't run (no probe wired, excluded category,
    # no gold, or a fail-soft). Absent on the structured/self-answer path → [], so
    # per_W stays all-None.
    in_qa_W = info.get("qa_W") or []
    # Answer-wrong localization verdict R(q), parallel to qa_pairs. None entries
    # where not measured (switch OFF / no judge / A≠0 / no gold / fail-soft). Absent
    # on the structured/self-answer path → [] so per_reanswer stays all-None.
    in_qa_reanswer = info.get("qa_reanswer") or []
    # Phased fixed-query localization verdict R_fixed(q), parallel to qa_pairs. None
    # where not measured. Absent on the unstructured/baseline path → [].
    in_qa_reanswer_fixed = info.get("qa_reanswer_fixed") or []

    def _at(seq: list, i: int):
        return seq[i] if i < len(seq) else None

    extracted: list[str] = []
    per_raw: list[str] = []
    per_f1: list[float] = []
    per_em: list[float] = []
    per_retrieved: list[list] = []
    per_retrieved_raw: list[list] = []
    per_queries: list[list] = []
    per_top_k: list[list] = []
    per_evid_chunks: list[list] = []
    per_retr_chunks: list[list] = []
    # A(q) per QA, full-length & index-aligned with per_f1. None = not judged
    # (no judge wired or excluded category); 1.0/0.0 = judged CORRECT/WRONG.
    per_A: list[float | None] = []
    # W(q) per QA, full-length & index-aligned with per_f1. None = unmeasured (no
    # probe wired, excluded category, no gold, or a fail-soft); 1.0/0.0 = the live
    # store does / does not hold a faithful memory for the gold answer. Carried but
    # unused by the shipped reward (Phase E consumes it for write-loop credit).
    per_W: list[float | None] = []
    # R(q) answer-wrong localization per QA, full-length & index-aligned with
    # per_f1. None = not measured; 1.0 = re-answer over the evidence-indexed memory
    # set got it right (retrieval fault); 0.0 = re-answer still failed (write
    # fault). Consumed only when the reanswer_localize switch is on (see
    # _judge_event_rewards); otherwise carried-but-unused.
    per_reanswer: list[float | None] = []
    # R_fixed(q): phased fixed-query localization verdict, full-length & index
    # aligned with per_f1 (the fixed path's sibling of per_reanswer). Consumed by
    # _judge_event_rewards_fixed under reanswer_localize.
    per_reanswer_fixed: list[float | None] = []
    # Category per QA, full-length & index-aligned with per_f1 (int; 0 when absent
    # or unparseable). Phase E's per-category noise-floor (cat 2/3/4 = multi-hop /
    # temporal / aggregation get no W∧R∧¬A exemption) reads this off RolloutSignals.
    per_category: list[int] = []
    scored_f1: list[float] = []
    scored_em: list[float] = []
    scored_A: list[float] = []
    n_skipped = 0
    # Abstain/empty predictions among ANSWERED scored QAs (unreached QAs are
    # num_questions - num_answered, not counted here). With the default
    # mem0-aligned answerer prompt ("commit to an answer, never say unknown") a
    # non-zero unknown count ≈ content-filter fallback hits (infra signal);
    # under strict_unknown_fallback it is the abstain rate that splits low
    # avg_A into "retrieval had nothing" vs "answerer misused evidence".
    n_pred_unknown = 0
    n_pred_empty = 0
    for i, qa in enumerate(qa_pairs):
        # Evidence is index-aligned with qa_pairs regardless of exclude status —
        # the agentic env runs a query event for every QA (incl. excluded cats in
        # eval) and stashes one entry each. Keep it full-length; never shorten.
        per_retrieved.append(list(_at(in_retrieved, i) or []))
        # Same full-length padding for the uncompacted twin. Built unconditionally
        # (cheap; empty when absent) but only EMITTED when the input key existed.
        per_retrieved_raw.append(list(_at(in_retrieved_raw or [], i) or []))
        per_queries.append(list(_at(in_queries, i) or []))
        per_top_k.append(list(_at(in_top_k, i) or []))
        # Owning ingest chunk(s) for this QA's evidence (write-side provenance).
        # Full-length like the lists above; empty when no evidence was ingestable
        # or on the structured/baseline path that passes no qa_evidence_chunks.
        per_evid_chunks.append(list(_at(in_evid_chunks, i) or []))
        # Owning ingest chunk(s) the QA's retrieval surfaced (retrieval-side
        # provenance). Full-length like the lists above; empty when nothing was
        # retrieved / joined, or on the structured path that passes no
        # qa_retrieved_chunks.
        per_retr_chunks.append(list(_at(in_retr_chunks, i) or []))
        # Raw (pre-extraction) prose answer, carried full-length like the evidence
        # lists above — the REAL submitted string even for excluded cats, so
        # report.build_eval_records can set EvalRecord.pred_raw and the LLM judge
        # can score real prose instead of the date-collapsed extract_answer form.
        raw = str(answers[i]) if i < len(answers) else ""
        per_raw.append(raw)
        cat = _to_int_category(qa.get("category"))
        # Category rides full-length & index-aligned regardless of exclude status
        # (carried for Phase E's per-category noise-floor). W(q) is nulled at
        # excluded indices below (like per_A), but always full-length.
        per_category.append(cat)
        w_val = _at(in_qa_W, i)
        r_val = _at(in_qa_reanswer, i)
        rf_val = _at(in_qa_reanswer_fixed, i)
        if cat in excluded:
            # Keep positional alignment with task["qa_pairs"] for downstream
            # report.build_eval_records — emit zero placeholders rather than
            # shrinking the list.
            extracted.append("")
            per_f1.append(0.0)
            per_em.append(0.0)
            per_A.append(None)  # not scored → None (distinct from judged-WRONG 0.0)
            per_W.append(None)  # not scored → None (the reward fn is the exclusion authority)
            per_reanswer.append(None)  # not scored → None (unmeasured ≠ 0)
            per_reanswer_fixed.append(None)
            n_skipped += 1
            continue
        gt = qa.get("answer", [])
        gt_list = gt if isinstance(gt, list) else [gt]
        pred = extract_answer(raw, max_length=max_pred_len)
        extracted.append(pred)
        if i < len(answers):
            norm_pred = pred.strip().lower().rstrip(".")
            if not norm_pred:
                n_pred_empty += 1
            elif norm_pred == "unknown":
                n_pred_unknown += 1
        f1 = best_score(pred, gt_list, scorer=f1_score)
        em = best_score(pred, gt_list, scorer=exact_match)
        per_f1.append(f1)
        per_em.append(em)
        scored_f1.append(f1)
        scored_em.append(em)
        # A(q): the env-computed graded-judge verdict at this position. May be
        # None even at a scored index (no judge wired, or env excluded it under a
        # different filter); only non-None verdicts feed the avg_A outcome.
        a_val = _at(in_qa_A, i)
        per_A.append(None if a_val is None else float(a_val))
        if a_val is not None:
            scored_A.append(float(a_val))
        # W(q): the env-computed strict-W verdict at this position (None when the
        # probe didn't run / fail-softed). Full-length, carried-but-unused.
        per_W.append(None if w_val is None else float(w_val))
        # R(q): answer-wrong localization verdict at this position. Full-length;
        # consumed only when reanswer_localize is on.
        per_reanswer.append(None if r_val is None else float(r_val))
        per_reanswer_fixed.append(None if rf_val is None else float(rf_val))

    # Diagnostic: how many routed WRONG-answer QAs went UNMEASURED for re-answer
    # (None → infra failure / no gold / switch off). Distinct from "reanswer judged
    # 0" — a None must not be read as a write-fault; the workflow excludes it from
    # the ingest contribution. Surface the count so it is visible, not silently 0.
    n_reanswer_unmeasured = sum(
        1
        for i in range(len(per_reanswer))
        if per_reanswer[i] is None and per_A[i] == 0.0 and (per_evid_chunks[i] if i < len(per_evid_chunks) else [])
    )

    n_scored = len(scored_f1)
    avg_f1 = sum(scored_f1) / n_scored if n_scored else 0.0
    avg_em = sum(scored_em) / n_scored if n_scored else 0.0
    # Mean graded-judge outcome over QAs that actually got a verdict — pure
    # DIAGNOSTIC (J-score monitoring curve, comparable to eval-judge protocol).
    # It does NOT drive the reward: its n_judged denominator drops QAs the
    # episode never reached, see avg_A_strict below.
    n_judged = len(scored_A)
    avg_A = sum(scored_A) / n_judged if n_judged else 0.0
    # Reward-side judge outcome with DENOMINATOR PARITY vs avg_f1: divide by
    # n_scored, so a QA the episode never reached (engine truncation / early
    # finish → per_A None at a scored index) counts as 0, exactly like its
    # pred="" F1 counterpart. Dividing by n_judged instead would let a
    # truncated episode that aced its first few QAs score ~1.0 — "answer few,
    # answer early, get cut off" would beat finishing the episode, and the
    # GRPO group baseline would be inflated by exactly the truncated siblings
    # that mask_truncated_samples only removes AFTER advantage computation.
    avg_A_strict = sum(scored_A) / n_scored if n_scored else 0.0

    truncated = bool((info or {}).get("truncated", False))
    answered_all = len(answers) >= len(qa_pairs) and len(qa_pairs) > 0
    bonus = bonus_weight if (answered_all and not truncated) else 0.0

    # Heuristic shaping (opt-in; weights default 0.0). Additive + gated so a
    # normal episode (wrote a memory AND answered) gets exactly zero offset.
    raw_write = (info or {}).get("agentic_ingest_write_tool_calls", None)
    # Absent signal → treat as "wrote" (no penalty): structured/baseline paths
    # have env-forced writes, not RL decisions, so penalising them would just add
    # a constant bias and break the regression invariant.
    wrote_memory = True if raw_write is None else (raw_write > 0)
    write_penalty = -write_bonus_weight if not wrote_memory else 0.0
    # Per-write cost: the counter-gradient to capture-everything write-spam.
    # num_writes = ingest write calls (0 when the signal is absent, so
    # structured/baseline paths pay nothing — same degradation as write_penalty).
    num_writes = int(raw_write) if raw_write is not None else 0
    write_cost = -write_cost_weight * num_writes
    skip_penalty = -skip_penalty_weight if len(answers) == 0 else 0.0
    heuristic_bonus = write_penalty + write_cost + skip_penalty

    # Outcome anchor (Phase A / B1): swap F1 for the graded-judge A(q) WITHOUT
    # touching per_qa_f1 (report.build_eval_records consumes it by index). When
    # use_judge_outcome is on we fail LOUD if there were scorable QAs but none got
    # a judge verdict — that means the judge wasn't wired where the flag promised
    # it would be, and silently falling back to F1 would corrupt the signal source
    # the run was configured to optimize.
    if use_judge_outcome:
        if n_scored > 0 and n_judged == 0:
            raise ValueError(
                "use_judge_outcome=True but no QA received a judge verdict "
                f"(n_scored={n_scored}, n_judged=0). The reward judge is not wired "
                "into the env — refusing to silently fall back to F1."
            )
        outcome = avg_A_strict
    else:
        outcome = avg_f1

    reward = outcome + bonus + heuristic_bonus

    metadata: dict[str, Any] = {
        "avg_f1": avg_f1,
        "avg_em": avg_em,
        # Mean graded-judge outcome + per-QA verdicts (None where unjudged),
        # index-aligned with per_qa_f1. avg_A = diagnostic over n_judged
        # (J-score curve); avg_A_strict = over n_scored (unreached QAs = 0)
        # and is what drives the episode reward when use_judge_outcome is
        # on. avg_A_strict < avg_A ⟺ the episode left QAs unreached —
        # watch it diverge alongside num_judged for the "answer few,
        # answer early, truncate" hack signature.
        "avg_A": avg_A,
        "avg_A_strict": avg_A_strict,
        "per_qa_A": per_A,
        "num_judged": n_judged,
        # Strict-W write-fidelity W(q) + per-QA category, index-aligned with
        # per_qa_f1 (full-length). per_qa_W: None where unmeasured, 1.0/0.0
        # where the live store does/doesn't hold a faithful memory. Both
        # carried-but-unused by the shipped reward; Phase E consumes W for
        # write-loop credit and category for the per-category noise floor.
        "per_qa_W": per_W,
        "per_qa_category": per_category,
        "use_judge_outcome": bool(use_judge_outcome),
        "per_qa_f1": per_f1,
        "per_qa_em": per_em,
        # Per-QA retrieval diagnostics, index-aligned with per_qa_f1 (one
        # entry per qa_pairs position, padded for truncated episodes). Empty
        # lists on the structured/baseline paths. Consumed by
        # report.build_eval_records.
        "per_qa_retrieved_memories": per_retrieved,
        "per_qa_search_queries": per_queries,
        "per_qa_top_k": per_top_k,
        # Write-side credit provenance, index-aligned with per_qa_f1: the
        # ingest chunk(s) that own each QA's evidence turns. Empty lists on the
        # structured/baseline path. Consumed by the event-credit strategy to
        # route write-side signal to the owning ingest event (i{chunk_idx}).
        "per_qa_evidence_chunks": per_evid_chunks,
        # Retrieval-side credit provenance, index-aligned with per_qa_f1: the
        # ingest chunk(s) the QA's retrieval set surfaced (R probe). Paired
        # with per_qa_evidence_chunks, the event-credit strategy computes
        # retrieval recall R. Empty lists on the structured/self-answer path.
        "per_qa_retrieved_chunks": per_retr_chunks,
        # Answer-wrong localization R(q), index-aligned with per_qa_f1: 1.0 when a
        # wrong-answer QA's re-answer over the evidence-indexed memory set got it
        # right (retrieval fault), 0.0 when it still failed (write fault), None when
        # not measured (switch OFF / no judge / A≠0 / no gold / fail-soft). Consumed
        # by _judge_event_rewards under reanswer_localize; carried-but-unused otherwise.
        "per_qa_reanswer": per_reanswer,
        # Phased fixed-query localization verdict, same shape as per_qa_reanswer but
        # against the fixed-query verdict (the write-side signal in ingest-only
        # training). Consumed by _judge_event_rewards_fixed under reanswer_localize.
        "per_qa_reanswer_fixed": per_reanswer_fixed,
        # Diagnostic scalar: count of routed wrong-answer QAs whose re-answer went
        # unmeasured (None). Floats so memory_env._finish flattens it into wandb.
        "n_reanswer_unmeasured": float(n_reanswer_unmeasured),
        "format_bonus": bonus,
        # Heuristic shaping diagnostics — all float scalars so memory_env's
        # _finish flattens them into the terminal info for wandb.
        "heuristic_bonus": float(heuristic_bonus),
        "write_penalty": float(write_penalty),
        "write_cost": float(write_cost),
        "num_writes": int(num_writes),
        "skip_penalty": float(skip_penalty),
        "wrote_memory": float(wrote_memory),
        "num_answered": len(answers),
        "num_questions": len(qa_pairs),
        "num_scored": n_scored,
        "num_excluded": n_skipped,
        "num_pred_unknown": n_pred_unknown,
        "num_pred_empty": n_pred_empty,
        "extracted_answers": extracted,
        # Raw pre-extraction prose answers, full-length and index-aligned with
        # extracted_answers. report.build_eval_records fills EvalRecord.pred_raw
        # from this so the LLM judge scores real prose, not the date-collapsed
        # extract_answer form. Empty list on paths that pass no answers.
        "raw_answers": per_raw,
        "excluded_categories": sorted(excluded),
    }
    # Opt-in (diagnostic): the UNCOMPACTED retrieval set per QA — the literal
    # memory dicts the external answerer consumed, index-aligned with per_qa_f1.
    # Emitted only when the env surfaced the key (stash_raw_retrieval on), so the
    # default metadata payload is unchanged. Consumed by the t3 overlay pass in
    # eval/run_eval_search_quality.py, which must re-synthesize on a base that is
    # byte-identical to t1's.
    if in_retrieved_raw is not None:
        metadata["per_qa_retrieved_memories_raw"] = per_retrieved_raw

    return RewardOutput(
        reward=reward,
        metadata=metadata,
        is_correct=avg_em > 0.5,
    )
