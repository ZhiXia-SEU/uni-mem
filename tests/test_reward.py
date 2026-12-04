"""Tests for utils.metrics and rewards.memory_reward."""
from __future__ import annotations

import pytest

from uni_mem.rewards.memory_reward import DEFAULT_FORMAT_BONUS, memory_reward_fn
from uni_mem.utils.metrics import (
    best_score,
    exact_match,
    extract_answer,
    f1_score,
    normalize_answer,
)


# ----------------------- metrics primitives


def test_normalize_strips_articles_and_punctuation():
    assert normalize_answer("The Olive Garden!") == "olive garden"
    assert normalize_answer("  An apple, a day. ") == "apple day"
    assert normalize_answer(None) == ""


def test_exact_match_after_normalization():
    assert exact_match("The Quick Brown.", "the quick brown") == 1.0
    assert exact_match("foo", "bar") == 0.0


def test_f1_partial_overlap():
    s = f1_score("the cat sat on the mat", "the cat is on the mat")
    assert 0.5 < s < 1.0


def test_f1_empty_handling():
    assert f1_score("", "") == 1.0  # vacuously correct
    assert f1_score("hello", "") == 0.0
    assert f1_score("", "hello") == 0.0


def test_best_score_takes_max_over_references():
    assert best_score("Aug 22, 2023", ["August 22, 2023", "August 22"], scorer=f1_score) > 0.5
    assert best_score("nothing", []) == 0.0


# ----------------------- memory_reward_fn


def _qa(q, ans, cat="x"):
    return {"question": q, "answer": ans, "category": cat}


def test_reward_perfect_match_yields_one_plus_bonus():
    task_info = {"qa_pairs": [_qa("q1", ["pizza"]), _qa("q2", ["blue"])]}
    out = memory_reward_fn(task_info, ["pizza", "blue"], info={"truncated": False})
    assert out.metadata["avg_f1"] == 1.0
    assert out.metadata["format_bonus"] == DEFAULT_FORMAT_BONUS
    assert out.reward == 1.0 + DEFAULT_FORMAT_BONUS
    assert out.is_correct is True


def test_reward_no_bonus_when_truncated():
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(task_info, ["pizza"], info={"truncated": True})
    assert out.metadata["format_bonus"] == 0.0
    assert out.reward == 1.0


def test_reward_no_bonus_when_underanswered():
    task_info = {"qa_pairs": [_qa("q1", ["pizza"]), _qa("q2", ["blue"])]}
    out = memory_reward_fn(task_info, ["pizza"], info={"truncated": False})
    # Only 1 of 2 answered → bonus 0
    assert out.metadata["format_bonus"] == 0.0


def test_reward_partial_credit_via_f1():
    task_info = {"qa_pairs": [_qa("q1", ["the olive garden italian"])]}
    out = memory_reward_fn(task_info, ["olive garden"], info={"truncated": False})
    assert 0 < out.metadata["avg_f1"] < 1.0


def test_reward_handles_list_ground_truth_takes_max():
    task_info = {"qa_pairs": [_qa("q1", ["August 22, 2023", "August 22"])]}
    out = memory_reward_fn(task_info, ["aug 22"], info={"truncated": False})
    assert out.metadata["avg_f1"] > 0


def test_reward_empty_qa_does_not_crash():
    out = memory_reward_fn({"qa_pairs": []}, [], info={})
    assert out.reward == 0.0
    assert out.is_correct is False
    assert out.metadata["num_questions"] == 0


def test_reward_metadata_has_per_qa_arrays():
    task_info = {"qa_pairs": [_qa("q1", ["a"]), _qa("q2", ["b"])]}
    out = memory_reward_fn(task_info, ["a", "wrong"], info={})
    assert len(out.metadata["per_qa_f1"]) == 2
    assert len(out.metadata["per_qa_em"]) == 2
    assert out.metadata["per_qa_em"][0] == 1.0
    assert out.metadata["per_qa_em"][1] == 0.0


# ----------------------- heuristic shaping (Path b, tmp3 §七③)
# All gated + additive; weights default 0.0 (OFF). The write signal rides
# info["agentic_ingest_write_tool_calls"] (agentic env only).


def test_heuristics_disabled_by_default():
    # No new weights passed → zero offset, existing behaviour unchanged.
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(
        task_info, ["pizza"], info={"truncated": False, "agentic_ingest_write_tool_calls": 0}
    )
    assert out.metadata["heuristic_bonus"] == 0.0
    assert out.metadata["write_penalty"] == 0.0
    assert out.metadata["skip_penalty"] == 0.0
    assert out.reward == 1.0 + DEFAULT_FORMAT_BONUS


def test_write_penalty_when_no_write():
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(
        task_info, ["pizza"],
        info={"truncated": False, "agentic_ingest_write_tool_calls": 0},
        write_bonus_weight=0.05,
    )
    assert out.metadata["write_penalty"] == -0.05
    assert out.metadata["wrote_memory"] == 0.0
    assert out.metadata["heuristic_bonus"] == -0.05
    # avg_f1(1.0) + format_bonus(0.05) + heuristic(-0.05)
    assert out.reward == 1.0


def test_no_write_penalty_when_wrote():
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(
        task_info, ["pizza"],
        info={"truncated": False, "agentic_ingest_write_tool_calls": 3},
        write_bonus_weight=0.05,
    )
    assert out.metadata["write_penalty"] == 0.0
    assert out.metadata["wrote_memory"] == 1.0


def test_write_signal_missing_does_not_penalize():
    # Structured/baseline path: no agentic_ingest_write_tool_calls key. Must NOT
    # penalise (writes there are env-forced, not RL decisions) — protects the
    # regression invariant.
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(
        task_info, ["pizza"],
        info={"truncated": False},
        write_bonus_weight=0.05,
    )
    assert out.metadata["write_penalty"] == 0.0
    assert out.metadata["wrote_memory"] == 1.0


def test_skip_penalty_when_zero_answers():
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(
        task_info, [],  # zero answers
        info={"truncated": False, "agentic_ingest_write_tool_calls": 1},
        skip_penalty_weight=0.1,
    )
    assert out.metadata["skip_penalty"] == -0.1
    # Zero answers ⟹ avg_f1 is 0 anyway, so the penalty only deepens a ~0 reward.
    assert out.metadata["avg_f1"] == 0.0
    assert out.reward == pytest.approx(-0.1)


def test_skip_penalty_not_triggered_when_answered():
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(
        task_info, ["pizza"],
        info={"truncated": False, "agentic_ingest_write_tool_calls": 1},
        skip_penalty_weight=0.1,
    )
    assert out.metadata["skip_penalty"] == 0.0


def test_both_penalties_combine():
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(
        task_info, [],  # zero answers AND no write
        info={"truncated": False, "agentic_ingest_write_tool_calls": 0},
        write_bonus_weight=0.05,
        skip_penalty_weight=0.1,
    )
    assert out.metadata["heuristic_bonus"] == pytest.approx(-(0.05 + 0.1))


def test_write_cost_scales_with_write_count():
    # Per-write cost: weight × num ingest writes, subtracted from reward.
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(
        task_info, ["pizza"],
        info={"truncated": False, "agentic_ingest_write_tool_calls": 7},
        write_cost_weight=0.01,
    )
    assert out.metadata["num_writes"] == 7
    assert out.metadata["write_cost"] == pytest.approx(-0.07)
    assert out.metadata["heuristic_bonus"] == pytest.approx(-0.07)
    # avg_f1(1.0) + format_bonus(0.05) - write_cost(0.07)
    assert out.reward == pytest.approx(0.98)


def test_write_cost_zero_by_default():
    # Default OFF: even with many writes, no offset (regression invariant).
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(
        task_info, ["pizza"],
        info={"truncated": False, "agentic_ingest_write_tool_calls": 20},
    )
    assert out.metadata["write_cost"] == 0.0
    assert out.metadata["num_writes"] == 20  # counted for diagnostics, but no cost
    assert out.metadata["heuristic_bonus"] == 0.0
    assert out.reward == 1.0 + DEFAULT_FORMAT_BONUS


def test_write_cost_signal_missing_costs_nothing():
    # Structured/baseline path (no write signal) → 0 writes → 0 cost, like the
    # write_penalty degradation. Protects the regression invariant.
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(
        task_info, ["pizza"],
        info={"truncated": False},
        write_cost_weight=0.01,
    )
    assert out.metadata["num_writes"] == 0
    assert out.metadata["write_cost"] == 0.0


def test_write_cost_and_write_bonus_are_independent():
    # write_bonus fires only when NOTHING written; write_cost scales with writes.
    # An episode that wrote 4 memories: no write_bonus penalty, but a write_cost.
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(
        task_info, ["pizza"],
        info={"truncated": False, "agentic_ingest_write_tool_calls": 4},
        write_bonus_weight=0.05,   # only fires on zero writes → 0 here
        write_cost_weight=0.02,    # 4 × 0.02 = 0.08
    )
    assert out.metadata["write_penalty"] == 0.0
    assert out.metadata["write_cost"] == pytest.approx(-0.08)
    assert out.metadata["heuristic_bonus"] == pytest.approx(-0.08)


def test_regression_high_f1_unchanged_within_band():
    # A normal episode (wrote memory + answered all + high F1) must see ZERO
    # offset when heuristics are enabled, and stay within ±0.05 regardless.
    task_info = {"qa_pairs": [_qa("q1", ["pizza"]), _qa("q2", ["blue"])]}
    info_on = {"truncated": False, "agentic_ingest_write_tool_calls": 2}
    old = memory_reward_fn(task_info, ["pizza", "blue"], info={"truncated": False})
    new = memory_reward_fn(
        task_info, ["pizza", "blue"], info=info_on,
        write_bonus_weight=0.05, skip_penalty_weight=0.1,
    )
    assert new.reward == old.reward  # exact zero offset on a normal episode
    assert abs(new.reward - old.reward) <= 0.05
    # "Answered but did not write" → offset is exactly -w_write, still in band.
    no_write = memory_reward_fn(
        task_info, ["pizza", "blue"],
        info={"truncated": False, "agentic_ingest_write_tool_calls": 0},
        write_bonus_weight=0.05, skip_penalty_weight=0.1,
    )
    # Offset is exactly -w_write (=-0.05); compare with a float-tolerant epsilon.
    assert abs(no_write.reward - old.reward) <= 0.05 + 1e-9


def test_heuristic_metadata_are_floats():
    # Must be float scalars to be flattened into wandb by memory_env._finish.
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(
        task_info, ["pizza"],
        info={"truncated": False, "agentic_ingest_write_tool_calls": 0},
        write_bonus_weight=0.05,
    )
    for key in ("heuristic_bonus", "write_penalty", "skip_penalty", "wrote_memory"):
        assert isinstance(out.metadata[key], float), key


# ----------------------- extract_answer (Phase 2)


def test_extract_passthrough_plain():
    assert extract_answer("pizza") == "pizza"
    assert extract_answer("  spaced  ") == "spaced"


def test_extract_unboxes():
    assert extract_answer(r"The answer is \boxed{pizza}") == "pizza"
    # nested braces
    assert extract_answer(r"\boxed{a {b} c}") == "a {b} c"


def test_extract_unbolds():
    assert extract_answer("the answer is **olive garden** for sure") == "olive garden"
    # picks the longest substantive bold span
    assert extract_answer("**a** and **olive garden italian**") == "olive garden italian"


def test_extract_picks_year():
    assert extract_answer("It happened in 2023 era") == "2023"
    assert extract_answer("born on August 22, 2023 morning") == "August 22, 2023"


def test_extract_picks_proper_noun():
    assert extract_answer("She lives near Olive Garden Italian today") == "Olive Garden Italian"


def test_extract_picks_number_when_no_other_match():
    assert extract_answer("count was 42 items") == "42"


def test_extract_caps_max_length():
    long_pred = "x" * 1000
    assert len(extract_answer(long_pred)) == 200
    assert len(extract_answer(long_pred, max_length=50)) == 50


def test_extract_handles_empty():
    assert extract_answer("") == ""
    assert extract_answer(None) == ""
    assert extract_answer("   ") == ""


def test_extract_raw_fallback_when_no_high_confidence_pattern():
    assert extract_answer("probably jasmine tea today") == "probably jasmine tea today"


def test_extract_keeps_long_prose_instead_of_collapsing_to_date():
    # Regression for the bug1 date-collapse: a full prose answer that mentions a
    # date in passing must NOT be reduced to that bare date (the real answer would
    # be discarded and the judge would mark it WRONG). Long prose skips the
    # date/name/number heuristics and returns the cleaned full text.
    p1 = "Jolene was working on an electrical engineering project in the beginning of January 2023"
    assert extract_answer(p1) == p1
    assert extract_answer(p1) != "January 2023"

    p2 = "Deborah's mother, father, and her friend Karlie passed away around February 2023"
    assert extract_answer(p2) == p2
    assert extract_answer(p2) != "February 2023"


def test_extract_strips_think_tags():
    raw = "<think>let me reason about it</think>final answer is **mango**"
    assert extract_answer(raw) == "mango"


def test_extract_strips_unclosed_think_tag():
    raw = "<think>reasoning was truncated before the answer"
    assert extract_answer(raw) == ""


# ----------------------- reward fn × extraction (Phase 2)


def test_reward_extracts_boxed_then_scores():
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(task_info, [r"My final answer: \boxed{pizza}"],
                           info={"truncated": False})
    assert out.metadata["avg_f1"] == 1.0
    assert out.metadata["extracted_answers"] == ["pizza"]
    assert out.reward == 1.0 + DEFAULT_FORMAT_BONUS


def test_reward_long_paragraph_does_not_dilute_f1():
    # Without extraction, this paragraph would have dozens of irrelevant tokens
    # and F1 would be tiny. The bold span should be picked up.
    long_pred = (
        "After thinking carefully about the conversation history and the user "
        "preferences mentioned across multiple sessions, I believe the most "
        "likely answer is **olive garden** based on the dinner anecdote."
    )
    task_info = {"qa_pairs": [_qa("q1", ["olive garden"])]}
    out = memory_reward_fn(task_info, [long_pred], info={"truncated": False})
    assert out.metadata["avg_f1"] == 1.0
    assert out.metadata["extracted_answers"][0] == "olive garden"


def test_reward_emits_extracted_answers_for_each_qa():
    task_info = {"qa_pairs": [_qa("q1", ["pizza"]), _qa("q2", ["mango"])]}
    out = memory_reward_fn(task_info, [r"\boxed{pizza}", "**mango**"], info={})
    assert out.metadata["extracted_answers"] == ["pizza", "mango"]


def test_reward_emits_raw_answers_distinct_from_extracted():
    # raw_answers carries the full prose; extracted_answers may collapse to a bare
    # date. report.build_eval_records uses raw_answers for pred_raw so the judge
    # scores the real answer.
    prose = "Jolene was working on an electrical engineering project in January 2023"
    task_info = {"qa_pairs": [_qa("q1", ["electrical engineering project"])]}
    out = memory_reward_fn(task_info, [prose], info={"truncated": False})
    assert out.metadata["raw_answers"] == [prose]
    assert out.metadata["extracted_answers"] == [prose]  # gated: long prose kept


def test_reward_raw_answers_full_length_including_excluded():
    # Excluded categories get a "" extracted placeholder, but raw_answers must
    # carry the REAL submitted string at that index and stay full-length (parallel
    # to per_qa_retrieved_memories), so pred_raw is never blanked for excluded QAs.
    task_info = {
        "qa_pairs": [_qa("q1", ["pizza"], cat=1), _qa("adv", ["whatever"], cat=5)]
    }
    out = memory_reward_fn(
        task_info, ["pizza", "an adversarial answer"],
        info={}, exclude_categories=(5,),
    )
    assert len(out.metadata["raw_answers"]) == 2
    assert out.metadata["raw_answers"][1] == "an adversarial answer"
    assert out.metadata["extracted_answers"][1] == ""


def test_reward_raw_answers_padded_when_truncated():
    # Fewer answers than qa_pairs (truncated episode) → trailing raw_answers are ""
    # and the list stays full-length / index-aligned with qa_pairs.
    task_info = {"qa_pairs": [_qa("q1", ["pizza"]), _qa("q2", ["blue"])]}
    out = memory_reward_fn(task_info, ["pizza"], info={"truncated": True})
    assert out.metadata["raw_answers"] == ["pizza", ""]



# ----------------------- bonus parametrization (Phase 2)


def test_reward_custom_bonus_weight():
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(task_info, ["pizza"],
                           info={"truncated": False}, bonus_weight=0.1)
    assert out.metadata["format_bonus"] == 0.1
    assert out.reward == 1.0 + 0.1


def test_reward_bonus_disabled_when_zero():
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(task_info, ["pizza"],
                           info={"truncated": False}, bonus_weight=0.0)
    assert out.metadata["format_bonus"] == 0.0
    assert out.reward == 1.0


# ----------------------- threshold boundaries (Phase 2)


def test_reward_at_sft_threshold_partial_credit():
    # Pred shares 1 of 3 content tokens with gt → P=1/3 R=1/3 F1≈0.333.
    # With format bonus 0.05 → reward ≈ 0.383 (just below the planv1 SFT
    # threshold of 0.4). Verifies the threshold boundary is observable from
    # metadata so SFT filtering can do its job.
    task_info = {"qa_pairs": [_qa("q1", ["the olive garden italian"])]}
    out = memory_reward_fn(task_info, ["olive french bistro"],
                           info={"truncated": False})
    assert 0.0 < out.metadata["avg_f1"] < 0.5
    assert out.metadata["format_bonus"] == DEFAULT_FORMAT_BONUS
    # Both the f1 and the final reward must be present and finite.
    assert isinstance(out.reward, float)
    assert out.reward == out.metadata["avg_f1"] + out.metadata["format_bonus"]


def test_reward_is_correct_threshold():
    # is_correct requires avg_em > 0.5 strictly.
    task_info_half = {"qa_pairs": [_qa("q1", ["a"]), _qa("q2", ["b"])]}
    half = memory_reward_fn(task_info_half, ["a", "wrong"], info={})
    assert half.metadata["avg_em"] == 0.5
    assert half.is_correct is False  # 0.5 is not strictly greater than 0.5

    full = memory_reward_fn(task_info_half, ["a", "b"], info={})
    assert full.metadata["avg_em"] == 1.0
    assert full.is_correct is True


# ----------------------- per_qa_A / use_judge_outcome (Phase A signal-flip)


def test_per_qa_A_diagnostics_default_off_keeps_f1_outcome():
    # qa_A supplied (judge ran in env), but use_judge_outcome defaults OFF →
    # reward outcome stays avg_f1; per_qa_A/avg_A ride metadata as diagnostics.
    task_info = {"qa_pairs": [_qa("q1", ["pizza"]), _qa("q2", ["blue"])]}
    out = memory_reward_fn(
        task_info, ["pizza", "wrong"],
        info={"truncated": False, "qa_A": [1.0, 1.0]},  # judge says both CORRECT
    )
    # F1 outcome: q1 perfect, q2 wrong → avg_f1 = 0.5.
    assert out.metadata["avg_f1"] == 0.5
    assert out.metadata["per_qa_A"] == [1.0, 1.0]
    assert out.metadata["avg_A"] == 1.0
    assert out.metadata["num_judged"] == 2
    assert out.metadata["use_judge_outcome"] is False
    # Reward driven by F1 (0.5), NOT avg_A (1.0).
    assert out.reward == out.metadata["avg_f1"] + out.metadata["format_bonus"]


def test_use_judge_outcome_switches_reward_to_avg_A():
    # Same episode, flip ON → reward outcome is the judge verdict mean (1.0),
    # not avg_f1 (0.5). Full coverage here: n_judged == n_scored, so the
    # strict (n_scored) denominator coincides with the diagnostic avg_A.
    task_info = {"qa_pairs": [_qa("q1", ["pizza"]), _qa("q2", ["blue"])]}
    out = memory_reward_fn(
        task_info, ["pizza", "wrong"],
        info={"truncated": False, "qa_A": [1.0, 1.0]},
        use_judge_outcome=True,
    )
    assert out.metadata["avg_f1"] == 0.5      # per_qa_f1 meaning untouched
    assert out.metadata["avg_A"] == 1.0
    assert out.metadata["avg_A_strict"] == 1.0
    assert out.metadata["use_judge_outcome"] is True
    assert out.reward == 1.0 + out.metadata["format_bonus"]  # outcome = avg_A_strict


def test_judge_outcome_denominator_is_n_scored_not_n_judged():
    # Truncated episode that aced its only reached QA: 4 scored QAs, judge saw
    # just the first (rest None = never reached). Denominator must be n_scored
    # (unreached count as 0, parity with pred="" F1), NOT n_judged — dividing
    # by n_judged would score this episode 1.0 and make "answer few, answer
    # early, get truncated" the reward-optimal policy.
    task_info = {
        "qa_pairs": [
            _qa("q1", ["pizza"]), _qa("q2", ["blue"]),
            _qa("q3", ["rome"]), _qa("q4", ["cat"]),
        ]
    }
    out = memory_reward_fn(
        task_info, ["pizza"],  # only 1 answer submitted before truncation
        info={"truncated": True, "qa_A": [1.0, None, None, None]},
        use_judge_outcome=True,
    )
    assert out.metadata["num_scored"] == 4
    assert out.metadata["num_judged"] == 1
    assert out.metadata["avg_A"] == 1.0          # diagnostic: over judged only
    assert out.metadata["avg_A_strict"] == 0.25  # reward anchor: over n_scored
    # truncated + not answered_all → no format bonus; reward is pure outcome.
    assert out.metadata["format_bonus"] == 0.0
    assert out.reward == 0.25


def test_per_qa_f1_meaning_unchanged_under_flip():
    # The flip must NOT mutate per_qa_f1 (report.build_eval_records consumes it).
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(
        task_info, ["pizza"],
        info={"truncated": False, "qa_A": [0.0]},  # judge WRONG despite F1=1
        use_judge_outcome=True,
    )
    assert out.metadata["per_qa_f1"] == [1.0]  # still real F1
    assert out.metadata["per_qa_A"] == [0.0]
    assert out.reward == 0.0 + out.metadata["format_bonus"]  # outcome follows A


def test_use_judge_outcome_fail_loud_when_no_verdicts():
    # Flip ON but no QA got a verdict (judge not wired) → raise, never silently
    # fall back to F1 (would optimize a different signal than configured).
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    with pytest.raises(ValueError, match="no QA received a judge verdict"):
        memory_reward_fn(
            task_info, ["pizza"],
            info={"truncated": False},  # no qa_A
            use_judge_outcome=True,
        )


def test_per_qa_A_none_filled_when_absent():
    # No qa_A in info → per_qa_A is None-filled (full-length), avg_A=0.0,
    # num_judged=0; default (flip off) reward unaffected.
    task_info = {"qa_pairs": [_qa("q1", ["pizza"]), _qa("q2", ["blue"])]}
    out = memory_reward_fn(task_info, ["pizza", "blue"], info={"truncated": False})
    assert out.metadata["per_qa_A"] == [None, None]
    assert out.metadata["avg_A"] == 0.0
    assert out.metadata["num_judged"] == 0



# ----------------------- pred_unknown / pred_empty counts (SwanLab gap-audit)


def test_pred_counts_unknown_empty_and_unreached():
    """num_pred_unknown counts abstain-shaped ANSWERED preds (case/period
    tolerant), num_pred_empty counts answered-but-empty preds; unreached QAs
    (num_questions - num_answered) are counted by neither."""
    task_info = {"qa_pairs": [_qa(f"q{i}", ["pizza"]) for i in range(4)]}
    out = memory_reward_fn(task_info, ["Unknown.", "", "pizza"], info={"truncated": False})
    assert out.metadata["num_pred_unknown"] == 1
    assert out.metadata["num_pred_empty"] == 1
    assert out.metadata["num_answered"] == 3
    assert out.metadata["num_questions"] == 4


def test_pred_counts_skip_excluded_categories():
    """Excluded (cat=5) QAs are not scored, so their preds count toward neither
    bucket — parity with the avg_f1 exclusion."""
    task_info = {"qa_pairs": [_qa("q1", ["x"], cat="5"), _qa("q2", ["pizza"])]}
    out = memory_reward_fn(task_info, ["unknown", "unknown"], info={"truncated": False})
    assert out.metadata["num_pred_unknown"] == 1
    assert out.metadata["num_pred_empty"] == 0


def test_pred_counts_zero_on_normal_answers():
    task_info = {"qa_pairs": [_qa("q1", ["pizza"])]}
    out = memory_reward_fn(task_info, ["pizza"], info={"truncated": False})
    assert out.metadata["num_pred_unknown"] == 0
    assert out.metadata["num_pred_empty"] == 0
