"""Answerer prompt selection + chain-of-thought stripping (longmemeval port).

Covers the acceptance gates of docs/answerer_prompt_longmemeval_plan.md §7:
the ``default`` template must stay byte-identical (nothing about LoCoMo, RL, or
the full-context baseline may shift), the ``longmemeval`` port must carry the
four deliberate deviations, and the reasoning-strip path must survive every
shape a truncated ``<mem_thinking>`` response can take.
"""
from __future__ import annotations

import pickle

import pytest

from uni_mem.prompts.answerer import (
    ANSWER_PROMPTS,
    ANSWERER_STRICT_FALLBACK_CLAUSE,
    ANSWERER_SYSTEM_PROMPT,
    ANSWERER_SYSTEM_PROMPT_LONGMEMEVAL,
    get_answerer_prompt,
)
from uni_mem.utils.external_answerer import (
    ExternalAnswerer,
    _format_user_prompt,
    _strip_to_answer,
)
from uni_mem.utils.metrics import extract_answer, strip_thinking


def _answerer(**kw) -> ExternalAnswerer:
    kw.setdefault("model", "test-model")
    kw.setdefault("api_key", "k")
    kw.setdefault("base_url", "http://relay.invalid")
    return ExternalAnswerer(**kw)


# --------------------------------------------------------------- registry


def test_registry_exposes_registered_templates():
    assert sorted(ANSWER_PROMPTS) == [
        "default", "longmemeval", "mem_r2", "our_pro_v1", "our_pro_v11",
        "our_pro_v12", "our_pro_v13", "our_pro_v14", "our_pro_v2", "our_pro_v3",
    ]


def test_default_resolves_to_the_untouched_constant():
    """Gate 1: selecting "default" must return the historical object itself."""
    assert get_answerer_prompt("default") is ANSWERER_SYSTEM_PROMPT


def test_unknown_prompt_name_raises_with_the_known_names():
    with pytest.raises(ValueError, match="unknown answerer_prompt"):
        get_answerer_prompt("nope")


def test_unknown_prompt_name_fails_at_construction_not_first_call():
    """Driver-side failure; a Ray worker must not be the one to discover this."""
    with pytest.raises(ValueError, match="unknown answerer_prompt"):
        _answerer(answerer_prompt="nope")


# ------------------------------------------------- default stays untouched


def test_default_answerer_renders_the_historical_system_prompt():
    """Gate 1: byte-for-byte identity of the rendered default prompt."""
    expected = ANSWERER_SYSTEM_PROMPT.format(reference_date="2023", strict_fallback="")
    assert _answerer()._system_template.format(
        reference_date="2023", strict_fallback=""
    ) == expected


def test_default_template_still_takes_reference_date():
    rendered = _answerer()._system_template.format(
        reference_date="8 May, 2023", strict_fallback=""
    )
    assert "8 May, 2023" in rendered


def test_user_prompt_is_unchanged_by_the_port():
    """Decision 4: memory rendering stays flat/chronological for both templates."""
    mems = [{"memory": "Alice works at Acme", "created_at": "2022-05-09T00:00:00"}]
    rendered = _format_user_prompt("Where?", mems)
    assert "chronological order (oldest to newest)" in rendered
    assert "(Monday, May 09, 2022) Alice works at Acme" in rendered
    assert rendered.rstrip().endswith("ANSWER:")


# ------------------------------------------------------- longmemeval port


def test_longmemeval_selected_by_name():
    assert _answerer(answerer_prompt="longmemeval")._system_template is (
        ANSWERER_SYSTEM_PROMPT_LONGMEMEVAL
    )


def test_longmemeval_carries_the_mem0_rule_body():
    body = ANSWERER_SYSTEM_PROMPT_LONGMEMEVAL
    assert "mem_thinking" in body
    assert "**Most recent wins**" in body
    assert "**When to abstain**" in body


def test_longmemeval_has_no_question_date_left():
    """Deviation 1: every {question_date} anchor was removed, not renamed."""
    assert "question_date" not in ANSWERER_SYSTEM_PROMPT_LONGMEMEVAL
    assert "Today's Date" not in ANSWERER_SYSTEM_PROMPT_LONGMEMEVAL


def test_longmemeval_kept_the_rules_that_shared_the_deleted_sentence():
    """Deviation 1: rule #3 was edited sentence-locally, not deleted wholesale."""
    body = ANSWERER_SYSTEM_PROMPT_LONGMEMEVAL
    assert '"Last weekend" is imprecise' in body
    assert '"Last 3 months" can include boundary days' in body
    assert '"Last month" includes the current month' in body


def test_longmemeval_ends_with_the_answer_sentinel():
    """Deviation 2: mem0 ships no sentinel; we add one to keep the strip contract."""
    assert ANSWERER_SYSTEM_PROMPT_LONGMEMEVAL.rstrip().endswith(
        "ANSWER: <final answer>{strict_fallback}"
    )


def test_longmemeval_does_not_carry_user_side_placeholders():
    """Deviation 3: {memories}/{question} belong to the user message.

    Leaving them here would also make .format() raise, since synthesize only
    supplies reference_date and strict_fallback.
    """
    body = ANSWERER_SYSTEM_PROMPT_LONGMEMEVAL
    assert "{memories}" not in body
    assert "{question}" not in body
    body.format(reference_date="2023", strict_fallback="")  # must not raise


def test_longmemeval_describes_our_rendering_not_mem0s():
    """Deviation 4: a prompt that misdescribes its input misleads the model."""
    body = ANSWERER_SYSTEM_PROMPT_LONGMEMEVAL
    assert "sorted newest-first" not in body
    assert "date heading" not in body
    assert "same date prefix" in body


def test_strict_fallback_still_works_under_longmemeval():
    """LongMemEval's _abs questions need the abstention clause to be reachable."""
    rendered = ANSWERER_SYSTEM_PROMPT_LONGMEMEVAL.format(
        reference_date="2023", strict_fallback=ANSWERER_STRICT_FALLBACK_CLAUSE
    )
    assert "ANSWER: unknown" in rendered


def test_answerer_survives_pickling_into_a_worker():
    restored = pickle.loads(pickle.dumps(_answerer(answerer_prompt="longmemeval")))
    assert restored.answerer_prompt == "longmemeval"
    assert restored._system_template == ANSWERER_SYSTEM_PROMPT_LONGMEMEVAL


# ------------------------------------------------------- reasoning strip


@pytest.mark.parametrize(
    "raw",
    [
        "<mem_thinking>\nreasoning\n</mem_thinking>\nANSWER: Acme",
        "[mem_thinking]\nreasoning\n[/mem_thinking]\nANSWER: Acme",
        "<MEM_THINKING>reasoning</MEM_THINKING>\nANSWER: Acme",
        "ANSWER: Acme",
        "Acme",
    ],
)
def test_strip_to_answer_recovers_the_answer(raw):
    assert _strip_to_answer(raw) == "Acme"


def test_strip_to_answer_ignores_a_sentinel_quoted_inside_the_reasoning():
    """Strip-then-split: rsplit on the raw text would cut at the wrong place."""
    raw = "<mem_thinking>then output ANSWER: X</mem_thinking>\nANSWER: Acme"
    assert _strip_to_answer(raw) == "Acme"


def test_strip_to_answer_drops_an_unclosed_reasoning_block():
    """A max_tokens cut leaves no closing tag for a lazy `.*?` to anchor on."""
    assert _strip_to_answer("<mem_thinking>\nreasoning cut mid-") == ""


def test_strip_thinking_leaves_untagged_text_alone():
    """Regression gate: LoCoMo / default-prompt paths must be unaffected."""
    for text in ("Alice works at Acme.", "", "a <b>bold</b> answer"):
        assert strip_thinking(text) == text


def test_strip_thinking_still_handles_plain_think_tags():
    assert strip_thinking("<think>r</think>\nAcme").strip() == "Acme"


def test_extract_answer_is_no_longer_crowded_out_by_reasoning():
    """The 200-char window used to fill with chain-of-thought, starving F1/EM."""
    raw = (
        "<mem_thinking>\n"
        + "step reasoning line. " * 30
        + "\n</mem_thinking>\nANSWER: Alice works at Acme."
    )
    assert len(raw) > 200
    assert extract_answer(raw, max_length=200) == "ANSWER: Alice works at Acme."
