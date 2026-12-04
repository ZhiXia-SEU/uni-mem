"""Tests for ``rl4memory/eval/llm_judge.py``.

Covers the mem0-aligned JSON judge:
- ``_parse_json_verdict``: clean JSON / JSON-inside-prose / regex fallback / failure.
- ``JudgeClient.judge``: base vs with_evidence mode prompt rendering, exception
  fallback, reference string joining.
- ``run_judge``: bounded concurrency, skip_em_one shortcut, evidence threading.
"""
from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass

import pytest

from uni_mem.eval.llm_judge import (
    JudgeClient,
    _JUDGE_PROMPT_BASE,
    _JUDGE_PROMPT_WITH_EVIDENCE,
    _parse_json_verdict,
    _strip_code_fence,
    preprocess_gold,
    run_judge,
)
from uni_mem.eval.report import EvalRecord
from uni_mem.sft.teacher_client import TeacherResponse


# ---------------------------------------------------------- _strip_code_fence


@pytest.mark.parametrize(
    "text,expected",
    [
        # Plain JSON — no fence, returned as-is.
        ('{"label": "CORRECT"}', '{"label": "CORRECT"}'),
        # ```json ... ``` fence.
        ('```json\n{"label": "CORRECT"}\n```', '{"label": "CORRECT"}'),
        # Bare ``` ... ``` fence (no language tag).
        ('```\n{"label": "WRONG"}\n```', '{"label": "WRONG"}'),
        # Surrounding whitespace tolerated.
        ('  ```json\n{"label": "CORRECT"}\n```  ', '{"label": "CORRECT"}'),
        # Multi-line JSON inside fence.
        ('```json\n{\n  "label": "CORRECT"\n}\n```', '{\n  "label": "CORRECT"\n}'),
    ],
)
def test_strip_code_fence(text, expected):
    assert _strip_code_fence(text) == expected


def test_parse_json_verdict_handles_code_fenced_json():
    """Regression: judge sometimes wraps JSON in ```json``` — must still parse."""
    out = _parse_json_verdict('```json\n{"label": "CORRECT", "reasoning": "ok"}\n```')
    assert out["is_correct"] is True


# ---------------------------------------------------------- _parse_json_verdict


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"reasoning": "matches", "label": "CORRECT"}', True),
        ('{"reasoning": "off-topic", "label": "WRONG"}', False),
        # Lowercase label — parser normalizes to uppercase.
        ('{"label": "correct", "reasoning": "ok"}', True),
        # JSON-inside-prose: regex/second-pass JSON extraction kicks in.
        ('Here is my verdict: {"reasoning": "x", "label": "WRONG"} final.', False),
        # Pure regex fallback (not valid JSON at all).
        ('My take: "label": "CORRECT" because reasons.', True),
        ("", False),  # empty
        ("totally unrelated text", False),  # no verdict
    ],
)
def test_parse_json_verdict(text, expected):
    out = _parse_json_verdict(text)
    assert out["is_correct"] is expected
    assert "judgment" in out


def test_parse_json_verdict_warns_on_unparseable(caplog):
    with caplog.at_level("WARNING"):
        out = _parse_json_verdict("totally unrelated text")
    assert out["is_correct"] is False
    assert any("did not contain" in m for m in caplog.messages)


# ---------------------------------------------------------- fake client


@dataclass
class _FakeClient:
    """Stand-in for OpenAITeacherClient returning a scripted TeacherResponse."""

    response: TeacherResponse
    delay: float = 0.0
    in_flight: int = 0
    max_in_flight: int = 0
    last_messages: list | None = None
    _lock: threading.Lock = threading.Lock()

    def chat(self, messages, tools):
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.last_messages = list(messages)
        try:
            if self.delay:
                time.sleep(self.delay)
            return self.response
        finally:
            with self._lock:
                self.in_flight -= 1


# ---------------------------------------------------------- JudgeClient.judge


def test_judge_success_path_json():
    fake = _FakeClient(
        response=TeacherResponse(
            content='{"reasoning": "ok", "label": "CORRECT"}', finish_reason="stop"
        )
    )
    client = JudgeClient(client=fake, concurrency=2, mode="base")
    out = asyncio.run(client.judge(question="Q", reference=["A"], pred="A"))
    assert out["is_correct"] is True
    assert '"label": "CORRECT"' in out["judgment"]


def test_judge_exception_returns_false():
    class Boom:
        def chat(self, messages, tools):
            raise RuntimeError("network glitch")

    # max_retries=1 to keep this test fast; the retry path is covered separately.
    client = JudgeClient(client=Boom(), concurrency=1, mode="base", max_retries=1)
    out = asyncio.run(client.judge(question="Q", reference=["A"], pred="A"))
    assert out["is_correct"] is False
    assert "judge_error" in out["judgment"]


def test_judge_retries_then_succeeds(monkeypatch):
    """Two transient failures then success — JudgeClient must retry the chat call."""

    class Flaky:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools):
            self.calls += 1
            if self.calls < 3:
                raise ConnectionError(f"boom {self.calls}")
            return TeacherResponse(content='{"label": "CORRECT"}', finish_reason="stop")

    async def _no_sleep(s):
        pass

    monkeypatch.setattr("uni_mem.utils.retry.asyncio.sleep", _no_sleep)

    flaky = Flaky()
    client = JudgeClient(client=flaky, concurrency=1, mode="base", max_retries=5)
    out = asyncio.run(client.judge(question="Q", reference=["A"], pred="A"))
    assert out["is_correct"] is True
    assert flaky.calls == 3


def test_judge_exhausts_retries_then_falls_back_to_false(monkeypatch):
    class AlwaysBoom:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools):
            self.calls += 1
            raise ConnectionError("perma")

    async def _no_sleep(s):
        pass

    monkeypatch.setattr("uni_mem.utils.retry.asyncio.sleep", _no_sleep)

    boom = AlwaysBoom()
    client = JudgeClient(client=boom, concurrency=1, mode="base", max_retries=3)
    out = asyncio.run(client.judge(question="Q", reference=["A"], pred="A"))
    assert out["is_correct"] is False
    assert "judge_error" in out["judgment"]
    assert boom.calls == 3


def test_judge_retries_on_unparseable_then_succeeds(monkeypatch):
    """HTTP 200 but no extractable label must be retried, not scored WRONG."""

    class FlakyFormat:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools):
            self.calls += 1
            if self.calls < 3:
                # Valid HTTP response, but no CORRECT/WRONG verdict in it.
                return TeacherResponse(content="hmm, let me think about this", finish_reason="stop")
            return TeacherResponse(content='{"label": "CORRECT"}', finish_reason="stop")

    async def _no_sleep(s):
        pass

    monkeypatch.setattr("uni_mem.utils.retry.asyncio.sleep", _no_sleep)

    flaky = FlakyFormat()
    client = JudgeClient(client=flaky, concurrency=1, mode="base", max_retries=5)
    out = asyncio.run(client.judge(question="Q", reference=["A"], pred="A"))
    assert out["is_correct"] is True
    assert flaky.calls == 3


def test_judge_exhausts_retries_on_unparseable_marks_distinctly(monkeypatch):
    """Persistent unparseable verdict → is_correct=False with judge_unparseable marker
    (distinct from network judge_error), and all retries are consumed."""

    class AlwaysGarbage:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools):
            self.calls += 1
            return TeacherResponse(content="no verdict here at all", finish_reason="stop")

    async def _no_sleep(s):
        pass

    monkeypatch.setattr("uni_mem.utils.retry.asyncio.sleep", _no_sleep)

    garbage = AlwaysGarbage()
    client = JudgeClient(client=garbage, concurrency=1, mode="base", max_retries=4)
    out = asyncio.run(client.judge(question="Q", reference=["A"], pred="A"))
    assert out["is_correct"] is False
    assert "judge_unparseable" in out["judgment"]
    assert "judge_error" not in out["judgment"]
    assert garbage.calls == 4


def test_judge_empty_content_is_retried(monkeypatch):
    """Empty content (truncated response) must retry, then fall back if persistent."""

    class EmptyThenGood:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools):
            self.calls += 1
            if self.calls < 2:
                return TeacherResponse(content="", finish_reason="length")
            return TeacherResponse(content='{"label": "WRONG"}', finish_reason="stop")

    async def _no_sleep(s):
        pass

    monkeypatch.setattr("uni_mem.utils.retry.asyncio.sleep", _no_sleep)

    c = EmptyThenGood()
    client = JudgeClient(client=c, concurrency=1, mode="base", max_retries=3)
    out = asyncio.run(client.judge(question="Q", reference=["A"], pred="A"))
    assert out["is_correct"] is False  # label was WRONG
    assert "judge_unparseable" not in out["judgment"]
    assert c.calls == 2


def test_judge_handles_empty_reference():
    fake = _FakeClient(
        response=TeacherResponse(content='{"label": "WRONG"}', finish_reason="stop")
    )
    client = JudgeClient(client=fake, concurrency=1, mode="base")
    out = asyncio.run(client.judge(question="Q", reference=[], pred=""))
    assert out["is_correct"] is False
    # Empty reference should still render something into the prompt.
    user_msg = fake.last_messages[-1]["content"]
    assert "(none)" in user_msg


def test_judge_base_mode_omits_evidence_slot():
    fake = _FakeClient(
        response=TeacherResponse(content='{"label": "CORRECT"}', finish_reason="stop")
    )
    client = JudgeClient(client=fake, concurrency=1, mode="base")
    asyncio.run(client.judge(question="Q", reference=["g"], pred="p", evidence="ignored"))
    prompt = fake.last_messages[-1]["content"]
    # Base template has no {evidence_context}; the string should not appear.
    assert "Evidence" not in prompt
    assert "ignored" not in prompt


def test_judge_with_evidence_mode_injects_evidence():
    fake = _FakeClient(
        response=TeacherResponse(content='{"label": "CORRECT"}', finish_reason="stop")
    )
    client = JudgeClient(client=fake, concurrency=1, mode="with_evidence")
    asyncio.run(
        client.judge(
            question="Q",
            reference=["g"],
            pred="p",
            evidence="Session 1 (8 May, 2023)\n- Alice: hi",
        )
    )
    prompt = fake.last_messages[-1]["content"]
    assert "EVIDENCE SUPPORTS ANSWER" in prompt
    assert "Session 1 (8 May, 2023)" in prompt
    assert "- Alice: hi" in prompt


def test_judge_with_evidence_mode_handles_empty_evidence():
    fake = _FakeClient(
        response=TeacherResponse(content='{"label": "WRONG"}', finish_reason="stop")
    )
    client = JudgeClient(client=fake, concurrency=1, mode="with_evidence")
    asyncio.run(client.judge(question="Q", reference=["g"], pred="p", evidence=""))
    prompt = fake.last_messages[-1]["content"]
    assert "(no evidence available)" in prompt


def test_judge_strips_thinking_from_prediction_prompt():
    fake = _FakeClient(
        response=TeacherResponse(content='{"label": "CORRECT"}', finish_reason="stop")
    )
    client = JudgeClient(client=fake, concurrency=1, mode="base")
    asyncio.run(
        client.judge(
            question="Q",
            reference=["mango"],
            pred="<think>private reasoning</think>final answer is mango",
        )
    )
    prompt = fake.last_messages[-1]["content"]
    assert "private reasoning" not in prompt
    assert "<think>" not in prompt
    assert "Generated answer: final answer is mango" in prompt


def test_judge_strips_unclosed_thinking_from_prediction_prompt():
    fake = _FakeClient(
        response=TeacherResponse(content='{"label": "WRONG"}', finish_reason="stop")
    )
    client = JudgeClient(client=fake, concurrency=1, mode="base")
    asyncio.run(
        client.judge(
            question="Q",
            reference=["mango"],
            pred="<think>truncated private reasoning",
        )
    )
    prompt = fake.last_messages[-1]["content"]
    assert "truncated private reasoning" not in prompt
    assert "Generated answer: (empty)" in prompt


# Paraphrase / partial-credit / date-tolerance rules are scored by the external
# LLM, not by code — we only assert the rule text is present in the template.
def test_both_templates_carry_mem0_rules():
    for text in (_JUDGE_PROMPT_BASE, _JUDGE_PROMPT_WITH_EVIDENCE):
        assert "PARTIAL CREDIT" in text
        assert "PARAPHRASES COUNT" in text
        assert "DATE TOLERANCE" in text
        assert "SAME REFERENT" in text
    assert "EVIDENCE SUPPORTS ANSWER" in _JUDGE_PROMPT_WITH_EVIDENCE
    assert "EVIDENCE SUPPORTS ANSWER" not in _JUDGE_PROMPT_BASE


# ---------------------------------------------------------- concurrency


def _record(
    i: int,
    *,
    em: float = 0.0,
    evidence: str = "",
    pred_extracted: str = "x",
    pred_raw: str = "x",
) -> EvalRecord:
    return EvalRecord(
        conversation_id="c",
        qa_index=i,
        category="A",
        question="Q",
        reference=["x"],
        pred_extracted=pred_extracted,
        pred_raw=pred_raw,
        f1=0.5,
        em=em,
        evidence_text=evidence,
    )


def test_run_judge_scores_pred_raw_not_extracted():
    """The judge must see the true prose answer (pred_raw), not the date-collapsed
    pred_extracted — otherwise correct answers get marked WRONG (bug1)."""
    fake = _FakeClient(
        response=TeacherResponse(content='{"label": "CORRECT"}', finish_reason="stop")
    )
    client = JudgeClient(client=fake, concurrency=1, mode="base")
    record = _record(
        0,
        pred_extracted="January 2023",
        pred_raw="Jolene worked on an electrical engineering project in January 2023",
    )
    asyncio.run(run_judge([record], client))
    prompt = fake.last_messages[-1]["content"]
    assert "Generated answer: Jolene worked on an electrical engineering project" in prompt
    assert "Generated answer: January 2023" not in prompt


def test_run_judge_pred_raw_empty_falls_back_to_extracted():
    """When pred_raw is empty (older records), fall back to pred_extracted."""
    fake = _FakeClient(
        response=TeacherResponse(content='{"label": "CORRECT"}', finish_reason="stop")
    )
    client = JudgeClient(client=fake, concurrency=1, mode="base")
    record = _record(0, pred_extracted="pizza", pred_raw="")
    asyncio.run(run_judge([record], client))
    prompt = fake.last_messages[-1]["content"]
    assert "Generated answer: pizza" in prompt



def test_run_judge_respects_concurrency():
    fake = _FakeClient(
        response=TeacherResponse(content='{"label": "CORRECT"}', finish_reason="stop"),
        delay=0.03,
    )
    client = JudgeClient(client=fake, concurrency=2, mode="base")
    records = [_record(i) for i in range(5)]
    out = asyncio.run(run_judge(records, client))
    assert all(r.is_correct_judge is True for r in out)
    assert fake.max_in_flight <= 2


def test_run_judge_skip_em_one_bypasses_call():
    call_count = {"n": 0}

    class CountingClient:
        def chat(self, messages, tools):
            call_count["n"] += 1
            return TeacherResponse(content='{"label": "CORRECT"}', finish_reason="stop")

    client = JudgeClient(client=CountingClient(), concurrency=4, mode="base")
    records = [
        _record(0, em=1.0),
        _record(1, em=0.0),
        _record(2, em=1.0),
    ]
    out = asyncio.run(run_judge(records, client, skip_em_one=True))
    assert call_count["n"] == 1
    assert out[0].is_correct_judge is True and out[0].judge_text == "skipped: em=1"
    assert out[1].is_correct_judge is True
    assert out[2].is_correct_judge is True


def test_run_judge_threads_evidence_text_into_prompt():
    """with_evidence mode must pull EvalRecord.evidence_text through to the prompt."""
    fake = _FakeClient(
        response=TeacherResponse(content='{"label": "CORRECT"}', finish_reason="stop")
    )
    client = JudgeClient(client=fake, concurrency=1, mode="with_evidence")
    record = _record(0, evidence="Session 3 (9 June, 2023)\n- Bob: something")
    asyncio.run(run_judge([record], client))
    prompt = fake.last_messages[-1]["content"]
    assert "Session 3 (9 June, 2023)" in prompt
    assert "- Bob: something" in prompt


def test_run_judge_empty_input():
    client = JudgeClient(
        client=_FakeClient(response=TeacherResponse(content='{"label": "CORRECT"}')),
        concurrency=1,
        mode="base",
    )
    out = asyncio.run(run_judge([], client))
    assert out == []


# ---------------------------------------------------------- category=3 gold preprocessing


def test_preprocess_gold_open_domain_keeps_first_segment():
    """LoCoMo cat=3 references are ``main answer; paraphrastic context``."""
    out = preprocess_gold(3, ["jazz; the user prefers smooth jazz over bebop"])
    assert out == ["jazz"]


def test_preprocess_gold_no_semicolon_returns_stripped():
    out = preprocess_gold(3, ["just one chunk  "])
    assert out == ["just one chunk"]


def test_preprocess_gold_other_categories_passthrough():
    """Cat=4 gold strings legitimately contain ``;``; do not split there."""
    refs = ["Paris; the city of light", "August 22, 2023"]
    assert preprocess_gold(4, refs) == refs
    assert preprocess_gold(None, refs) == refs


def test_judge_applies_open_domain_gold_split():
    fake = _FakeClient(
        response=TeacherResponse(content='{"label": "CORRECT"}', finish_reason="stop")
    )
    client = JudgeClient(client=fake, concurrency=1, mode="base")
    asyncio.run(client.judge(
        question="What does the user prefer?",
        reference=["jazz; the user prefers smooth jazz over bebop"],
        pred="jazz",
        category=3,
    ))
    prompt = fake.last_messages[-1]["content"]
    assert "Gold answer: jazz" in prompt
    # The paraphrastic tail must NOT be passed to the judge.
    assert "smooth jazz" not in prompt


def test_run_judge_passes_int_categories_through():
    """run_judge converts EvalRecord.category (str) → int when calling judge."""
    captured: dict = {}

    class Capturer:
        def chat(self, messages, tools):
            captured["prompt"] = messages[-1]["content"]
            return TeacherResponse(content='{"label": "CORRECT"}', finish_reason="stop")

    client = JudgeClient(client=Capturer(), concurrency=1, mode="base")
    record = EvalRecord(
        conversation_id="c", qa_index=0, category="3",  # str-typed category
        question="Q", reference=["alpha; beta"], pred_extracted="alpha",
        pred_raw="alpha", f1=1.0, em=1.0,
    )
    asyncio.run(run_judge([record], client))
    assert "Gold answer: alpha" in captured["prompt"]
    assert "beta" not in captured["prompt"]
