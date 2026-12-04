"""GPT-4o LLM-as-judge for Phase 5 evaluation.

The existing ``base`` and ``with_evidence`` prompt text is verbatim from
https://github.com/mem0ai/memory-benchmarks/blob/main/benchmarks/locomo/prompts.py
so our LoCoMo numbers are apples-to-apples with mem0's published baseline.
Four variants:

* ``base`` — {question, gold, response} only. Use when evidence isn't available.
* ``with_evidence`` — adds a resolved conversation block from ``evidence_text``
  and one extra rule ("EVIDENCE SUPPORTS ANSWER"). This is what mem0's paper
  numbers in Table 2 were produced with, and it's the default.
* ``mem0_base`` — the standalone template transcribed from the supplied Mem0
  judge screenshot (first image); question, gold, and response only. Opt-in.
* ``mem_r2`` — the concise screenshot template with generous same-topic/date
  grading; question, gold, and response only. Opt-in.

Judge output is JSON with ``"label": "CORRECT" | "WRONG"`` (reasoning is optional);
we fall back to a regex scan if the model emits prose around the JSON. If a
response yields no extractable label (empty / truncated / prose-only), the live
``JudgeClient.judge`` path raises ``_UnparseableVerdict`` *inside* the retry loop
so it's retried like a transient error rather than silently scored WRONG. Only
after retries are exhausted does it fall back to ``is_correct=False`` (marked
``judge_unparseable:`` so it's distinguishable from network ``judge_error:``).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Iterable, Literal, Protocol

from ..sft.teacher_client import OpenAITeacherClient, TeacherResponse
from ..utils.metrics import strip_thinking
from .report import EvalRecord

logger = logging.getLogger(__name__)


class _UnparseableVerdict(Exception):
    """Judge returned HTTP 200 but no extractable CORRECT/WRONG label.

    Raised *inside* the retry loop so an unparseable / empty / truncated verdict
    is retried like a transient error instead of silently collapsing to WRONG
    (which would mis-penalize the agent and bias J-score downward). The offending
    text is truncated for the log / judgment marker.
    """

    def __init__(self, text: str):
        super().__init__((text or "")[:200])



_JUDGE_PROMPT_BASE = """Label the generated answer as CORRECT or WRONG.

## Rules

1. **PARTIAL CREDIT**: If the generated answer includes AT LEAST ONE correct item from the gold answer's list, mark CORRECT. Getting 1 out of 2, 2 out of 4, etc. is always acceptable. Only mark WRONG if NONE of the gold answer items appear.

2. **PARAPHRASES COUNT**: Same concept in different words is CORRECT. "Chocolate raspberry tart" = "chocolate cake with raspberries". "Shelter meal service" = "volunteering at a homeless shelter". Emotions and sentiments in the same positive/negative family count as paraphrases: "proud" = "fulfilled" = "accomplished"; "huge success" = "relieved" = "thrilled" (all express positive achievement). Judge semantic meaning, not exact wording.

3. **EXTRA DETAIL IS FINE**: A longer answer that includes the gold answer's key facts plus additional information is CORRECT. Never penalize for being more detailed or specific. If the generated answer adds extra descriptive details beyond the gold answer while still referencing the same core entity or concept, mark CORRECT.

4. **DATE TOLERANCE**: Dates within 14 days of each other are CORRECT. Durations within 50% are CORRECT (e.g., "5 months" matches "six months"; "19 days" matches "two weeks"). Relative dates ("few days before November") match specific dates in the same window. A specific date (e.g., "February 2020") that is consistent with a vague reference (e.g., "a few years ago" relative to 2023) is CORRECT. Converting "last year" to the actual year (e.g., "2022" when conversations are in 2023) is CORRECT.

5. **SEMANTIC OVERLAP**: Judge whether the generated answer addresses the same topic and captures the core idea of the gold answer. Different wording, phrasing, or level of detail should not result in WRONG if the underlying concept matches. For EMOTIONS and FEELINGS questions, answers expressing sentiments in the same valence (positive/negative) about the same event are CORRECT — do not require the exact same emotion word.

6. **SAME REFERENT**: If the generated answer mentions or references the same named entity, character, person, or concept as the gold answer, mark CORRECT — even if the generated answer provides a different physical description or includes additional details. The key question is: does the generated answer identify the same core entity? If yes, it is CORRECT.

7. **FOCUS ON KNOWLEDGE, NOT WORDING**: The goal is to assess whether the system recalled the right fact. Minor differences in specificity, phrasing, or scope should not result in WRONG. Only mark WRONG when the generated answer demonstrates a genuinely different or incorrect understanding.

## ONLY mark WRONG if:
- The generated answer contains ZERO correct items from the gold answer
- The answer addresses a completely different topic

## Question
Question: {question}
Gold answer: {answer}
Generated answer: {response}

Return JSON with "reasoning" (one sentence) and "label" (CORRECT or WRONG). Do NOT include both labels."""


# Mem0's get_judge_prompt_with_evidence() injects one extra rule (#5 EVIDENCE
# SUPPORTS ANSWER) and a {evidence_context} block before the question. We keep
# the rule numbering identical to mem0 (original 5-7 shift to 6-8).
_JUDGE_PROMPT_WITH_EVIDENCE = """Label the generated answer as CORRECT or WRONG.

## Rules

1. **PARTIAL CREDIT**: If the generated answer includes AT LEAST ONE correct item from the gold answer's list, mark CORRECT. Getting 1 out of 2, 2 out of 4, etc. is always acceptable. Only mark WRONG if NONE of the gold answer items appear.

2. **PARAPHRASES COUNT**: Same concept in different words is CORRECT. "Chocolate raspberry tart" = "chocolate cake with raspberries". "Shelter meal service" = "volunteering at a homeless shelter". Emotions and sentiments in the same positive/negative family count as paraphrases: "proud" = "fulfilled" = "accomplished"; "huge success" = "relieved" = "thrilled" (all express positive achievement). Judge semantic meaning, not exact wording.

3. **EXTRA DETAIL IS FINE**: A longer answer that includes the gold answer's key facts plus additional information is CORRECT. Never penalize for being more detailed or specific. If the generated answer adds extra descriptive details beyond the gold answer while still referencing the same core entity or concept, mark CORRECT.

4. **DATE TOLERANCE**: Dates within 14 days of each other are CORRECT. Durations within 50% are CORRECT (e.g., "5 months" matches "six months"; "19 days" matches "two weeks"). Relative dates ("few days before November") match specific dates in the same window. A specific date (e.g., "February 2020") that is consistent with a vague reference (e.g., "a few years ago" relative to 2023) is CORRECT. Converting "last year" to the actual year (e.g., "2022" when conversations are in 2023) is CORRECT.

5. **EVIDENCE SUPPORTS ANSWER**: If the evidence corroborates the generated answer, mark CORRECT — even when the generated answer diverges from the gold answer. The gold answer may be wrong or oversimplified; if the generated answer provides a more accurate or better-supported conclusion based on the evidence, that is acceptable. Use evidence only to ACCEPT answers, never to reject them more strictly.

6. **SEMANTIC OVERLAP**: Judge whether the generated answer addresses the same topic and captures the core idea of the gold answer. Different wording, phrasing, or level of detail should not result in WRONG if the underlying concept matches. For EMOTIONS and FEELINGS questions, answers expressing sentiments in the same valence (positive/negative) about the same event are CORRECT — do not require the exact same emotion word.

7. **SAME REFERENT**: If the generated answer mentions or references the same named entity, character, person, or concept as the gold answer, mark CORRECT — even if the generated answer provides a different physical description or includes additional details. The key question is: does the generated answer identify the same core entity? If yes, it is CORRECT.

8. **FOCUS ON KNOWLEDGE, NOT WORDING**: The goal is to assess whether the system recalled the right fact. Minor differences in specificity, phrasing, or scope should not result in WRONG. Only mark WRONG when the generated answer demonstrates a genuinely different or incorrect understanding.

## ONLY mark WRONG if:
- The generated answer contains ZERO correct items from the gold answer
- The answer addresses a completely different topic
- The evidence clearly contradicts the generated answer

## Evidence
{evidence_context}

## Question
Question: {question}
Gold answer: {answer}
Generated answer: {response}

Return JSON with "reasoning" (one sentence) and "label" (CORRECT or WRONG). Do NOT include both labels."""


# First supplied screenshot, preserving its wording and paragraph structure
# (visual line wrapping removed). Only placeholders are renamed to match the
# existing formatter: gold_answer -> answer, generated_answer -> response.
_JUDGE_PROMPT_MEM0_BASE = """Your task is to label an answer to a question as "CORRECT" or "WRONG". You will be given the following data: (1) a question (posed by one user to another user), (2) a ‘gold’ (ground truth) answer, (3) a generated answer which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations. The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like ‘last Tuesday’ or ‘next month’), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., ‘May 7th’ vs ‘7 May’), consider it CORRECT if it’s the same date.

Now it’s time for the real question:
Question: {question}
Gold answer: {answer}
Generated answer: {response}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG. Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label"."""


# Supplied mem_r2 screenshot, with visual line wrapping removed. Placeholder
# names match the existing formatter: gold_answer -> answer,
# generated_answer -> response. Keep both output instructions as supplied.
_JUDGE_PROMPT_MEM_R2 = """Your task is to label an answer to a question as ’CORRECT’ or ’WRONG’.
You will be given:
(1) a question, (2) a gold (ground truth) answer, (3) a generated answer.

The gold answer is usually concise; the generated answer may be longer.
Be generous: if the generated answer touches on the same topic/date as the gold, count CORRECT. Different formats for the same date (e.g. "May 7" vs "7 May") are CORRECT.

Question: {question}
Gold answer: {answer}
Generated answer: {response}

First give a one-sentence reasoning, then finish with CORRECT or WRONG. Do NOT include both.

Return a JSON object with key "label" whose value is exactly "CORRECT" or "WRONG"."""


JudgeMode = Literal["base", "with_evidence", "mem0_base", "mem_r2"]

_LABEL_RE = re.compile(r'"label"\s*:\s*"?(CORRECT|WRONG)"?', re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)


# Mem0 official prompts.py:preprocess_answer — open-domain (cat=3) gold answers
# are a list joined by ";", but only the first segment is the canonical answer.
# The rest is paraphrastic context that, when handed to the judge as a literal
# gold string, makes the judge over-strict. Mirror that preprocessing here so
# our cat=3 numbers are apples-to-apples with mem0 paper.
LOCOMO_OPEN_DOMAIN_CATEGORY = 3


def preprocess_gold(category: int | None, references: list[str]) -> list[str]:
    """Apply mem0's per-category gold preprocessing. Currently only cat=3."""
    if category != LOCOMO_OPEN_DOMAIN_CATEGORY:
        return list(references)
    out: list[str] = []
    for ref in references:
        s = str(ref)
        if ";" in s:
            out.append(s.split(";", 1)[0].strip())
        else:
            out.append(s.strip())
    return out


class _ChatClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict]) -> TeacherResponse: ...


def _strip_code_fence(text: str) -> str:
    """Strip a surrounding ``` ...``` / ```json ... ``` fence if present.

    GPT-4o sometimes wraps its JSON verdict in a markdown code fence when the
    prompt context is long. Stripping here lets the first ``json.loads`` pass
    in ``_parse_json_verdict`` succeed instead of falling through to the
    substring / regex paths.
    """
    m = _CODE_FENCE_RE.match(text)
    return m.group(1) if m else text


def _extract_label(text: str) -> str | None:
    """Pull a normalized ``CORRECT``/``WRONG`` label out of a judge response.

    Parsing order (shared by ``_parse_json_verdict`` and the retry path):
    1. ``json.loads`` on the full (fence-stripped) text.
    2. ``json.loads`` on the first ``{...}`` span.
    3. Regex-scan for ``"label": "CORRECT"|"WRONG"``.
    Returns the uppercased label or ``None`` when nothing matches.
    """
    out_text = _strip_code_fence(text or "")
    label: str | None = None

    try:
        obj = json.loads(out_text)
        if isinstance(obj, dict):
            label = str(obj.get("label", "")).strip().upper() or None
    except (json.JSONDecodeError, ValueError):
        pass

    if label is None:
        # Second pass: grab the first {...} blob.
        start = out_text.find("{")
        end = out_text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(out_text[start : end + 1])
                if isinstance(obj, dict):
                    label = str(obj.get("label", "")).strip().upper() or None
            except (json.JSONDecodeError, ValueError):
                pass

    if label is None:
        m = _LABEL_RE.search(out_text)
        if m:
            label = m.group(1).upper()

    return label if label in ("CORRECT", "WRONG") else None


def _parse_json_verdict(text: str) -> dict[str, Any]:
    """Extract ``is_correct`` from a judge response (non-retrying entry point).

    Used where retry isn't available; an unparseable verdict falls back to
    ``is_correct=False`` + warning. The live ``JudgeClient.judge`` path instead
    raises ``_UnparseableVerdict`` inside the retry loop (see ``judge``).
    """
    out_text = _strip_code_fence(text or "")
    label = _extract_label(text)

    if label == "CORRECT":
        return {"is_correct": True, "judgment": out_text}
    if label == "WRONG":
        return {"is_correct": False, "judgment": out_text}

    logger.warning("Judge response did not contain a parseable verdict: %r", out_text[:200])
    return {"is_correct": False, "judgment": out_text}


class JudgeClient:
    """Async-friendly wrapper around an OpenAI-compatible chat client.

    ``mode="with_evidence"`` is the mem0 paper default and requires each
    ``judge()`` call to pass a resolved ``evidence`` string (usually
    ``EvalRecord.evidence_text``). ``mode="base"`` drops the evidence slot.
    ``mode="mem0_base"`` uses the separate screenshot template without evidence.
    ``mode="mem_r2"`` uses the concise screenshot template without evidence.
    """

    def __init__(
        self,
        *,
        client: _ChatClient | None = None,
        model: str = "gpt-4o-2024-11-20",
        api_key: str | None = None,
        base_url: str | None = None,
        concurrency: int = 8,
        temperature: float = 0.1,
        max_tokens: int = 512,
        mode: JudgeMode = "with_evidence",
        max_retries: int = 10,
        backoff_initial: float = 1.0,
        backoff_max: float = 60.0,
        extra_body: dict | None = None,
    ):
        if mode == "with_evidence":
            template = _JUDGE_PROMPT_WITH_EVIDENCE
        elif mode == "base":
            template = _JUDGE_PROMPT_BASE
        elif mode == "mem0_base":
            template = _JUDGE_PROMPT_MEM0_BASE
        elif mode == "mem_r2":
            template = _JUDGE_PROMPT_MEM_R2
        else:
            raise ValueError(f"Unknown judge mode: {mode!r}")
        if client is None:
            client = OpenAITeacherClient(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                max_tokens=max_tokens,
                # Vendor request-body fields for a relay-served judge. Load-bearing
                # when the judge model rejects a plain call: without it every judge
                # call raises, and the ``except Exception`` fallback below scores
                # each record is_correct=False — a J-score that silently collapses
                # to 0.0 while the report still renders normally. Endpoint-specific
                # (an OpenAI judge 400s on the same field), so never a default.
                extra_body=extra_body,
            )
        self._client: _ChatClient = client
        # Bind the semaphore lazily to whichever event loop is running when
        # judge() is first awaited, and rebind if a *different* loop shows up.
        # run_eval can call asyncio.run(run_judge(...)) more than once (agentic
        # pass, then mem0-aligned pass) reusing the same JudgeClient; a Semaphore
        # built in __init__ binds to the first loop and then raises
        # "bound to a different event loop" on the second asyncio.run.
        self._concurrency = int(concurrency)
        self._sem: asyncio.Semaphore | None = None
        self._sem_loop: asyncio.AbstractEventLoop | None = None
        self.model = model
        self.mode: JudgeMode = mode
        self._template = template
        self.max_retries = int(max_retries)
        self.backoff_initial = float(backoff_initial)
        self.backoff_max = float(backoff_max)

    def _get_sem(self) -> asyncio.Semaphore:
        """Return a semaphore bound to the currently running event loop.

        Rebuilt whenever the running loop differs from the one the current
        semaphore was created on, so a JudgeClient reused across multiple
        asyncio.run(...) calls doesn't trip "bound to a different event loop".
        """
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:
            self._sem = asyncio.Semaphore(self._concurrency)
            self._sem_loop = loop
        return self._sem

    async def judge(
        self,
        *,
        question: str,
        reference: list[str],
        pred: str,
        evidence: str = "",
        category: int | None = None,
    ) -> dict[str, Any]:
        from ..utils.retry import retry_call_async

        gold_refs = preprocess_gold(category, reference) if reference else []
        fmt_kwargs: dict[str, Any] = {
            "question": question,
            "answer": " | ".join(gold_refs) if gold_refs else "(none)",
            "response": strip_thinking(pred).strip() or "(empty)",
        }
        if self.mode == "with_evidence":
            fmt_kwargs["evidence_context"] = evidence or "(no evidence available)"
        prompt = self._template.format(**fmt_kwargs)
        messages = [{"role": "user", "content": prompt}]

        async def _call_and_parse() -> dict[str, Any]:
            # Call + parse together so an HTTP 200 with an unextractable verdict
            # (empty / truncated / prose-only) raises _UnparseableVerdict and is
            # retried like a transient error, instead of silently collapsing to
            # WRONG. retry_call_async treats both as retriable (Exception).
            resp = await asyncio.to_thread(self._client.chat, messages, [])
            content = resp.content or ""
            label = _extract_label(content)
            if label is None:
                raise _UnparseableVerdict(content)
            return {"is_correct": label == "CORRECT", "judgment": _strip_code_fence(content)}

        async with self._get_sem():
            try:
                return await retry_call_async(
                    _call_and_parse,
                    max_retries=self.max_retries,
                    backoff_initial=self.backoff_initial,
                    backoff_max=self.backoff_max,
                    logger=logger,
                    what="judge",
                )
            except _UnparseableVerdict as e:
                # Exhausted retries on a parseable-content failure. Mark distinctly
                # from network errors (judge_error) so these are greppable, and
                # keep is_correct=False to stay consistent with the legacy
                # non-retrying _parse_json_verdict fallback.
                logger.error(
                    "Judge returned unparseable verdict after %d retries: %r",
                    self.max_retries, str(e),
                )
                return {"is_correct": False, "judgment": f"judge_unparseable: {e}"}
            except Exception as e:  # noqa: BLE001
                logger.error(
                    "Judge call failed after %d retries: %s", self.max_retries, e,
                )
                return {"is_correct": False, "judgment": f"judge_error: {type(e).__name__}: {e}"}


async def run_judge(
    records: Iterable[EvalRecord],
    judge: JudgeClient,
    *,
    skip_em_one: bool = False,
) -> list[EvalRecord]:
    """Annotate each record in-place with ``is_correct_judge`` + ``judge_text``.

    When ``judge.mode == "with_evidence"``, each record's ``evidence_text``
    is passed through; records with empty evidence render as "(no evidence
    available)" in the prompt (still a valid judge call, just less informed).
    """
    rs = list(records)
    sem_tasks: list[asyncio.Task[Any]] = []

    async def _judge_one(idx: int, record: EvalRecord) -> None:
        if skip_em_one and record.em >= 1.0:
            record.is_correct_judge = True
            record.judge_text = "skipped: em=1"
            return
        cat: int | None
        try:
            cat = int(record.category)
        except (TypeError, ValueError):
            cat = None
        verdict = await judge.judge(
            question=record.question,
            reference=record.reference,
            # Judge the true answer prose. pred_raw is the un-extracted answer
            # (report.build_eval_records); pred_extracted is the heuristic
            # extract_answer form which can collapse prose to a bare date and make
            # the judge mark correct answers WRONG. Fall back to extracted only when
            # raw is empty (older records / paths without a raw answer).
            pred=record.pred_raw or record.pred_extracted,
            evidence=getattr(record, "evidence_text", "") or "",
            category=cat,
        )
        record.is_correct_judge = bool(verdict.get("is_correct", False))
        record.judge_text = str(verdict.get("judgment", ""))

    for i, r in enumerate(rs):
        sem_tasks.append(asyncio.create_task(_judge_one(i, r)))
    if sem_tasks:
        await asyncio.gather(*sem_tasks)
    return rs
