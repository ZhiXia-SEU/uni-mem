"""Reward-side graded LLM judge for the memory QA episode (B1 / Phase A).

In external-answerer mode the agent only manages memory; a frozen answerer
synthesizes the final answer, and THIS client decides whether that answer is
correct against the LoCoMo gold (+ ground-truth evidence). Its binary verdict
``A(q)`` replaces F1 as the episode's outcome anchor — see
``docs/rl_event_credit/plan.md`` "Phase A".

Why a SEPARATE class from ``eval.llm_judge.JudgeClient`` (do not reuse it):
  The eval judge is built for offline scoring — ``temperature=0.1``, no cache,
  and fail-SOFT (a terminal failure returns WRONG instead of raising). On the
  reward path every one of those is wrong:

  * temperature=0 is MANDATORY. GRPO group-relative advantage requires that
    within a sibling group the only source of reward variance is the policy.
    A judge that samples (T>0) can score two identical (pred, gold, evidence)
    triples differently — the same class of bug as the answerer's T>0
    (commit de5535a). Asserted in ``__init__``.
  * fail-LOUD. A dead relay must HALT the trainer (raise), never silently mark
    every QA WRONG — silent reward corruption poisons advantage far worse than
    a stopped run. Mirrors ``ExternalAnswererError``.
  * Ray-picklable. ``__getstate__`` drops the live client so the object can be
    cloudpickled into a TaskRunner actor via env_args (same reason as the
    answerer).
  * cached. Verdicts are memoized on (mode, model, question, preprocessed gold,
    pred, evidence) so repeated identical triples within a batch cost one call.

We still REUSE ``llm_judge``'s ``preprocess_gold`` (cat=3 ';'-split) and
``_extract_label`` (CORRECT/WRONG JSON/regex parse) + the verbatim mem0 prompt
templates, so the reward verdict uses the same adjudication rules as the eval
J-score and the two stay apples-to-apples.

Construction shape mirrors ``utils.external_answerer.ExternalAnswerer``.
"""
from __future__ import annotations

import os
import time
from typing import Any, Sequence

from ..eval.llm_judge import (
    _JUDGE_PROMPT_BASE,
    _JUDGE_PROMPT_MEM0_BASE,
    _JUDGE_PROMPT_WITH_EVIDENCE,
    _extract_label,
    preprocess_gold,
)
from ..utils.metrics import strip_thinking

JudgeMode = str  # "base" | "with_evidence" | "mem0_base"


class RewardJudgeError(RuntimeError):
    """Raised when the judge exhausts retries. Original exception is chained."""


class RewardJudge:
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_retries: int = 10,
        backoff_initial: float = 1.0,
        backoff_max: float = 60.0,
        timeout: float = 60.0,
        max_tokens: int = 512,
        mode: JudgeMode = "with_evidence",
    ):
        if float(temperature) != 0.0:
            raise ValueError(
                f"RewardJudge requires temperature=0.0 (got {temperature}). "
                "A sampling judge can score identical (pred, gold, evidence) triples "
                "differently and contaminate GRPO group-relative advantage with judge "
                "noise — same class of bug as commit de5535a."
            )
        if int(max_retries) < 1:
            raise ValueError(f"max_retries must be >= 1 (got {max_retries})")
        if mode not in ("base", "with_evidence", "mem0_base"):
            raise ValueError(
                f"mode must be 'base', 'with_evidence', or 'mem0_base' (got {mode!r})"
            )

        # Defer OpenAI client construction (same Ray-picklability reason as the
        # answerer: the SDK wraps an httpx pool whose threading.RLock breaks
        # cloudpickle). Resolve env vars driver-side; rebuild lazily per worker.
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self._timeout = float(timeout)
        self._client = None
        self.model = str(model)
        self.temperature = 0.0
        self.max_retries = int(max_retries)
        self.backoff_initial = float(backoff_initial)
        self.backoff_max = float(backoff_max)
        self.max_tokens = int(max_tokens)
        self.mode: JudgeMode = mode
        self._template = {
            "base": _JUDGE_PROMPT_BASE,
            "with_evidence": _JUDGE_PROMPT_WITH_EVIDENCE,
            "mem0_base": _JUDGE_PROMPT_MEM0_BASE,
        }[mode]
        # Verdict memo: key -> bool. Cleared on unpickle (per-worker, see
        # __getstate__) so a stale cache never crosses process boundaries.
        self._cache: dict[tuple, bool] = {}

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI  # lazy: keep package import side-effect-free

            self._client = OpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout=self._timeout,
                max_retries=0,
            )
        return self._client

    def __getstate__(self):
        # Drop the live client (non-picklable httpx pool) AND the cache (a fresh
        # worker starts cold rather than shipping a possibly-large dict over the
        # wire) so this object cloudpickles into Ray actors.
        state = self.__dict__.copy()
        state["_client"] = None
        state["_cache"] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._cache is None:  # defensive: legacy pickles without the field
            self._cache = {}

    def _cache_key(
        self, *, question: str, gold: Sequence[str], pred: str, evidence: str
    ) -> tuple:
        # Mirrors plan.md: (mode, model, question, preprocess_gold(gold), pred, evidence).
        # gold is already preprocessed by the caller; freeze to a tuple so it hashes.
        return (
            self.mode,
            self.model,
            question,
            tuple(gold),
            pred,
            evidence if self.mode == "with_evidence" else "",
        )

    def judge(
        self,
        *,
        question: str,
        reference: Sequence[str],
        pred: str,
        evidence: str = "",
        category: int | None = None,
    ) -> bool:
        """Return True iff the judge labels ``pred`` CORRECT. Raises after retries.

        Adjudication rules + gold preprocessing are shared verbatim with the eval
        J-score (``llm_judge.preprocess_gold`` / ``_extract_label``) so the reward
        outcome and the reported J-score never diverge in interpretation.
        """
        from openai import APIConnectionError, APIError, APITimeoutError  # lazy

        gold_refs = preprocess_gold(category, list(reference)) if reference else []
        pred_text = strip_thinking(pred).strip() or "(empty)"
        evidence_text = evidence or ""

        key = self._cache_key(
            question=question, gold=gold_refs, pred=pred_text, evidence=evidence_text
        )
        if key in self._cache:
            return self._cache[key]

        fmt_kwargs: dict[str, Any] = {
            "question": question,
            "answer": " | ".join(gold_refs) if gold_refs else "(none)",
            "response": pred_text,
        }
        if self.mode == "with_evidence":
            fmt_kwargs["evidence_context"] = evidence_text or "(no evidence available)"
        prompt = self._template.format(**fmt_kwargs)
        messages = [{"role": "user", "content": prompt}]

        last_exc: Exception | None = None
        # ValueError covers an HTTP 200 whose content carries no extractable
        # CORRECT/WRONG label — retried like a transient error (mirrors eval's
        # _UnparseableVerdict) rather than silently collapsing to WRONG.
        retriable = (APIConnectionError, APITimeoutError, APIError, ValueError)

        for attempt in range(self.max_retries):
            try:
                resp = self._get_client().chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                content = resp.choices[0].message.content or ""
                label = _extract_label(content)
                if label is None:
                    raise ValueError(f"judge returned no parseable verdict: {content[:200]!r}")
                verdict = label == "CORRECT"
                self._cache[key] = verdict
                return verdict
            except retriable as e:  # noqa: PERF203
                last_exc = e
                if attempt == self.max_retries - 1:
                    break
                delay = min(self.backoff_initial * (2 ** attempt), self.backoff_max)
                time.sleep(delay)

        raise RewardJudgeError(
            f"reward judge failed after {self.max_retries} attempts"
        ) from last_exc
