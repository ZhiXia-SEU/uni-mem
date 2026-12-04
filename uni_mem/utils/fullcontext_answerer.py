"""Full-context oracle answerer for the LoCoMo full-context baseline.

Shape mirrors ``uni_mem/utils/external_answerer.ExternalAnswerer`` — same
temperature=0 contract, same ANSWERER_SYSTEM_PROMPT, same retry loop — but the
user message packs the ENTIRE conversation into the prompt instead of a
retrieved memory list. Measures the upper bound of the answerer + judge stack
on oracle context (no retrieval, no memory).
"""
from __future__ import annotations

import os
import time

from ..prompts.answerer import (
    ANSWERER_STRICT_FALLBACK_CLAUSE,
    ANSWERER_SYSTEM_PROMPT,
)
from .external_answerer import (
    DEFAULT_CONTENT_FILTER_BACKOFF,
    DEFAULT_CONTENT_FILTER_MAX_RETRIES,
    _CompletionContentFiltered,
    _is_content_filter_error,
)


class FullContextAnswererError(RuntimeError):
    """Raised when the full-context answerer exhausts retries."""


class FullContextAnswerer:
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_retries: int = 5,
        backoff_initial: float = 1.0,
        backoff_max: float = 30.0,
        timeout: float = 120.0,
        max_tokens: int = 512,
        strict_unknown_fallback: bool = False,
        content_filter_max_retries: int = DEFAULT_CONTENT_FILTER_MAX_RETRIES,
        content_filter_backoff: float = DEFAULT_CONTENT_FILTER_BACKOFF,
        content_filter_fallback: str | None = "unknown",
    ):
        if float(temperature) != 0.0:
            raise ValueError(
                f"FullContextAnswerer requires temperature=0.0 (got {temperature})."
            )
        if int(max_retries) < 1:
            raise ValueError(f"max_retries must be >= 1 (got {max_retries})")
        if int(content_filter_max_retries) < 1:
            raise ValueError(
                f"content_filter_max_retries must be >= 1 (got {content_filter_max_retries})"
            )
        if float(content_filter_backoff) < 0.0:
            raise ValueError(
                f"content_filter_backoff must be >= 0 (got {content_filter_backoff})"
            )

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
        self.strict_unknown_fallback = bool(strict_unknown_fallback)
        self.content_filter_max_retries = int(content_filter_max_retries)
        self.content_filter_backoff = float(content_filter_backoff)
        self.content_filter_fallback = (
            None if content_filter_fallback is None else str(content_filter_fallback)
        )

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout=self._timeout,
                max_retries=0,
            )
        return self._client

    def synthesize(
        self,
        question: str,
        conversation_text: str,
        *,
        reference_date: str = "",
    ) -> str:
        from openai import APIConnectionError, APIError, APITimeoutError

        system_prompt = ANSWERER_SYSTEM_PROMPT.format(
            reference_date=reference_date or "unknown",
            strict_fallback=(
                ANSWERER_STRICT_FALLBACK_CLAUSE if self.strict_unknown_fallback else ""
            ),
        )
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Full conversation transcript:\n{conversation_text or '(empty)'}\n\n"
            f"Answer:"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        last_exc: Exception | None = None
        retriable = (APIConnectionError, APITimeoutError, APIError, ValueError)
        # Decoupled budgets + flat filter delay — mirrors ExternalAnswerer
        # (see external_answerer module docstring for the reasoning).
        infra_failures = 0
        content_filter_hits = 0
        while True:
            try:
                resp = self._get_client().chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                choice = resp.choices[0]
                content = choice.message.content
                if not content or not content.strip():
                    if getattr(choice, "finish_reason", None) == "content_filter":
                        raise _CompletionContentFiltered(
                            "completion filtered by upstream content policy "
                            "(finish_reason=content_filter)"
                        )
                    raise ValueError("answerer returned empty content")
                return content.strip()
            except retriable as e:
                last_exc = e
                if self.content_filter_fallback is not None and _is_content_filter_error(e):
                    content_filter_hits += 1
                    if content_filter_hits >= self.content_filter_max_retries:
                        print(
                            "[fullcontext-answerer] content_filter persisted after "
                            f"{content_filter_hits} filtered attempt(s); returning "
                            f"fallback answer {self.content_filter_fallback!r} for "
                            f"question: {question[:120]!r}",
                            flush=True,
                        )
                        return self.content_filter_fallback
                    delay = self.content_filter_backoff
                else:
                    infra_failures += 1
                    if infra_failures >= self.max_retries:
                        break
                    delay = min(
                        self.backoff_initial * (2 ** (infra_failures - 1)),
                        self.backoff_max,
                    )
                time.sleep(delay)

        raise FullContextAnswererError(
            f"full-context answerer failed after {self.max_retries} attempts"
        ) from last_exc
