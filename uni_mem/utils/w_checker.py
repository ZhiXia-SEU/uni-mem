"""Reward-side strict-W fidelity checker + injectable W-probe (Phase D / B3).

This is the load-bearing wall of the event-credit design (see
``docs/rl_event_credit_design.md`` "§W-probe 是承重墙"). ``W(q,e)`` is the
*privileged* write-side label: does the query-time live memory store contain a
memory that **faithfully** preserves the fact value(s) needed to answer ``q``'s
gold answer — proper nouns / dates / quantities verbatim, NOT merely
topically-related? The whole conditional-attribution scheme (write loop vs
retrieval loop, the noise-floor exemption) hinges on strict-``W`` being a
trustworthy proxy for answerability, so this checker is deliberately STRICT.

Two pieces:

* ``WChecker`` — the LLM call. Clones ``ExternalAnswerer`` / ``RewardJudge``'s
  construction shape (T=0 asserted, ``__getstate__`` drops the live client so it
  cloudpickles into Ray actors, terminal failure raises ``WCheckerError`` =
  fail-LOUD). Reuses ``llm_judge``'s ``preprocess_gold`` + ``_extract_label`` so
  the CORRECT/WRONG parse matches the eval J-score and reward judge verbatim.

  Cache key = ``(model, question, preprocess_gold(gold), evidence, memory)`` —
  **policy-INDEPENDENT** (no pred / no rollout-varying field), so identical
  (gold, evidence, memory) triples across siblings AND across the whole batch hit
  the cache. This is the opposite of the A(q) judge (whose key includes pred and
  so rarely hits); keep the two caches SEPARATE (do not share an instance) so the
  high-hit W cache is not polluted by the low-hit A keys.

* ``WProbe`` — the injectable "how do we find the candidate memory" strategy that
  resolves the circular dependency the design flags (you can't ask "is the
  answer in the store" without first FINDING the candidate memory, and the only
  way to find it is embedding search, which has ``recall < 1``):

    - **scheme "A"** (default, high-recall approximation): ``search(gold_answer,
      top_k = search_k ≫ training k)`` → candidate memories → ``WChecker`` judges
      each. Trades "probe k is large enough that false negatives are negligible"
      for independence from the trained retriever. The false-negative rate at
      large k MUST be measured offline on the A800 before trusting strict-W (G2).
    - **scheme "B"** (full store + checker): ``get_all(run_id)`` → ``WChecker``
      judges every memory. ``W`` is then truly independent of retrieval, at a
      cost of ``O(store size)`` LLM calls per (q) — must be folded into the
      reward-side QPS budget (G1).

  ``WProbe`` is pure orchestration (no live client of its own; it holds a
  ``WChecker``), so it pickles into Ray actors as long as the checker does.

The whole W probe is **default OFF**: when no ``WProbe`` is injected into the env
the probe never runs and ``per_qa_W`` stays None-filled. Phase D ships the signal
*carried-but-unused*; Phase E is the first consumer (write-loop attribution).

⚠ **W=None semantics for Phase E (engineering decision, baked here):** ``None``
means "could not probe" — no checker wired, excluded/unscorable category, no gold
answer, or a fail-soft on a backend hiccup. It is NOT "the store lacks the
answer" (that is ``0.0``). Phase E must therefore **EXCLUDE** None-W QAs from
write-loop scoring (mirroring ``PerEventRetrieval``'s recall-undefined exclusion),
never fold None in as W=0 — counting a probe failure as a write failure would
push the policy toward "write less" on exactly the QAs we failed to measure.
"""
from __future__ import annotations

import os
import time
from typing import Any, Sequence

from ..eval.llm_judge import _extract_label, preprocess_gold
from ..utils.metrics import strip_thinking

CheckMode = str  # "base" | "with_evidence"


class WCheckerError(RuntimeError):
    """Raised when the W-checker exhausts retries. Original exception is chained."""


# Strict fidelity prompt. The bar is deliberately HIGHER than the eval/answer
# judge: there we ask "is this ANSWER correct"; here we ask "does this MEMORY
# verbatim PRESERVE the fact value needed to answer". Topical overlap is NOT
# enough — the design's "用户养了宠物" vs "领养了叫 Max 的狗" example is exactly the
# false positive a loose check would wave through. Output mirrors the judge's
# JSON ``{"reasoning": ..., "label": "CORRECT"|"WRONG"}`` so ``_extract_label``
# parses it unchanged (CORRECT = the memory faithfully supports the gold answer).
_W_PROMPT_BASE = """You are auditing whether a stored MEMORY faithfully preserves the fact needed to answer a question.

Mark CORRECT only if the MEMORY itself contains the specific fact value(s) — the exact named entities, dates, numbers, or quantities — required to produce the GOLD ANSWER. Be STRICT:

1. **FACT VALUE MUST BE PRESENT**: The concrete answer value has to be recoverable from the memory text alone. "The user adopted a dog named Max in 2019" supports "What is the dog's name?" (Max is there). "The user has a pet" does NOT — it is merely on-topic, the name is absent.
2. **TOPICAL OVERLAP IS NOT ENOUGH**: A memory about the right subject that omits the asked-for value is WRONG. Do not give credit for being "related".
3. **VERBATIM SPECIFICS**: Proper nouns, dates, and quantities must match (date tolerance: within ~14 days / durations within ~50% count, mirroring the answer judge).
4. **PARTIAL GOLD**: If the gold answer lists several items, the memory supporting AT LEAST ONE of them is CORRECT.

## Question
Question: {question}
Gold answer: {answer}

## Stored memory
{memory}

Return JSON with "reasoning" (one sentence) and "label" (CORRECT or WRONG). Do NOT include both labels."""


# with_evidence variant: also show the ground-truth evidence so the checker can
# tell which fact slot the question targets (the same evidence turn can back
# several questions — see the design's "领养了叫 Max 的狗" → name vs year). Evidence
# is used only to DISAMBIGUATE the required fact, never to relax the bar.
_W_PROMPT_WITH_EVIDENCE = """You are auditing whether a stored MEMORY faithfully preserves the fact needed to answer a question.

Mark CORRECT only if the MEMORY itself contains the specific fact value(s) — the exact named entities, dates, numbers, or quantities — required to produce the GOLD ANSWER. Be STRICT:

1. **FACT VALUE MUST BE PRESENT**: The concrete answer value has to be recoverable from the memory text alone. "The user adopted a dog named Max in 2019" supports "What is the dog's name?" (Max is there). "The user has a pet" does NOT — it is merely on-topic, the name is absent.
2. **TOPICAL OVERLAP IS NOT ENOUGH**: A memory about the right subject that omits the asked-for value is WRONG. Do not give credit for being "related".
3. **VERBATIM SPECIFICS**: Proper nouns, dates, and quantities must match (date tolerance: within ~14 days / durations within ~50% count, mirroring the answer judge).
4. **PARTIAL GOLD**: If the gold answer lists several items, the memory supporting AT LEAST ONE of them is CORRECT.

The EVIDENCE below is the ground-truth source turn(s) for this question — use it ONLY to understand which fact value the question targets, never to lower the bar for the memory.

## Evidence
{evidence_context}

## Question
Question: {question}
Gold answer: {answer}

## Stored memory
{memory}

Return JSON with "reasoning" (one sentence) and "label" (CORRECT or WRONG). Do NOT include both labels."""


class WChecker:
    """LLM call: does ONE memory faithfully preserve the gold-answer fact for q?

    Construction shape mirrors ``ExternalAnswerer`` / ``RewardJudge``: T=0
    mandatory (asserted), lazy OpenAI client rebuilt per worker, terminal failure
    raises ``WCheckerError`` (fail-LOUD — a dead relay halts the trainer rather
    than silently labelling every memory un-faithful and poisoning advantage).
    """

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
        mode: CheckMode = "with_evidence",
    ):
        if float(temperature) != 0.0:
            raise ValueError(
                f"WChecker requires temperature=0.0 (got {temperature}). "
                "A sampling checker can label identical (gold, evidence, memory) "
                "triples differently and contaminate GRPO group-relative advantage "
                "with checker noise — same class of bug as commit de5535a."
            )
        if int(max_retries) < 1:
            raise ValueError(f"max_retries must be >= 1 (got {max_retries})")
        if mode not in ("base", "with_evidence"):
            raise ValueError(f"mode must be 'base' or 'with_evidence' (got {mode!r})")

        # Defer OpenAI client construction (Ray-picklability: the SDK wraps an
        # httpx pool whose threading.RLock breaks cloudpickle). Resolve env vars
        # driver-side; rebuild lazily per worker. Routes through the chat endpoint
        # (OPENAI_*), NEVER the embedding endpoint.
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
        self.mode: CheckMode = mode
        self._template = (
            _W_PROMPT_WITH_EVIDENCE if mode == "with_evidence" else _W_PROMPT_BASE
        )
        # Policy-INDEPENDENT verdict memo: key omits any pred/rollout-varying
        # field, so it hits across siblings and across the batch. Cleared on
        # unpickle (per-worker) so a stale cache never crosses process boundaries.
        # Keep this cache SEPARATE from the A(q) judge's (low-hit) cache.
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
        # worker starts cold rather than shipping a possibly-large dict) so this
        # object cloudpickles into Ray actors.
        state = self.__dict__.copy()
        state["_client"] = None
        state["_cache"] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._cache is None:  # defensive: legacy pickles without the field
            self._cache = {}

    def _cache_key(
        self, *, question: str, gold: Sequence[str], evidence: str, memory: str
    ) -> tuple:
        # Policy-independent: (mode, model, question, preprocessed gold, evidence,
        # memory). No pred — high cache hit. gold is already preprocessed by the
        # caller; freeze to a tuple so it hashes.
        return (
            self.mode,
            self.model,
            question,
            tuple(gold),
            evidence if self.mode == "with_evidence" else "",
            memory,
        )

    def check(
        self,
        *,
        question: str,
        reference: Sequence[str],
        memory: str,
        evidence: str = "",
        category: int | None = None,
    ) -> bool:
        """Return True iff ``memory`` faithfully supports the gold answer for q.

        Gold preprocessing + label parse are shared verbatim with the eval J-score
        and the reward judge (``preprocess_gold`` / ``_extract_label``). Raises
        ``WCheckerError`` after exhausting retries (fail-LOUD)."""
        from openai import APIConnectionError, APIError, APITimeoutError  # lazy

        gold_refs = preprocess_gold(category, list(reference)) if reference else []
        memory_text = strip_thinking(memory).strip() or "(empty)"
        evidence_text = evidence or ""

        key = self._cache_key(
            question=question, gold=gold_refs, evidence=evidence_text, memory=memory_text
        )
        if key in self._cache:
            return self._cache[key]

        fmt_kwargs: dict[str, Any] = {
            "question": question,
            "answer": " | ".join(gold_refs) if gold_refs else "(none)",
            "memory": memory_text,
        }
        if self.mode == "with_evidence":
            fmt_kwargs["evidence_context"] = evidence_text or "(no evidence available)"
        prompt = self._template.format(**fmt_kwargs)
        messages = [{"role": "user", "content": prompt}]

        last_exc: Exception | None = None
        # ValueError covers an HTTP 200 whose content carries no extractable
        # label — retried like a transient error, then raised (never silent WRONG).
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
                    raise ValueError(f"W-checker returned no parseable verdict: {content[:200]!r}")
                verdict = label == "CORRECT"
                self._cache[key] = verdict
                return verdict
            except retriable as e:  # noqa: PERF203
                last_exc = e
                if attempt == self.max_retries - 1:
                    break
                delay = min(self.backoff_initial * (2 ** attempt), self.backoff_max)
                time.sleep(delay)

        raise WCheckerError(
            f"W-checker failed after {self.max_retries} attempts"
        ) from last_exc


# --------------------------------------------------------------------------- #
# WProbe — injectable "find the candidate memory" strategy (the承重墙 G2 choice)
# --------------------------------------------------------------------------- #
# Default high-recall search k. ≫ the training retrieval k (whose default query
# limit is ~10), so the probe's own recall miss is a negligible source of W=0
# false negatives. The actual false-negative rate at this k MUST be measured
# offline on the A800 before strict-W is trusted (G2); tune via the yaml knob.
DEFAULT_W_PROBE_SEARCH_K = 100


class WProbe:
    """Compute ``W(q)`` against a LIVE mem0 store, via an injected ``WChecker``.

    ``W(q) = 1`` iff *some* memory in the store faithfully preserves q's gold
    answer (the checker's verdict over candidate memories, OR-reduced). This is
    the query-level strict-W the design wants — per-evidence ``W(q,e)`` collapses
    to "does the store hold the answer for q" because in external mode the store
    is frozen across all query events (ingest is done; query events are
    search-only). Phase E can refine to per-evidence if needed; Phase D ships the
    query-level signal.

    Scheme selects how candidates are found (the circular-dependency resolution):

    * ``"A"`` (default): ``search(gold_answer, top_k=search_k)`` with ``search_k``
      ≫ training k. Cheap (one search + ≤k checker calls), but a probe-side recall
      miss yields a W=0 false negative — bounded by making k large; rate measured
      offline (G2).
    * ``"B"``: ``get_all(run_id)`` then check every memory. W is truly independent
      of retrieval (no probe recall miss), at ``O(store size)`` checker calls.

    Pure orchestration (no live client of its own — it holds a ``WChecker``), so
    it cloudpickles into Ray actors exactly as long as the checker does. The env
    calls :meth:`probe`; fail-soft is the env's job (see ``_compute_qa_W``), so
    here a checker failure raises (fail-LOUD bubbles through).
    """

    def __init__(
        self,
        checker: WChecker,
        scheme: str = "A",
        search_k: int = DEFAULT_W_PROBE_SEARCH_K,
        max_candidates: int | None = None,
    ):
        scheme = str(scheme).upper()
        if scheme not in ("A", "B"):
            raise ValueError(f"WProbe scheme must be 'A' or 'B' (got {scheme!r})")
        self.checker = checker
        self.scheme = scheme
        self.search_k = max(1, int(search_k))
        # Hard cap on checker calls per probe (defensive against a huge store in
        # scheme B). None = no cap. Scheme A is already capped by search_k.
        self.max_candidates = None if max_candidates is None else max(1, int(max_candidates))

    @staticmethod
    def _items(raw: Any) -> list[dict]:
        """Normalize a mem0 search/get_all return ({'results': [...]} or list)."""
        if isinstance(raw, dict):
            raw = raw.get("results", raw)
        return [it for it in (raw or []) if isinstance(it, dict)]

    def _candidates(self, mem, run_id: str, gold_text: str) -> list[dict]:
        if self.scheme == "B":
            raw = mem.get_all(filters={"run_id": run_id}, top_k=10_000)
        else:  # "A"
            raw = mem.search(gold_text, filters={"run_id": run_id}, top_k=self.search_k)
        items = self._items(raw)
        if self.max_candidates is not None:
            items = items[: self.max_candidates]
        return items

    def probe(
        self,
        *,
        mem,
        run_id: str,
        question: str,
        reference: Sequence[str],
        evidence: str = "",
        category: int | None = None,
    ) -> float:
        """Return 1.0 if any candidate memory faithfully supports the gold answer,
        else 0.0. Raises (WCheckerError) on a terminal checker failure — the env
        wraps this to fail-soft to None when the W signal is carried-but-unused."""
        gold_list = list(reference) if reference else []
        # Scheme A searches with the gold answer text; join the references so a
        # multi-item gold still drives a single informative query.
        gold_text = " ".join(str(g) for g in gold_list).strip() or str(question)
        candidates = self._candidates(mem, run_id, gold_text)
        for item in candidates:
            memory_text = item.get("memory") or item.get("content") or ""
            if not memory_text:
                continue
            if self.checker.check(
                question=question,
                reference=gold_list,
                memory=str(memory_text),
                evidence=evidence,
                category=category,
            ):
                return 1.0  # first faithful hit → W=1 (OR-reduce, short-circuit)
        return 0.0
