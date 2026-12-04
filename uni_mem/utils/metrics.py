"""SQuAD-style answer normalization, F1, exact-match, and answer extraction.

Self-contained port of the reusable bits of rllm.rewards.search_reward so we
can compute reward metrics on the local Mac (where rllm isn't installed) and
on the training box from a single source of truth.
"""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT_TBL = str.maketrans("", "", string.punctuation)
_WHITESPACE = re.compile(r"\s+")

_THINK_BLOCK = re.compile(r"<think\b[^>]*>.*?</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK_BLOCK = re.compile(r"<think\b[^>]*>.*\Z", re.DOTALL | re.IGNORECASE)
# mem0's LongMemEval answerer prompt asks for reasoning in <mem_thinking> tags.
# That name does NOT match _THINK_BLOCK (which anchors on "<think"), so without
# these the whole chain-of-thought reaches the LLM judge and fills the 200-char
# extract_answer window. Bracket class covers both forms mem0 itself strips
# (memory-benchmarks/benchmarks/longmemeval/run.py: "[<\[]mem_thinking[>\]]") —
# the model emits square brackets sometimes. The unclosed variant is ours, not
# mem0's: at our max_tokens the response can be cut mid-reasoning, leaving no
# closing tag for a lazy `.*?` to anchor on.
_MEM_THINK_BLOCK = re.compile(
    r"[<\[]mem_thinking\b[^>\]]*[>\]].*?[<\[]/mem_thinking[>\]]", re.DOTALL | re.IGNORECASE
)
_OPEN_MEM_THINK_BLOCK = re.compile(
    r"[<\[]mem_thinking\b[^>\]]*[>\]].*\Z", re.DOTALL | re.IGNORECASE
)
_BOLD_PATTERNS = (
    re.compile(r"\*\*([^*]+)\*\*"),
    re.compile(r"\*([^*]+)\*"),
)
_DATE_PATTERNS = (
    re.compile(
        r"\b(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{1,2},?\s+\d{4}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b"),
    re.compile(
        r"\b(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{4}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d{4}\b"),
)
_NAME_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b")
_NUMBER_PATTERN = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b")

# The date/name/number heuristics (levels 3-5 of extract_answer) only make sense
# for SHORT, terse answers — digging a date/name/number out of a multi-sentence
# prose answer is wrong: it discards the real answer and keeps an incidental date
# (e.g. "...electrical engineering project in January 2023" -> "January 2023").
# So gate those levels behind a word-count ceiling; longer text falls straight to
# the raw-text return. The ceiling must clear the longest terse fixture the pinned
# tests rely on ("She lives near Olive Garden Italian today" = 7 words), with a
# small margin; real prose answers run well past it.
_HEURISTIC_MAX_WORDS = 8



def strip_thinking(text: str | None) -> str:
    """Remove model-visible reasoning blocks from generated answer text.

    Handles two tag families: ``<think>...</think>`` emitted by thinking-mode
    policies, and ``<mem_thinking>...</mem_thinking>`` (or the square-bracket
    variant) required by the ``longmemeval`` answerer prompt. If a response is
    truncated the closing tag may be missing, so each family also drops from an
    unclosed opening tag through the end of the string.

    Inputs containing neither tag are returned unchanged, so LoCoMo and the
    ``default`` answerer prompt are unaffected.
    """
    if text is None:
        return ""
    s = str(text)
    s = _THINK_BLOCK.sub("", s)
    s = _MEM_THINK_BLOCK.sub("", s)
    s = _OPEN_THINK_BLOCK.sub("", s)
    s = _OPEN_MEM_THINK_BLOCK.sub("", s)
    return s


def normalize_answer(text: str) -> str:
    """Lowercase, strip articles/punctuation, collapse whitespace (SQuAD convention)."""
    if text is None:
        return ""
    s = str(text).lower()
    s = _ARTICLES.sub(" ", s)
    s = s.translate(_PUNCT_TBL)
    s = _WHITESPACE.sub(" ", s).strip()
    return s


def _tokens(text: str) -> list[str]:
    return [t for t in normalize_answer(text).split() if t]


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_toks = _tokens(prediction)
    gt_toks = _tokens(ground_truth)
    if not pred_toks and not gt_toks:
        return 1.0  # both empty → vacuously correct
    if not pred_toks or not gt_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gt_toks)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision = n_same / len(pred_toks)
    recall = n_same / len(gt_toks)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, ground_truth: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def best_score(prediction: str, ground_truths: Iterable[str], scorer=f1_score) -> float:
    """Take the max score over all gold references (handles list-typed answers)."""
    best = 0.0
    saw_any = False
    for gt in ground_truths:
        saw_any = True
        s = scorer(prediction, gt)
        if s > best:
            best = s
    return best if saw_any else 0.0


def _unbox(s: str) -> str | None:
    """Extract the content of the first \\boxed{...} with proper brace nesting.

    Mirrors rllm/rewards/search_reward.py:69-85. Returns None if no boxed
    expression is found or the braces are unbalanced.
    """
    i = s.find("boxed{")
    if i == -1:
        return None
    i += len("boxed{")
    depth = 1
    j = i
    n = len(s)
    while depth and j < n:
        ch = s[j]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        j += 1
    if depth:
        return None
    return s[i : j - 1]


def extract_answer(text: str | None, max_length: int = 200) -> str:
    """Extract the most likely final answer from a free-form model response.

    5-level fallback (mirrors rllm.rewards.search_reward priority chain, minus
    the sentence-scoring tail which is noisy for short factual answers):

    1. ``\\boxed{...}`` content (with nested braces)
    2. Markdown bold/italic (``**...**`` or ``*...*``) — picks the longest
       substantive (>2 char) match
    3. Date expressions (full date, month+year, year)
    4. Multi-token proper-noun phrases (2-4 capitalised words)
    5. Plain numbers (with optional thousands separators)

    Levels 3-5 only fire for SHORT answers (``<= _HEURISTIC_MAX_WORDS`` words);
    for longer prose they are skipped so an incidental date/name/number can't
    collapse the real answer (the cleaned text is returned instead). Levels 1-2
    (explicit markup) always apply.

    Falls back to the raw cleaned text capped at ``max_length`` characters.
    Returns ``""`` for None / empty / whitespace-only input.

    The cleaned text has ``<think>...</think>`` blocks stripped first so
    chain-of-thought leakage doesn't poison extraction.
    """
    if text is None:
        return ""
    s = str(text).strip()
    if not s:
        return ""
    s = strip_thinking(s)
    s = _WHITESPACE.sub(" ", s).strip()
    if not s:
        return ""

    boxed = _unbox(s)
    if boxed is not None:
        return boxed.strip()[:max_length]

    for pat in _BOLD_PATTERNS:
        cands = [m.strip() for m in pat.findall(s) if len(m.strip()) > 2]
        if cands:
            return max(cands, key=len)[:max_length]

    # Levels 3-5: terse answers only — see _HEURISTIC_MAX_WORDS. Long prose skips
    # straight to the raw-text return so a passing date/name doesn't win.
    if len(s.split()) <= _HEURISTIC_MAX_WORDS:
        for pat in _DATE_PATTERNS:
            m = pat.search(s)
            if m:
                return m.group(0)[:max_length]

        m = _NAME_PATTERN.search(s)
        if m:
            return m.group(0)[:max_length]

        m = _NUMBER_PATTERN.search(s)
        if m:
            return m.group(0)[:max_length]

    return s[:max_length]
