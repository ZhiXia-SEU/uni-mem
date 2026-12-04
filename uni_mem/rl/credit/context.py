"""Credit-assignment framework — data structures handed to every strategy.

This package is pure Python (no rllm / torch / numpy imports) so the strategy
logic is fully unit-testable on the local Mac. The rllm-facing marshalling
(reading the verl DataProto, writing token-level advantages) lives separately in
``rl4memory/rl/credit_patch.py``; it builds the ``CreditContext`` below and feeds
the per-row advantages a strategy returns back into the batch.

Event key convention (one string per event, used as the GRPO-style grouping key):
``q{qa_index}`` for a query event, ``i{chunk_idx}`` for an ingest event. The env
emits ``event_type`` ("ingest"/"query") + ``event_index`` (int) on every step's
info; :func:`make_event_key` turns that pair into the canonical string.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def make_event_key(event_type: str, event_index: int) -> str:
    """('query', 3) -> 'q3';  ('ingest', 0) -> 'i0'."""
    prefix = "q" if str(event_type) == "query" else "i"
    return f"{prefix}{int(event_index)}"


def parse_event_key(key: str) -> tuple[str, int]:
    """'q3' -> ('query', 3);  'i0' -> ('ingest', 0)."""
    kind = "query" if key[:1] == "q" else "ingest"
    return kind, int(key[1:])


@dataclass
class RolloutSignals:
    """Everything a credit strategy might want about ONE rollout (one episode).

    All per-QA lists are index-aligned with the query events (``per_qa_f1[i]`` is
    query event ``q{i}``). ``per_qa_retrieved`` entries carry the retrieved memory
    dicts, each of whose ``metadata.chunk_idx`` (stamped at write time) maps the
    evidence back to the ingest event that wrote it — the hook for future
    ingest-side attribution research.
    """

    idx: int                                   # env.idx — unique per rollout
    prompt_uid: str                            # GRPO group key, shared across the n siblings
    event_keys: list[str] = field(default_factory=list)   # ordered, one per step of this rollout
    per_qa_f1: list[float] = field(default_factory=list)
    per_qa_em: list[float] = field(default_factory=list)
    per_qa_retrieved: list[Any] = field(default_factory=list)
    # Write-side provenance, index-aligned with per_qa_f1: the ingest chunk(s)
    # whose turns are this QA's evidence. ``i{chunk_idx}`` is the owning ingest
    # event key, so a future write-credit strategy can route a query's outcome
    # back to the ingest events that should have written its answer. Carried but
    # unused by the shipped baseline strategies (no behavior change).
    per_qa_evidence_chunks: list[Any] = field(default_factory=list)
    # Retrieval-side provenance (B2 / Phase B R probe), index-aligned with
    # per_qa_f1: the ingest chunk(s) this QA's retrieval set surfaced (joined from
    # retrieved memory ids → write-time chunk_idx via a live-store get_all). Pair
    # with ``per_qa_evidence_chunks`` to compute retrieval recall R = |retrieved ∩
    # evidence| / |evidence|. Carried but unused by the shipped baseline
    # strategies (no behavior change).
    per_qa_retrieved_chunks: list[Any] = field(default_factory=list)
    # Reward-side graded-judge outcome A(q), index-aligned with per_qa_f1: 1.0 /
    # 0.0 for a judged-CORRECT / -WRONG query, None where the QA went unjudged (no
    # judge wired or excluded category). The Phase A outcome anchor — a future
    # strategy reads this instead of per_qa_f1 to score the retrieval/answer loop.
    # Carried but unused by the shipped baseline strategies (no behavior change).
    per_qa_A: list[Any] = field(default_factory=list)
    # Strict-W write-fidelity outcome W(q) (Phase D / B3), index-aligned with
    # per_qa_f1: 1.0 / 0.0 when the query-time live store does / does not hold a
    # memory faithfully preserving q's gold answer, None where unmeasured (no probe
    # wired, excluded category, no gold, or a fail-soft). The write-loop locus
    # label — Phase E routes it to the owning ingest event(s) via
    # per_qa_evidence_chunks. None means "unmeasured" → EXCLUDE from scoring, never
    # fold in as W=0. Carried but unused by the shipped baseline strategies.
    per_qa_W: list[Any] = field(default_factory=list)
    # Category per QA (int; 0 when absent), index-aligned with per_qa_f1. Phase E's
    # per-category noise-floor reads this: single-hop QAs get the W∧R∧¬A exemption,
    # cat 2/3/4 (multi-hop / temporal / aggregation) do NOT. Carried but unused by
    # the shipped baseline strategies (no behavior change).
    per_qa_category: list[Any] = field(default_factory=list)
    gold_answers: list[Any] = field(default_factory=list)
    gold_evidence: list[Any] = field(default_factory=list)
    episode_reward: float = 0.0
    episode_advantage: float = 0.0             # A_ep — rllm's episode-level GRPO advantage
    num_chunks: int = 0

    def query_reward(self, event_index: int) -> float:
        """per_qa_f1 for query event ``q{event_index}`` (0.0 if out of range)."""
        if 0 <= event_index < len(self.per_qa_f1):
            return float(self.per_qa_f1[event_index])
        return 0.0


@dataclass(frozen=True)
class StepRow:
    """One training row (one model call) and the event it belongs to.

    ``row_index`` is an opaque handle the rllm seam assigns; a strategy returns a
    map ``row_index -> advantage`` and the seam writes it back to that batch row.

    ``step_format`` is the per-step tool-call format signal stamped by the env
    (``+1`` legal / ``-1`` malformed; ``0`` when absent, e.g. the structured/
    baseline path). Carried for the optional per-step format-credit increment
    (``rllm.credit.format_step_coeff``); the baseline strategies never read it.
    """

    row_index: int
    idx: int          # rollout this step belongs to
    event_key: str    # 'q3' / 'i0'
    step_format: int = 0


@dataclass
class SiblingGroup:
    """The n rollouts of one prompt (the GRPO group) plus all their step rows."""

    prompt_uid: str
    rollouts: dict[int, RolloutSignals]          # idx -> signals
    step_rows: list[StepRow] = field(default_factory=list)

    def event_keys(self) -> list[str]:
        """Unique event keys present in this group, stable-sorted (ingest then query, by index)."""
        seen = {sr.event_key for sr in self.step_rows}

        def _sort_key(k: str) -> tuple[int, int]:
            kind, index = parse_event_key(k)
            return (0 if kind == "ingest" else 1, index)

        return sorted(seen, key=_sort_key)

    def events_of_rollout(self, idx: int) -> list[str]:
        """Unique event keys for one rollout, in first-seen step order."""
        out: list[str] = []
        for sr in self.step_rows:
            if sr.idx == idx and sr.event_key not in out:
                out.append(sr.event_key)
        return out

    def rollout_has_event(self, idx: int, event_key: str) -> bool:
        return any(sr.idx == idx and sr.event_key == event_key for sr in self.step_rows)


@dataclass
class CreditContext:
    """A whole training batch: one or more prompt groups, each with n sibling rollouts."""

    groups: list[SiblingGroup] = field(default_factory=list)
