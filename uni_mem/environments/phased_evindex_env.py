"""``PhasedEvIndexEnv`` — phased env whose ingest-stage scoring uses EVIDENCE-INDEX
recall instead of question-text semantic search.

Sibling of ``PhasedAgenticMemoryEnv``, built for the ``grpo_phased_evnext`` path.
It changes ONLY one thing: how the ingest (stage-A) fixed-query procedure obtains
the memories handed to the frozen answerer.

Base (``PhasedAgenticMemoryEnv._fixed_query_answer``) does
``memory.search(query=<question text>, top_k)`` — a semantic search on the raw
question. This subclass instead recalls memories via the EVIDENCE ids: for each
QA it looks up the ingest chunks owning that QA's annotated evidence turns
(``_qa_evidence_chunks``, built at reset off ``build_dia_to_chunk_index`` +
``evidence_owning_chunks``), then uses the inverted chunk→memory lineage index
(``_live_store_lineage_index``, built off ``metadata.chunk_lineage``) to collect
every memory that was created from / edited by those chunks. That set — not a
semantic-search result — is handed to the answerer.

WHY: the eval-side "evidence-only" oracle (t4) judges the write side by exactly
this criterion — hand the answerer the gold-evidence memories and see if it can
answer. Training the ingest phase against the same criterion aligns the write
signal with the test-time yardstick (write memories that are recallable by the
evidence and sufficient to answer).

Isolation: this class inherits everything from ``PhasedAgenticMemoryEnv`` (which
inherits ``AgenticMemoryEnv``). It overrides only ``_fixed_query_answer`` and the
constructor's knob plumbing. The base phased code (``phased_memory_env.py`` /
``phased_workflow.py`` / ``train_phased.py``) is byte-unmodified; the driver
switching to this env is a separate script (``grpo_phased_evnext.sh``) that points
``build_phased_workflow_args(env_class=PhasedEvIndexEnv)``.

P0 decision (2026-08-31): a QA whose evidence chunks map to no memory (the agent
wrote nothing in those chunks, or the evidence turns were truncated / unparseable)
→ the answerer gets an EMPTY set → the judge answers from nothing → A_fixed = 0.
No "exclude" escape hatch, no fall-back to question-text search, no diagnostic
counter. Whether that over-penalises a legitimate skip is a known tradeoff,
recorded in the plan doc §9; the user accepted it (run simple first, decide on
data later).
"""
from __future__ import annotations

from typing import Any

from .phased_memory_env import PhasedAgenticMemoryEnv
from .agentic_memory_env import _superseded_entries
from ..tools.mem0_factory import Mem0Factory


class PhasedEvIndexEnv(PhasedAgenticMemoryEnv):
    """Phased env that scores ingest events by EVIDENCE-INDEX recall."""

    @staticmethod
    def from_dict(info: dict) -> "PhasedEvIndexEnv":
        """Construct this subclass, reusing the parent's cfg parsing.

        ``PhasedAgenticMemoryEnv.from_dict`` hardcodes ``base.__class__ =
        PhasedAgenticMemoryEnv`` (see phased_memory_env.py:118), which would demote
        an instance built from this subclass back to the parent — losing the
        ``_fixed_query_answer`` / ``_evidence_indexed_memories`` overrides. So we
        delegate the cfg parsing to the parent, then rebind to THIS class and set
        the phased attrs (mirroring the parent's from_dict).
        """
        from .phased_memory_env import _PHASED_KEYS

        info = dict(info)
        phased = {k: info.pop(k) for k in _PHASED_KEYS if k in info}
        base = PhasedAgenticMemoryEnv.from_dict(info)
        base.__class__ = PhasedEvIndexEnv
        base.report_agentic_query = bool(phased.get("report_agentic_query", False))
        base.shared_pool_run_id = phased.get("shared_pool_run_id")
        base.active_phase = phased.get("active_phase")
        base._qa_A_fixed = []
        base._qa_A_agentic = []
        base._qa_reanswer_fixed = []
        base._fixed_query_calls = 0
        return base  # type: ignore[return-value]

    def _fixed_query_answer(self, qa: dict) -> str | None:
        """Deterministic evidence-indexed answer: gold-evidence memories → answerer.

        Replaces the base question-text ``memory.search`` with an evidence-driven
        recall:
          1. this QA's owning ingest chunks are ``_qa_evidence_chunks[qa_index]``
             (built at reset off the LoCoMo evidence ids);
          2. the inverted chunk→memory lineage index maps those chunks to the
             memory ids that were created from / edited by them;
          3. those full payloads are handed to the frozen external answerer.

        Like the base, this runs in the live-store window and is identical across
        the n siblings (the store is data-identical for a shared pool), so the
        ingestion group-relative advantage stays fair. Returns "" when no judge /
        answerer / evidence is available — the caller scores it as 0 / None.

        Empty evidence chunk set OR no memory indexed for those chunks ⇒ empty
        memory set ⇒ the answerer synthesises from nothing ⇒ A_fixed = 0 (the P0
        "index miss = write miss" decision). No fallback to question-text search.
        """
        self._fixed_query_calls += 1
        question = str(qa.get("question", ""))
        reference_date = str(qa.get("reference_date") or self.task.get("reference_date") or "")
        if self.external_answerer is None:
            # Fixed-query requires an external answerer; without one there is no
            # deterministic answer to score. Return empty → A_fixed will be 0/None.
            return ""
        memories = self._evidence_indexed_memories()
        if memories is None:
            return None
        if not memories:
            return ""
        return str(self.external_answerer.synthesize(
            question, memories, reference_date=reference_date
        ))

    def _evidence_indexed_memories(self) -> list[dict] | None:
        """The memories whose ``chunk_lineage`` intersects this QA's evidence chunks.

        Walk this QA's owning ingest chunks (``_qa_evidence_chunks[qa_index]``)
        through the inverted lineage index (``_live_store_lineage_index``) and
        return the full payloads, in index order. Empty when the QA has no
        resolvable evidence chunks, or no memory was written from/edited by them —
        which the caller scores as a 0 (the P0 decision).
        """
        if self.qa_index >= len(self._qa_evidence_chunks):
            return []
        gold = self._qa_evidence_chunks[self.qa_index] or []
        if not gold:
            return []
        snapshot = self._live_store_snapshot()
        if snapshot is None:
            return None
        index = snapshot["chunk_to_ids"]
        wanted_ids: set[str] = set()
        for c in gold:
            wanted_ids |= index.get(int(c), set())
        if not wanted_ids:
            return []
        memories = [snapshot["id_to_memory"][w] for w in sorted(wanted_ids) if w in snapshot["id_to_memory"]]
        if self.reanswer_include_superseded:
            # Augment (never replace) with the versions an update_memory
            # overwrote. Without this, a memory written correctly from a gold
            # chunk and later clobbered scores 0 here even though the write at
            # that chunk was fine — the ingest signal this env exists to measure.
            memories = memories + _superseded_entries(memories)
        return memories

    # The env is constructed via ``PhasedAgenticMemoryEnv.from_dict``, which
    # rebinds the instance class. Because we never add new ctor kwargs, we need no
    # ``from_dict`` override — the subclass shares the parent's from_dict / reset /
    # reward plumbing unchanged.
