"""``PhasedAgenticMemoryEnv`` — env subclass for phased GRPO training.

Phased training is **alternating**: the workflow flips phase per ``global_step``
(see ``pool_manager.active_phase``) — ``alt_ingest_steps`` ingest steps then
``alt_query_steps`` query steps. This env reads the per-episode phase from the task
stamp (workflow-set) and behaves in one of two ways per episode, WITHOUT touching
the base env (subclass + injected ``env_class`` — see ``phased_workflow.py``):

* **ingest block** — only ingestion is trained. Each query is answered by a FIXED
  deterministic procedure (raw question → one ``memory.search`` → external
  answerer → judge), identical across the n GRPO siblings, so the ingestion
  group-relative advantage is fair. The query phase drives NO model turns
  (``report_agentic_query=False``, the confirmed default), so it costs no rollout.
* **query block** — all n siblings query the SAME frozen ingestion pool (a shared
  ``run_id`` injected via the task stamp); ingestion is skipped. Only the query
  phase is trained. The pool is greedily pre-built by the backend each query block.

The pool freeze/reuse relies on ``Mem0Factory.set_defer_cleanup(True)`` (set
process-wide by the backend/entry) PLUS the ``_on_episode_end`` no-op guard below,
so a query sibling can never tear down the shared pool.

Two new per-QA lists, index-parallel to ``sampled_qa`` (same discipline as the
base ``_qa_A``): ``_qa_A_fixed`` (fixed-query judge verdict) and ``_qa_A_agentic``
(the agentic-query verdict, mirrored from the base ``_qa_A``). Two episode-mean
scalars each are flattened onto the terminal info in ``_finish`` (``avg_A_fixed``,
``avg_A_fixed_strict``, ``avg_A_agentic``, ``avg_A_agentic_strict``) and picked up
by the phased workflow's ``collect_metrics``.

READING ``batch/avg_A`` UNDER PHASED TRAINING: it means DIFFERENT things on the
two phases. Ingest steps answer by the fixed recipe and record that verdict on
``_qa_A`` (``_stash_qa_evidence_fixed_only``), so ``avg_A`` there is fixed-query
accuracy; query steps record the agentic verdict, so ``avg_A`` there is agentic
accuracy. The alternating saw-tooth on that one curve is the phase flipping, not
the policy oscillating — read ``avg_A_fixed`` and ``avg_A_agentic`` separately
for trends. Validation is unaffected (always agentic, see ``_is_validation``).
"""
from __future__ import annotations

from typing import Any

from .agentic_memory_env import AgenticMemoryEnv

from ..tools.mem0_factory import Mem0Factory
from ..trainer.pool_manager import INGEST, QUERY
from ..workflow.keys import VALIDATE_FIELD

# The new phased knobs the subclass adds on top of the base ctor kwargs. Kept in
# one tuple so ``from_dict`` can pop exactly these before delegating the rest to
# the base ``from_dict`` (which owns every standard env kwarg + its defaults).
_PHASED_KEYS = ("report_agentic_query", "shared_pool_run_id", "active_phase")

# Task-stamp field names the phased workflow writes and this env reads at reset.
# Kept here (single source) so workflow writer and env reader can't drift.
PHASE_STAMP_FIELD = "_phased_active_phase"      # "ingest" | "query" | "pool_build"
POOL_RUN_ID_STAMP_FIELD = "_phased_pool_run_id"  # shared frozen-pool run_id
PHASE_POOL_BUILD = "pool_build"


def _extract_results_list(search_output: Any) -> list[dict]:
    """Normalize mem0 search output to a plain list of dicts.

    Byte-identical to ``run_mem0_baseline._extract_results_list`` (the canonical
    raw-question recipe) so the fixed-query path feeds the answerer exactly what
    the mem0 baseline does.
    """
    if isinstance(search_output, dict):
        results = search_output.get("results", [])
    elif isinstance(search_output, list):
        results = search_output
    else:
        results = []
    return [m for m in results if isinstance(m, dict)]


class PhasedAgenticMemoryEnv(AgenticMemoryEnv):
    """Phased-training env: fixed-query ingestion scoring + shared-pool query."""

    def __init__(
        self,
        *args,
        report_agentic_query: bool = False,
        shared_pool_run_id: str | None = None,
        active_phase: str | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.report_agentic_query = bool(report_agentic_query)
        # These two are per-episode intent, normally (re)set from the task stamp at
        # reset(); the ctor values are just defaults for direct construction / tests.
        self.shared_pool_run_id = shared_pool_run_id
        self.active_phase = active_phase
        # Per-QA fixed / agentic judge verdicts, initialized in reset (index-parallel
        # to sampled_qa, same discipline as the base _qa_A).
        self._qa_A_fixed: list[float | None] = []
        self._qa_A_agentic: list[float | None] = []
        # Answer-wrong localization for the fixed verdict, index-parallel to
        # _qa_A_fixed. None when not measured (switch OFF / no judge / not wrong /
        # no gold / fail-soft). Always full-length like its sibling list.
        self._qa_reanswer_fixed: list[float | None] = []
        self._fixed_query_calls = 0

    @staticmethod
    def from_dict(info: dict) -> "PhasedAgenticMemoryEnv":
        """Construct the subclass, reusing the base env's cfg parsing.

        The base ``from_dict`` is a staticmethod that hardcodes
        ``return AgenticMemoryEnv(task=..., **cfg)``, so it can't yield our
        subclass directly. To avoid duplicating its large cfg-pop dict (which would
        drift on any base-ctor change), we pop only the phased keys here, let the
        base ``from_dict`` fully parse + construct, then rebind the instance's class
        to the subclass and set the phased attrs. Rebinding is safe: this subclass
        declares no ``__slots__`` and overrides methods only, so the base
        ``__dict__`` is fully compatible.
        """
        info = dict(info)
        phased = {k: info.pop(k) for k in _PHASED_KEYS if k in info}
        base = AgenticMemoryEnv.from_dict(info)
        base.__class__ = PhasedAgenticMemoryEnv
        base.report_agentic_query = bool(phased.get("report_agentic_query", False))
        base.shared_pool_run_id = phased.get("shared_pool_run_id")
        base.active_phase = phased.get("active_phase")
        base._qa_A_fixed = []
        base._qa_A_agentic = []
        base._qa_reanswer_fixed = []
        base._fixed_query_calls = 0
        return base  # type: ignore[return-value]

    # -------------------------------------------------------------- phase helpers

    def _current_phase(self) -> str:
        """The phase this episode should run, from the task stamp (workflow-set),
        falling back to the ctor default. ``pool_build`` is a distinct value.

        Alternating training always stamps the phase, so the fallback (INGEST) only
        matters for direct construction / tests where no stamp is set."""
        stamped = self.task.get(PHASE_STAMP_FIELD) if isinstance(self.task, dict) else None
        return str(stamped or self.active_phase or INGEST)

    def _stamped_pool_run_id(self) -> str | None:
        if isinstance(self.task, dict):
            rid = self.task.get(POOL_RUN_ID_STAMP_FIELD)
            if rid:
                return str(rid)
        return self.shared_pool_run_id

    def _is_validation(self) -> bool:
        """Validation episodes carry no phase stamp (the workflow's
        ``_stamp_qa_fields`` returns early for them), so ``_current_phase()``
        would fall back to INGEST and route them through the no-model-turn
        fixed-query path — never exercising the agentic query, so the comparable
        J-score (``avg_A``) would vanish and val would report ``avg_A_fixed``
        instead. Detect val off the base ``VALIDATE_FIELD`` task stamp and run the
        STANDARD agentic ingest→query flow (same as the non-phased env)."""
        return bool(isinstance(self.task, dict) and self.task.get(VALIDATE_FIELD))

    # ---------------------------------------------------------------------- reset

    def reset(self, task: dict | None = None, **kwargs) -> tuple[dict, dict]:
        obs, info = super().reset(task=task, **kwargs)
        # Fresh per-episode fixed/agentic verdict lists (base reset already reset
        # _qa_A etc.; these are the phased siblings).
        self._qa_A_fixed = []
        self._qa_A_agentic = []
        self._qa_reanswer_fixed = []
        self._fixed_query_calls = 0

        phase = self._current_phase()
        pool_rid = self._stamped_pool_run_id()

        if phase == PHASE_POOL_BUILD:
            # Greedy pool-build episode: write ingestion into the shared run_id, no
            # QA. Setting sampled_qa=[] makes _finish_ingest_event hit the
            # "no_qa" branch after the last chunk (clean end, store populated).
            if pool_rid:
                self.run_id = str(pool_rid)
            self.sampled_qa = []
            self._qa_evidence_chunks = []
            if self._total_chunks > 0:
                self.event_type = INGEST
                return self._event_obs(), self._reset_info(info)
            # No chunks to ingest → nothing to build; end immediately.
            return super()._finish(reason="no_qa")[0], self._reset_info(info)

        if phase == QUERY and pool_rid:
            # Query-only / alternating query block: attach to the shared frozen
            # pool and skip ingestion entirely. All n siblings share pool_rid so
            # they query an identical store; the base reset already drew the same
            # QA subset (seeded by conversation_id + step).
            self.run_id = str(pool_rid)
            self._chunks = []
            self._total_chunks = 0
            self._chunk_idx = 0
            if self.sampled_qa:
                self.event_type = QUERY
                new_obs = self._event_obs()
                info = self._reset_info(info)
                info["num_chunks"] = 0
                return new_obs, info
            # No QA sampled (shouldn't happen in query training) → clean end.
            return super()._finish(reason="no_qa")[0], self._reset_info(info)

        # Alternating ingest block: standard reset (fresh run_id,
        # normal ingest→query flow); the fixed-query finish kicks in later.
        return obs, info

    def _reset_info(self, info: dict) -> dict:
        """Refresh the run_id/num_chunks fields in the reset info after we override
        run_id / chunk state, so downstream (workflow cleanup latch, metrics) sees
        the values this episode actually uses."""
        out = dict(info) if isinstance(info, dict) else {}
        out["run_id"] = self.run_id
        return out

    # ---------------------------------------------------------- fixed-query recipe

    def _fixed_query_answer(self, qa: dict) -> str:
        """Deterministic raw-question answer: search(question) → answerer.synthesize.

        Byte-mirror of ``run_mem0_baseline._process_one_qa`` (the canonical raw-
        question recipe): one ``memory.search`` at the query search limit, then the
        frozen external answerer. Runs in the live-store window (same as
        ``_compute_qa_A``). Identical across the n siblings for a shared pool, which
        is what makes the ingestion group-relative advantage fair.
        """
        self._fixed_query_calls += 1
        question = str(qa.get("question", ""))
        reference_date = str(qa.get("reference_date") or self.task.get("reference_date") or "")
        mem = Mem0Factory.get_or_create(self.run_id)
        try:
            raw = mem.search(
                query=question, filters={"run_id": self.run_id},
                top_k=self.agentic_query_search_limit,
            )
        except Exception:  # noqa: BLE001 — a search miss answers from empty evidence
            raw = {"results": []}
        memories = _extract_results_list(raw)
        if self.external_answerer is None:
            # Fixed-query requires an external answerer; without one there is no
            # deterministic answer to score. Return empty → A_fixed will be 0/None.
            return ""
        return str(self.external_answerer.synthesize(question, memories, reference_date=reference_date))

    def _compute_qa_A_fixed(self, answer: str | None) -> float | None:
        """Judge verdict for a FIXED-query answer (mirror of ``_compute_qa_A`` but
        scoring ``answer`` instead of ``self.qa_answers[-1]``). Same None discipline:
        None when no judge is wired or the QA's category is excluded."""
        if answer is None:
            return None
        if answer == "":
            if self.reward_judge is None or self.qa_index >= len(self.sampled_qa):
                return None
            qa = self.sampled_qa[self.qa_index]
            try:
                cat_int = int(qa.get("category") or 0)
            except (TypeError, ValueError):
                cat_int = 0
            return None if cat_int in self.exclude_categories else 0.0
        if self.reward_judge is None:
            return None
        if self.qa_index >= len(self.sampled_qa):
            return None
        qa = self.sampled_qa[self.qa_index]
        cat = qa.get("category")
        try:
            cat_int = int(cat) if cat is not None else 0
        except (TypeError, ValueError):
            cat_int = 0
        if cat_int in self.exclude_categories:
            return None
        gt = qa.get("answer", [])
        gt_list = gt if isinstance(gt, list) else [gt]
        verdict = self.reward_judge.judge(
            question=qa.get("question", ""),
            reference=gt_list,
            pred=str(answer),
            evidence=str(qa.get("evidence_text", "") or ""),
            category=cat_int,
        )
        return 1.0 if verdict else 0.0

    # ---------------------------------------------------- per-QA evidence stash

    def _stash_qa_evidence(self) -> None:
        """Extend the base stash with the fixed / agentic verdicts.

        Base appends the agentic verdict to ``_qa_A``; we mirror it into
        ``_qa_A_agentic`` and (when ingestion is being trained) append the fixed-
        query verdict to ``_qa_A_fixed``. Both lists get exactly one entry per stash
        so they stay index-parallel to ``sampled_qa`` (append None on the branch
        that didn't compute a value).
        """
        # Capture the QA this stash is for BEFORE super() (super does not advance
        # qa_index, but be explicit — qa_index still points at the current QA here).
        qa = self.sampled_qa[self.qa_index] if self.qa_index < len(self.sampled_qa) else {}
        super()._stash_qa_evidence()
        # Agentic verdict = the entry super() just appended to _qa_A.
        self._qa_A_agentic.append(self._qa_A[-1] if self._qa_A else None)
        # Fixed verdict only when ingestion is the trained phase (alternating
        # ingest block). In query training the agentic verdict IS the signal; in
        # validation the agentic query runs and no fixed search should fire.
        if (
            self._current_phase() == INGEST
            and not self._is_validation()
            and self.reward_judge is not None
            and qa
        ):
            fixed_answer = self._fixed_query_answer(qa)
            self._qa_A_fixed.append(self._compute_qa_A_fixed(fixed_answer))
        else:
            self._qa_A_fixed.append(None)
        # Answer-wrong localization for the FIXED verdict: re-answer a fixed-WRONG
        # QA over the evidence-indexed memories and judge it. Index-parallel with
        # _qa_A_fixed / _qa_evidence_chunks. None when not measured (switch OFF / no
        # judge / A_fixed≠0 / no gold / fail-soft), matching the base _qa_reanswer.
        if self.reanswer_localize and self._qa_A_fixed:
            self._qa_reanswer_fixed.append(
                self._compute_qa_reanswer(gate_A=self._qa_A_fixed[-1])
            )
        else:
            self._qa_reanswer_fixed.append(None)

    # -------------------------------------------- Mode A fixed-query-only ingest

    def _finish_ingest_event(self) -> tuple[dict, float, bool, dict]:
        """In ingest-only training with agentic query OFF (the confirmed default),
        after the LAST ingest chunk run the fixed-query procedure over all QAs
        (no model turns) instead of flipping to the agentic query phase."""
        result = super()._finish_ingest_event()
        _, _, done, _ = result
        # Only intercept the moment ingestion finished and we flipped to query
        # (base sets event_type="query" and is not done). If agentic query is
        # wanted, or we're not in an ingest-only-style phase, let it proceed.
        if done or self.event_type != QUERY:
            return result
        if self._is_validation():
            return result  # val runs the standard agentic query for a comparable J-score
        if self.report_agentic_query:
            return result  # keep the normal agentic query loop for the metric
        if self._current_phase() != INGEST:
            return result  # query-training phases run the real agentic query
        return self._run_fixed_query_only_events()

    def _run_fixed_query_only_events(self) -> tuple[dict, float, bool, dict]:
        """Answer every remaining QA by the fixed recipe (no policy turns), stash
        each, then finish. Used by ingest-only training so the query phase costs
        no rollout while still producing per-QA fixed verdicts for ingest credit."""
        while self.qa_index < len(self.sampled_qa):
            qa = self.sampled_qa[self.qa_index]
            answer = self._fixed_query_answer(qa)
            self.qa_answers.append(answer)
            # Stash: the base _compute_qa_A would score qa_answers[-1], which IS
            # our fixed answer — so _qa_A gets the fixed verdict (see
            # _stash_qa_evidence_fixed_only). _qa_A_agentic stays None (no agentic
            # query ran); _qa_A_fixed carries the same verdict for ingest routing.
            self._stash_qa_evidence_fixed_only(qa, answer)
            self.qa_index += 1
            self._pending_answer = None
            self._retrieved_memories = []
            self._pending_qa_queries = []
            self._reset_event_state()
        return self._finish(reason="all_qa_answered")

    def _stash_qa_evidence_fixed_only(self, qa: dict, answer: str) -> None:
        """Stash for the no-model-turn fixed path: agentic verdict is None (no
        agentic query ran), fixed verdict is scored from ``answer``. Keeps all the
        base per-QA lists index-parallel by delegating their append to the base
        via a minimal shim: we replicate the base's list appends for the fields
        the reward fn reads, using the fixed answer as the (only) answer."""
        from .agentic_memory_env import _compact_memory_for_evidence

        self._qa_evidence.append(
            [_compact_memory_for_evidence(m) for m in self._retrieved_memories]
        )
        if self.stash_raw_retrieval:
            self._qa_evidence_raw.append(
                [dict(m) for m in self._retrieved_memories if isinstance(m, dict)]
            )
        self._qa_search_queries.append(list(self._cur_qa_queries))
        self._qa_search_top_k.append(list(self._cur_qa_top_k))
        # The submitted answer (qa_answers[-1]) IS the fixed answer, so its judge
        # verdict is the fixed verdict — record it on _qa_A too, mirroring what the
        # base _compute_qa_A would score for the submitted answer. _qa_A MUST be
        # non-None on scored QAs: the reward fn runs with use_judge_outcome=True
        # (a phased hard requirement) and fail-LOUD raises ValueError when
        # n_scored>0 but qa_A is all-None (memory_reward.py:274). That raise was
        # swallowed by memory_env's reward-except (reward_error_flag=1.0), leaving
        # reward=0 AND — worse — never producing the per_qa_evidence_chunks /
        # per_qa_f1 metadata the ingest-credit routing needs, so every ingest group
        # collapsed to zero signal → dropped → no gradient. _qa_A_agentic stays
        # honestly None (no agentic query ran); _qa_A_fixed keeps the same verdict.
        fixed_verdict = self._compute_qa_A_fixed(answer)
        self._qa_A.append(fixed_verdict)
        self._qa_A_agentic.append(None)
        self._qa_A_fixed.append(fixed_verdict)
        self._qa_retrieved_chunks.append(self._compute_qa_retrieved_chunks())
        self._qa_W.append(self._compute_qa_W())
        # Answer-wrong localization for the fixed verdict: re-answer a fixed-WRONG
        # QA over the evidence-indexed memories. Same None discipline (switch OFF /
        # no judge / not wrong / no gold / fail-soft).
        self._qa_reanswer_fixed.append(
            self._compute_qa_reanswer(gate_A=fixed_verdict)
            if self.reanswer_localize else None
        )
        self._cur_qa_queries = []
        self._cur_qa_top_k = []

    # --------------------------------------------------- shared-pool protection

    def _on_episode_end(self) -> None:
        """Never tear down a shared frozen pool from a query/pool-build episode.

        ``Mem0Factory.set_defer_cleanup(True)`` (set process-wide by the backend/
        entry) already makes cleanup a no-op, but this guard makes the intent
        explicit per-worker and survives if defer is ever toggled off.

        When NOT attached to a shared pool (ingest-phase fresh run_id) we tear the
        store down with ``force=True``. Plain cleanup would hit the process-wide
        defer latch the pool freeze arms and no-op, so every ingest episode's
        store would survive until the next query step's ``cleanup_all`` — an
        ni × train_batch × n pile-up of live qdrant namespaces and history dbs.
        """
        pool_rid = self._stamped_pool_run_id()
        if pool_rid and self.run_id == str(pool_rid):
            # Detach without deleting: null run_id like the base does, but skip the
            # Mem0Factory.cleanup call that would drop the shared store's vectors.
            self.run_id = None
            return
        rid = self.run_id
        self.run_id = None
        if rid is None:
            return
        try:
            Mem0Factory.cleanup(rid, force=True)
        except Exception:  # noqa: BLE001 — cleanup must never break the rollout
            pass

    # ------------------------------------------------------- reward / metrics

    def _extra_reward_info(self) -> dict:
        """Add the fixed-query per-QA verdicts to the reward ``info`` so they reach
        terminal metadata (the phased workflow routes ingest-event reward off
        ``per_qa_A_fixed``). Base contributes the write-count scalar."""
        out = dict(super()._extra_reward_info())
        out["qa_A_fixed"] = list(self._qa_A_fixed)
        out["qa_reanswer_fixed"] = list(self._qa_reanswer_fixed)
        return out

    @staticmethod
    def _new_agentic_stats() -> dict:
        stats = AgenticMemoryEnv._new_agentic_stats()
        stats["agentic_fixed_query_calls"] = 0
        return stats

    def _finish(self, reason: str, truncated: bool = False) -> tuple[dict, float, bool, dict]:
        # Record the fixed-query call count before base flattens _agentic_stats.
        if isinstance(self._agentic_stats, dict):
            self._agentic_stats["agentic_fixed_query_calls"] = int(self._fixed_query_calls)
        obs, reward, done, info = super()._finish(reason=reason, truncated=truncated)
        # Inject per_qa_A_fixed into terminal metadata (index-parallel to
        # per_qa_evidence_chunks, which the base reward fn already emits) so the
        # workflow's _judge_event_rewards_fixed can route ingest-event reward.
        meta = info.get("metadata")
        if isinstance(meta, dict):
            meta["per_qa_A_fixed"] = list(self._qa_A_fixed)
            meta["per_qa_reanswer_fixed"] = list(self._qa_reanswer_fixed)
        # In the ingest phase the trained answer stream is the fixed-query
        # verdict.  The base env may have had no agentic ``per_qa_A`` entries,
        # so derive the same credit-step counters from the fixed arrays here.
        # They are emitted only while an attribution switch is enabled.
        if (
            (self.reanswer_localize or self.query_reanswer_gate)
            and self._current_phase() == INGEST
            and self._qa_A_fixed
        ):
            a_values = self._qa_A_fixed
            r_values = self._qa_reanswer_fixed
            credit_metrics = {
                    "credit_step_n_questions": float(len(a_values)),
                    "credit_step_n_answer_correct": float(
                        sum(1 for a in a_values if a is not None and float(a) == 1.0)
                    ),
                    "credit_step_n_answer_wrong": float(
                        sum(1 for a in a_values if a is not None and float(a) == 0.0)
                    ),
                    "credit_step_n_reanswer_correct": float(
                        sum(
                            1
                            for i, a in enumerate(a_values)
                            if a is not None
                            and float(a) == 0.0
                            and i < len(r_values)
                            and r_values[i] is not None
                            and float(r_values[i]) == 1.0
                        )
                    ),
                    "credit_step_n_answer_unmeasured": float(
                        sum(1 for a in a_values if a is None)
                    ),
            }
            if isinstance(meta, dict):
                meta.update(credit_metrics)
            info.update(credit_metrics)
        if self.reanswer_localize or self.query_reanswer_gate:
            # Numeric one-hot phase markers make SwanLab curves unambiguous
            # when ingest/query steps alternate in the same training run.
            is_ingest = self._current_phase() == INGEST
            info["credit_step_phase_ingest"] = 1.0 if is_ingest else 0.0
            info["credit_step_phase_query"] = 0.0 if is_ingest else 1.0
        # Flatten episode-mean scalars onto terminal info (omit a key with no
        # non-None samples — the "never emit 0" convention).
        self._flatten_phased_scalars(info, "avg_A_fixed", self._qa_A_fixed)
        self._flatten_phased_scalars(info, "avg_A_agentic", self._qa_A_agentic)
        return obs, reward, done, info

    @staticmethod
    def _flatten_phased_scalars(info: dict, base_key: str, values: list) -> None:
        """Add ``{base_key}`` (mean over judged) and ``{base_key}_strict`` (Σ / n
        judged, denominator parity with the reward anchor) as top-level floats.

        Omits both keys entirely when nothing was judged (no non-None entry), so
        the SwanLab mean is over reporting episodes only — never a spurious 0.
        """
        scored = [float(v) for v in values if v is not None]
        if not scored:
            return
        n = len(scored)
        info[base_key] = sum(scored) / n
        info[f"{base_key}_strict"] = sum(scored) / n
