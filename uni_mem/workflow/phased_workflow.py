"""``PhasedMemoryAgentWorkflow`` — workflow subclass for phased GRPO training.

Adds phase-aware commit + fixed-query ingest credit on top of
``MemoryAgentWorkflow`` WITHOUT touching the base:

* **phase stamp** — overrides ``_stamp_qa_fields`` (the narrow seam called at the
  top of ``run()`` before the first await) to write the active phase + shared pool
  run_id onto the task, which ``PhasedAgenticMemoryEnv.reset`` reads. Reuses the
  existing task-stamp delivery channel; ``run()`` stays untouched.
* **phase-aware commit** — overrides ``_commit_per_event`` to commit ONLY the
  trained phase's event trajectories: ingest ``i{c}`` (reward from the fixed-query
  verdict ``per_qa_A_fixed``) for ingest phases, query ``q{i}`` (reward from the
  agentic ``per_qa_A``) for query phases. The dropped phase's trajectories are not
  committed → that policy is unchanged.
* **metrics** — overrides ``collect_metrics`` to additionally surface the phased
  ``avg_A_fixed*`` / ``avg_A_agentic*`` scalars (the base whitelist can't be
  edited).

The active phase is a pure function of the trainer ``global_step`` (read from the
cross-episode Store via the inherited ``_current_global_step``), so all n GRPO
siblings at one step agree on the phase — the fairness invariant.
"""
from __future__ import annotations

from typing import Any

from .memory_workflow import MemoryAgentWorkflow
from .keys import VALIDATE_FIELD
from ..environments.phased_memory_env import (
    PHASE_POOL_BUILD,
    PHASE_STAMP_FIELD,
    POOL_RUN_ID_STAMP_FIELD,
)
from ..trainer.pool_manager import (
    INGEST,
    QUERY,
    active_phase,
    epoch_for_step,
    pool_run_id,
)

# Phased episode-mean scalars to surface to batch/* (the base EPISODE_METRIC_KEYS
# is frozen; collect_metrics merges these on top). All monitoring-only.
PHASED_METRIC_KEYS = (
    "avg_A_fixed",
    "avg_A_fixed_strict",
    "avg_A_agentic",
    "avg_A_agentic_strict",
    "agentic_fixed_query_calls",
)


class PhasedMemoryAgentWorkflow(MemoryAgentWorkflow):
    """MemoryAgentWorkflow that trains one phase at a time (see module docstring)."""

    def __init__(
        self,
        *args,
        alt_ingest_steps: int = 1,
        alt_query_steps: int = 1,
        pool_run_id_prefix: str = "pool",
        report_agentic_query: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._alt_ingest_steps = max(1, int(alt_ingest_steps))
        self._alt_query_steps = max(1, int(alt_query_steps))
        self._pool_run_id_prefix = str(pool_run_id_prefix)
        self._report_agentic_query = bool(report_agentic_query)

    # ---------------------------------------------------------- phase decision

    async def run(self, task: dict, uid: str, **kwargs) -> None:
        """Scope pool sampling to this attempt, including pooled-instance reuse."""
        from ..trainer.pool_build_retry import POOL_BUILD_TEMPERATURE_FIELD

        original = self._gen_kwargs
        if task.get(PHASE_STAMP_FIELD) == PHASE_POOL_BUILD:
            temperature = float(task.get(POOL_BUILD_TEMPERATURE_FIELD, 0.0))
            # VerlEngine consumes flat per-call sampling overrides. Temperature
            # overrides the validation default (which is normally greedy).
            self._gen_kwargs = {
                **original,
                "temperature": temperature,
            }
        try:
            return await super().run(task, uid, **kwargs)
        finally:
            self._gen_kwargs = original

    def _active_phase(self, step: int | None = None) -> str:
        s = self._current_global_step() if step is None else int(step)
        return active_phase(
            s,
            alt_ingest_steps=self._alt_ingest_steps,
            alt_query_steps=self._alt_query_steps,
        )

    def _pool_run_id_for(self, conversation_id: str, step: int) -> str:
        epoch = epoch_for_step(
            step,
            alt_ingest_steps=self._alt_ingest_steps,
            alt_query_steps=self._alt_query_steps,
        )
        return pool_run_id(self._pool_run_id_prefix, str(conversation_id), epoch)

    def _stamped_phase(self) -> str:
        """The phase this episode actually RAN, read back off the task stamp.

        ``_stamp_qa_fields`` already wrote it at episode start; re-deriving it from
        ``_current_global_step()`` at commit time would re-read the Store and,
        should the two ever disagree, split the episode by one phase while the env
        ran the other. The env reads the same stamp (``_current_phase``), so this
        keeps writer/reader on one value. Falls back to the live computation when
        no stamp is present (direct construction / tests).
        """
        if isinstance(self.task, dict):
            stamped = self.task.get(PHASE_STAMP_FIELD)
            if stamped:
                return str(stamped)
        return self._active_phase()

    # --------------------------------------------------- task stamp (phase/pool)

    def _stamp_qa_fields(self, task: dict, run_kwargs: dict) -> dict:
        """Extend the base R-5 stamp with the phased phase + pool run_id, so
        ``PhasedAgenticMemoryEnv.reset`` knows which phase to run and which frozen
        pool to attach to. Stamped from the SAME global_step the base uses, so all
        siblings at one step get the same phase.

        EXCEPTION — pool-build tasks: the backend's ``_build_pools_greedy`` drives
        its ingestion tasks through this same ``run()``, having already stamped
        ``PHASE_STAMP_FIELD=pool_build`` + the deterministic pool run_id
        (``phased_backend_ext.pool_build_tasks``). The schedule phase at that step
        is ``query`` (pools are only built on query steps), so overwriting the
        stamp would send the pool-build episode down the env's query branch —
        ingestion SKIPPED, pool left empty, and then the real query rollouts
        answer from that empty store (reward ≈ 0 for every sibling → the group is
        dropped, no gradient). Preserve the incoming pool-build stamp verbatim.
        """
        task = super()._stamp_qa_fields(task, run_kwargs)
        if str(task.get(PHASE_STAMP_FIELD) or "") == PHASE_POOL_BUILD:
            return task  # backend-stamped pool build — phase/pool_rid already set
        if task.get(VALIDATE_FIELD):
            # Validation rollout (base already stamped VALIDATE_FIELD): run the
            # STANDARD agentic path — no phase, no pool attach. Validation pools are
            # never built by the backend (`_maybe_build_pools` skips is_validation),
            # so stamping a query phase here would attach val to an unbuilt empty
            # pool → val J-score collapses to ~0. The env sees no phase stamp and
            # falls through to normal ingest→agentic-query flow.
            return task
        step = self._current_global_step()
        phase = self._active_phase(step)
        task[PHASE_STAMP_FIELD] = phase
        if phase == QUERY:
            conv_id = str(task.get("conversation_id", ""))
            task[POOL_RUN_ID_STAMP_FIELD] = self._pool_run_id_for(conv_id, step)
        return task

    # ------------------------------------------------------ phase-aware commit

    def _is_pool_build_episode(self) -> bool:
        """True for the backend's side-effect-only ingestion pass.

        ``_build_pools_greedy`` drives these through ``execute_tasks`` and discards
        the resulting episode; they must commit NOTHING. Before the commit path
        read the phase STAMP this was accidental — the schedule phase at a
        pool-build step is ``query``, so the ``q*`` filter happened to drop their
        ``i*`` segments. Now it is explicit.
        """
        return bool(
            isinstance(self.task, dict)
            and str(self.task.get(PHASE_STAMP_FIELD) or "") == PHASE_POOL_BUILD
        )

    def _is_validation_episode(self) -> bool:
        """True when this episode is a validation rollout.

        ``run()`` re-latches the STAMPED task onto ``self.task`` before the first
        await, and ``_stamp_qa_fields`` writes ``VALIDATE_FIELD`` for val rollouts
        (base) — so the flag is readable here for every episode, including
        error-terminated ones. Pool builds also carry VALIDATE_FIELD (they ride
        ``execute_tasks(..., is_validation=True)``) but are filtered out ahead of
        this check by ``_is_pool_build_episode``.
        """
        return bool(isinstance(self.task, dict) and self.task.get(VALIDATE_FIELD))

    def _commit_validation_episode(self) -> None:
        """Commit the WHOLE trajectory (non-phased shape) for validation rollouts.

        Validation doesn't train, and it deliberately runs the standard agentic
        ingest→query flow with no phase stamp (``_stamp_qa_fields`` returns early,
        ``PhasedAgenticMemoryEnv._is_validation``). Splitting it by the trainer's
        active phase would therefore drop half of every val batch's metrics: the
        env flattens the episode scalars (``avg_A``, ``num_answered``, …) onto the
        TERMINAL step only (``memory_env.py:518-530``), which always belongs to a
        ``q{i}`` segment — so on an ingest-phase step the phase filter keeps only
        ``i{c}`` and ``collect_metrics`` / ``assign_episode_correctness`` find no
        terminal metadata at all. Result before this branch: ``val/locomo/avg_A``
        appeared on every OTHER validation (test_freq=5 at 1:1 → a point every 10
        steps), and the surviving val reward/pass@1 were structurally 0 because a
        val episode's ``per_qa_A_fixed`` is all-None by design
        (``phased_memory_env.py:276-285``). The full agentic rollout was paid for
        either way — only the reporting was lost.

        Reward is left None so ``compute_trajectory_reward`` fills it from the
        terminal step, exactly as the base episode-mode commit does.
        """
        self.commit(trajectory=self._traj, name="episode")

    def _commit_per_event(self) -> None:
        """Commit only the trained phase's event trajectories.

        Reuses the base segmentation (steps split by ``make_event_key``). Ingest
        phases route reward off ``per_qa_A_fixed`` (fixed-query verdict) and commit
        ``i{c}`` only; query phases use the base ``per_qa_A`` routing and commit
        ``q{i}`` only. The dropped phase's trajectories are never committed → that
        policy gets no gradient.

        VALIDATION is exempt (see ``_commit_validation_episode``): it doesn't train,
        so phase-splitting it only loses metrics. POOL BUILDS commit nothing.
        """
        from ..rl.credit.context import make_event_key
        from .._shim import Trajectory

        steps = self._traj.steps
        if not steps:
            return
        if self._is_pool_build_episode():
            terminal = steps[-1]
            self._terminal_meta_fallback = dict(terminal.info or {}) if isinstance(terminal.info, dict) else {}
            self._terminal_reward_fallback = float(terminal.reward if terminal.reward is not None else 0.0)
            return
        if self._is_validation_episode():
            self._commit_validation_episode()
            return
        terminal = steps[-1]
        meta = terminal.info.get("metadata") if isinstance(terminal.info, dict) else None
        meta = dict(meta or {})
        episode_reward = float(terminal.reward if terminal.reward is not None else 0.0)

        segments: dict[str, list] = {}
        for step in steps:
            info = step.info if isinstance(step.info, dict) else {}
            key = make_event_key(
                str(info.get("event_type", "ingest")), int(info.get("event_index", 0) or 0)
            )
            segments.setdefault(key, []).append(step)

        phase = self._stamped_phase()
        if phase == QUERY:
            # Query training: agentic verdicts, keep q-events only.
            # Stock phased keeps its historical query reward semantics when only
            # ingest localization is enabled; the explicit query gate is the
            # opt-in path for evnext/query attribution.
            if self._reanswer_localize and not self._query_reanswer_gate:
                old = self._query_reanswer_gate
                old_localize = self._reanswer_localize
                self._query_reanswer_gate = False
                self._reanswer_localize = False
                try:
                    rewards = self._judge_event_rewards(segments, meta, episode_reward)
                finally:
                    self._query_reanswer_gate = old
                    self._reanswer_localize = old_localize
            else:
                rewards = self._judge_event_rewards(segments, meta, episode_reward)
            keep = lambda k: k.startswith("q")
        else:
            # Ingest training: fixed-query verdicts routed to ingest chunks.
            rewards = self._judge_event_rewards_fixed(segments, meta, episode_reward)
            keep = lambda k: k.startswith("i")

        for key, seg_steps in segments.items():
            if not keep(key):
                continue
            if key not in rewards:  # unmeasured → not committed (base discipline)
                continue
            self.commit(trajectory=Trajectory(reward=rewards[key], steps=seg_steps), name=key)

    def _judge_event_rewards_fixed(
        self, segments: dict, meta: dict, episode_reward: float
    ) -> dict:
        """Ingest-event rewards from the FIXED-query verdict.

        Mirror of the base ``_judge_event_rewards`` ingest branch but reads
        ``per_qa_A_fixed`` instead of ``per_qa_A``: ingest ``i{c}`` reward = sum of
        ``per_qa_A_fixed[q]`` over the QAs whose ``per_qa_evidence_chunks[q]`` owns
        chunk ``c`` (None-A QAs excluded). No routable measured QA → 0.0, still
        committed (the group-drop tier prunes reward-constant groups). Query keys
        get no entry here (dropped by the caller anyway).

        When ``reanswer_localize`` is on, the answer-wrong localization correction
        is folded in identically to the base ``_judge_event_rewards``: a fixed-WRONG
        QA whose re-answer over the evidence-indexed memories got it right
        (``per_qa_reanswer_fixed[i] == 1``) contributes +1.0 to its owning chunk —
        the write side was fine, the fixed-query retrieval missed it. An
        UNMEASURED re-answer (None) excludes that QA from the contribution (it is
        neither a write-fault nor a bonus), so a sibling that failed to measure is
        not silently penalised against ones that did. The group still commits.
        """
        per_qa_A = list(meta.get("per_qa_A_fixed", []) or [])
        evidence = list(meta.get("per_qa_evidence_chunks", []) or [])
        per_qa_reanswer = list(meta.get("per_qa_reanswer_fixed", []) or [])

        def qa_a(i: int):
            v = per_qa_A[i] if 0 <= i < len(per_qa_A) else None
            return None if v is None else float(v)

        def owning(i: int) -> set:
            out: set = set()
            ev = evidence[i] if 0 <= i < len(evidence) else None
            for c in ev or []:
                try:
                    out.add(int(c))
                except (TypeError, ValueError):
                    continue
            return out

        def reanswer_bonus(i: int) -> float | None:
            # None => unmeasured => exclude the QA from the routed contribution.
            if not self._reanswer_localize:
                return 0.0  # switch OFF: baseline A-only sum, no correction applied
            if (a := qa_a(i)) is None:
                return None
            if a != 0.0:
                return 0.0  # correct answer: no localization correction
            rv = per_qa_reanswer[i] if 0 <= i < len(per_qa_reanswer) else None
            if rv is None:
                return None  # unmeasured → exclude (not a write-fault, not a bonus)
            return 1.0 if rv == 1.0 else 0.0

        rewards: dict = {}
        masked_ingest: set[int] = set()
        if self._reanswer_localize:
            for i, _a in enumerate(per_qa_A):
                if qa_a(i) == 0.0:
                    rv = per_qa_reanswer[i] if i < len(per_qa_reanswer) else None
                    if rv is None:
                        masked_ingest.update(owning(i))
        for key in segments:
            if key.startswith("i"):
                chunk = int(key[1:])
                if chunk in masked_ingest:
                    continue
                routed = []
                for i in range(len(per_qa_A)):
                    if not (chunk in owning(i)):
                        continue
                    a = qa_a(i)
                    if a is None:
                        continue
                    b = reanswer_bonus(i)
                    if b is None:
                        continue  # unmeasured re-answer → not counted as write-fault
                    routed.append(a + b)
                rewards[key] = float(sum(routed))
        return rewards

    # --------------------------------------------------------------- metrics

    def collect_metrics(self, episode) -> None:
        """Base metrics + the phased avg_A_* scalars (base whitelist is frozen)."""
        super().collect_metrics(episode)
        metrics = dict(getattr(episode, "metrics", {}) or {})
        for traj in episode.trajectories:
            meta = self._terminal_meta(traj)
            for key in PHASED_METRIC_KEYS:
                if key in meta and isinstance(meta[key], (int, float)):
                    metrics[key] = float(meta[key])
        fallback = getattr(self, "_terminal_meta_fallback", {})
        if isinstance(fallback, dict):
            for key in PHASED_METRIC_KEYS:
                if key not in metrics and isinstance(fallback.get(key), (int, float)):
                    metrics[key] = float(fallback[key])
        episode.metrics = metrics
