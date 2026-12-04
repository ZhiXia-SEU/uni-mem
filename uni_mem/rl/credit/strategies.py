"""Base credit-assignment strategies shipped with the framework.

Three strategies, demonstrating the two shapes discussed in the design plus the
regression baseline. Add your own next to them: subclass ``CreditAssigner``,
``@register_credit_assigner("name")``, set ``rllm.credit.strategy: name``.

- ``episode_broadcast``  — every step gets the episode-level GRPO advantage A_ep.
                           Identical to Phase-1 broadcast; the null/regression
                           gate ("turning credit on must not change anything yet").
- ``per_event_grpo``     — A-shape: each event gets its OWN baseline across the n
                           sibling rollouts. Query event reward = per_qa_f1[i];
                           ingest reward = episode_reward placeholder (no intrinsic
                           per-chunk outcome — replace ``_event_reward`` with real
                           attribution).
- ``per_event_retrieval`` — B2: retrieval-only event credit. Query events get a
                           per-event GRPO advantage from retrieval recall R
                           (provenance ∩ of retrieved/evidence chunks); ingest
                           events stay byte-for-byte episode_broadcast (write-side
                           attribution untouched). The first true per-event
                           experiment; G5 (ingest write variance) is measured on
                           top of it to decide B3 go/no-go.
- ``episode_redistribute`` — B-shape: take A_ep and route it across events by
                           weights w(r,e). Mock w≡1 degenerates to broadcast;
                           replace ``event_weights`` with real attribution.
- ``per_event_conditional`` — B3 (Phase E): full conditional attribution. Write
                           loop scores ingest events by strict-W (routed to the
                           owning ingest event via evidence→chunk provenance);
                           retrieval loop scores query events by recall R **only on
                           the {W=1} subset**; an additive, per-category outcome
                           anchor A(q); and an episode-scalar volume cost on the
                           last (never-dropped) event. Replaces the ingest
                           placeholder of ``per_event_grpo``.
"""
from __future__ import annotations

import warnings

from .base import CreditAssigner, grpo_normalize, register_credit_assigner
from .context import SiblingGroup, parse_event_key

# --------------------------------------------------------------------------- #
# Phase F — write-cost pricing modes (per_event_conditional).
#
# The episode-scalar write cost can be priced two ways. ``volume`` (default) uses
# a write-volume proxy (token体量 / created-memory count) — no dependence on the
# ``E_q`` evidence labels, so no double-penalty exposure. ``precision_at_k`` prices
# the retrieval-pollution rate (fraction of the retrieved set covering no evidence)
# — the most target-aligned signal, but ONLY safe behind the G4 evidence-coverage
# hard gate (see ``PerEventConditional`` docstring + design §写入成本该对什么定价).
# --------------------------------------------------------------------------- #
COST_MODE_VOLUME = "volume"
COST_MODE_PRECISION_AT_K = "precision_at_k"
VALID_COST_MODES = (COST_MODE_VOLUME, COST_MODE_PRECISION_AT_K)


@register_credit_assigner("episode_broadcast")
class EpisodeBroadcast(CreditAssigner):
    """Phase-1-equivalent: broadcast the episode GRPO advantage to every step."""

    def event_advantages(self, group: SiblingGroup) -> dict[tuple[int, str], float]:
        out: dict[tuple[int, str], float] = {}
        for sr in group.step_rows:
            out[(sr.idx, sr.event_key)] = group.rollouts[sr.idx].episode_advantage
        return out


@register_credit_assigner("per_event_grpo")
class PerEventGRPO(CreditAssigner):
    """A-shape: per-event group-relative advantage across the n siblings.

    For each event key, gather the n rollouts' rewards on THAT event and
    GRPO-normalize within the event group. Query reward is the event's per_qa_f1;
    ingest reward is the episode reward as a placeholder (swap in real per-chunk
    attribution in ``_event_reward``).
    """

    def __init__(self, norm_by_std: bool = True):
        self.norm_by_std = norm_by_std

    def _event_reward(self, sig, event_key: str) -> float:
        kind, index = parse_event_key(event_key)
        if kind == "query":
            return sig.query_reward(index)
        # ingest: no intrinsic outcome — placeholder. Real attribution goes here,
        # e.g. distribute downstream per_qa_f1 to the chunk via per_qa_retrieved
        # metadata.chunk_idx provenance.
        return float(sig.episode_reward)

    def event_advantages(self, group: SiblingGroup) -> dict[tuple[int, str], float]:
        out: dict[tuple[int, str], float] = {}
        for ek in group.event_keys():
            vals = {
                idx: self._event_reward(sig, ek)
                for idx, sig in group.rollouts.items()
                if group.rollout_has_event(idx, ek)
            }
            for idx, adv in grpo_normalize(vals, norm_by_std=self.norm_by_std).items():
                out[(idx, ek)] = adv
        return out

    def droppable_events(self, group: SiblingGroup) -> set[str]:
        """Events whose reward is identical across every sibling that has them.

        ``grpo_normalize`` of a constant group is exactly all-zeros (mean-centred,
        std≈0 → 0), and singleton groups are zero too. So those rows carry no
        gradient and dropping them is a precise no-op on the survivors' advantages
        — the typical mass case being chunks no sibling's correct answer ever used
        (reward 0 across the board). Reward only; A_ep is not read.
        """
        drop: set[str] = set()
        for ek in group.event_keys():
            vals = [
                self._event_reward(sig, ek)
                for idx, sig in group.rollouts.items()
                if group.rollout_has_event(idx, ek)
            ]
            if not vals:
                continue
            first = vals[0]
            if all(v == first for v in vals):  # constant (incl. all-zero) or singleton
                drop.add(ek)
        return drop


@register_credit_assigner("per_event_retrieval")
class PerEventRetrieval(CreditAssigner):
    """B2: retrieval-only event credit — the first true per-event experiment.

    Isolates the *retrieval* loop. Query events get a real per-event GRPO advantage
    driven by retrieval recall ``R``; ingest (write) events are left **exactly** as
    ``episode_broadcast`` (A_ep), so write-side attribution is untouched. This is
    the definition of B2: validate the cheap retrieval signal end-to-end before
    investing in the W-probe load-bearing wall (Phase D). Whether to advance to B3
    is decided by G5 (ingest cross-sibling write variance), measured on top of this
    strategy in a real run — not by this code.

    Design choices baked in here (see docs/rl_event_credit/plan.md "Phase C", which
    left these as open knobs — all overridable):

    * **R = continuous recall** ``|retrieved_chunks ∩ evidence_chunks| / |evidence
      _chunks|`` per query event (richer than a binary "hit ≠ ∅"). Both sets are
      the Phase-B provenance signals: ``per_qa_evidence_chunks[i]`` (evidence's
      owning ingest chunks) and ``per_qa_retrieved_chunks[i]`` (chunks the QA's
      retrieval set surfaced, joined from memory ids → write-time ``chunk_idx``).
      A(q) is deliberately NOT folded in: B2 scores retrieval recall only; the
      graded-judge outcome anchor is a more-B3 concern (and if added, additively,
      never multiplicatively — see the design's outcome-anchor argument).
    * **|evidence_chunks[i]| == 0 → recall undefined → EXCLUDE the QA** from this
      event's scoring (no entry emitted → its rows get 0.0, no gradient). Recording
      0 would mislabel "can't attribute" (evidence not ingested / no evidence field
      / cat=5 placeholder) as "retrieval failed". Evidence is data-derived and so is
      identical across the n siblings, so exclusion is all-or-nothing per event in
      practice; the per-rollout loop is just defensive.
    * **None/empty ``retrieved`` WITH evidence present → recall 0.0** (a genuine
      retrieval-miss signal, kept). Known bias: the Phase-B join fail-softs to ``{}``
      on a backend hiccup, indistinguishable from a real miss — accepted for B2 (R
      is the cheap, known-direction signal; content/fidelity is W's job, Phase D).

    Drop is NOT implemented (inherits the empty default): ingest is pure broadcast
    so its A_ep differs across siblings and is never droppable; query zero-variance
    deletion is left to a later phase (re-check §5 all-or-nothing + token-mean
    interaction before adding it).
    """

    def __init__(self, norm_by_std: bool = True):
        self.norm_by_std = norm_by_std

    @staticmethod
    def _qa_recall(sig, index: int):
        """Continuous retrieval recall for query event ``q{index}``.

        Returns ``None`` when recall is undefined (evidence missing/empty → the QA
        is excluded from scoring), else ``|retrieved ∩ evidence| / |evidence|`` in
        [0, 1]. Safe against None / out-of-range / empty entries.
        """
        ev = sig.per_qa_evidence_chunks
        if not (0 <= index < len(ev)):
            return None
        evidence = ev[index]
        if not evidence:                       # None or empty → undefined → exclude
            return None
        evidence_set = set(evidence)
        rt = sig.per_qa_retrieved_chunks
        retrieved = rt[index] if 0 <= index < len(rt) else None
        retrieved_set = set(retrieved) if retrieved else set()
        return len(retrieved_set & evidence_set) / len(evidence_set)

    def event_advantages(self, group: SiblingGroup) -> dict[tuple[int, str], float]:
        out: dict[tuple[int, str], float] = {}
        for ek in group.event_keys():
            kind, index = parse_event_key(ek)
            if kind == "ingest":
                # B2: write-side untouched — byte-for-byte episode_broadcast (A_ep).
                for idx, sig in group.rollouts.items():
                    if group.rollout_has_event(idx, ek):
                        out[(idx, ek)] = sig.episode_advantage
                continue
            # query: per-event GRPO over retrieval recall R, across the siblings
            # that own this event AND have a defined recall (others excluded).
            vals = {}
            for idx, sig in group.rollouts.items():
                if not group.rollout_has_event(idx, ek):
                    continue
                r = self._qa_recall(sig, index)
                if r is None:
                    continue                   # undefined recall → don't penalize
                vals[idx] = r
            for idx, adv in grpo_normalize(vals, norm_by_std=self.norm_by_std).items():
                out[(idx, ek)] = adv
        return out


@register_credit_assigner("episode_redistribute")
class EpisodeRedistribute(CreditAssigner):
    """B-shape: redistribute the episode advantage A_ep across events by weights.

    ``A(r,e) = A_ep(r) * w(r,e) / mean_e w(r,e)`` — the per-rollout normalization
    keeps it a partition of A_ep (no credit duplication). The mock ``event_weights``
    returns w≡1, which degenerates to ``episode_broadcast``; override it with real
    routing weights (e.g. from gt-answer/evidence attribution).
    """

    def event_weights(self, sig, event_keys: list[str]) -> dict[str, float]:
        return {ek: 1.0 for ek in event_keys}  # mock: uniform routing

    def event_advantages(self, group: SiblingGroup) -> dict[tuple[int, str], float]:
        out: dict[tuple[int, str], float] = {}
        for idx, sig in group.rollouts.items():
            eks = group.events_of_rollout(idx)
            if not eks:
                continue
            w = self.event_weights(sig, eks)
            mean_w = sum(w.values()) / len(w) if w else 1.0
            for ek in eks:
                scale = (w.get(ek, 0.0) / mean_w) if mean_w > 0 else 1.0
                out[(idx, ek)] = sig.episode_advantage * scale
        return out


@register_credit_assigner("per_event_conditional")
class PerEventConditional(CreditAssigner):
    """B3 (Phase E): full conditional event-credit attribution.

    Replaces the ``per_event_grpo`` ingest placeholder (``episode_reward``) with a
    real, conditional decomposition of every QA's outcome into a write loop and a
    retrieval loop, each scored only on the subset where its precondition holds —
    plus an additive, per-category outcome anchor and an episode-scalar write-volume
    cost. Consumes the Phase A–D signals carried on ``RolloutSignals``:
    ``per_qa_W`` (strict-W write fidelity), ``per_qa_A`` (graded-judge outcome),
    ``per_qa_category``, ``per_qa_evidence_chunks`` (owning ingest chunk(s)) and
    ``per_qa_retrieved_chunks`` (Phase-B provenance recall).

    Loci (see design "三个 QA 例子走一遍" — the spec these tests pin down):

    * **Write loop → ingest events ``i{chunk_idx}``.** Each QA ``q`` with a measured
      ``W(q)`` routes a contribution to the ingest event(s) that own its evidence
      (via ``per_qa_evidence_chunks``): ``W=1`` → positive, ``W=0`` → negative. This
      is where the ingest placeholder is replaced. A QA with ``W=None`` (unmeasured:
      no probe / excluded / no gold / fail-soft) is **excluded** from the write loop
      — never folded in as ``W=0``. A QA with no/empty owning chunks (can't route)
      is likewise skipped. Per ingest event the contributions are averaged across
      the QAs that route to it, then GRPO-normalized across the siblings.

    * **Retrieval loop → query events ``q{i}``, conditioned on ``{W=1}``.** Scored
      **only** when ``W(q)=1``: reward = continuous recall ``R`` (reused from
      ``PerEventRetrieval._qa_recall`` to keep口径 identical). ``W=0`` / ``W=None`` /
      recall-undefined → not scored (no entry → 0.0, no gradient). This is the
      "don't let retrieval take the blame for a write miss" conditionalization.

    * **Outcome anchor ``A(q)`` — additive, never multiplicative.** Applied to a
      locus's reward only when ``W∧R`` both hold (``W=1`` and recall>0). When the
      answer is correct (``A=1``) it adds ``+λ``. When wrong (``A=0``):
        - **single-hop** → noise-floor exemption: treated as a success (effective
          ``A=1``, adds ``+λ``) so the agent's correct write+retrieve is NOT
          penalized for frozen-answerer / judge noise it can't control.
        - **cat 2/3/4 (multi-hop / temporal / aggregation)** → NOT exempt: effective
          ``A=0`` (adds ``+0``), which after the per-event GRPO baseline becomes a
          relative penalty vs. correct siblings — because this bucket is most likely
          a real combination failure, not noise (design G3).
      ``A=None`` (unmeasured) → no anchor. The anchor rides BOTH loci (write and
      retrieve) on a ``W∧R`` QA, matching example 3.

    * **Episode-scalar write-volume cost.** A per-rollout volume scalar
      (``write_volume_fn``, default ``num_chunks``) priced by ``-cost_coeff`` and
      GRPO-normalized across siblings, then added onto each rollout's LAST event —
      the never-dropped anchor row (``drop.py`` force-keeps the last-step row). Must
      be an episode scalar on a never-dropped row, never per-ingest-event, or
      "siblings write alike → zero variance → dropped → cost vanishes → over-writing
      reopened" (design §写入成本 / analysis §5.5).

      ⚠ **Volume proxy is currently INERT (disclosed approximation).** No
      behavior-varying write-volume signal exists on ``RolloutSignals`` today —
      ``num_chunks`` is data-derived (identical across siblings) so it carries zero
      variance and contributes zero advantage. ``cost_coeff`` therefore defaults to
      ``0.0`` (fully off). The mechanism is wired and tested via an injected
      ``write_volume_fn``; **Phase F must inject a real per-rollout written-token /
      created-memory-count signal** (a new ``RolloutSignals`` field fed from env
      metadata — NOT a spec_hash field) and set ``cost_coeff>0`` to activate.

    * **Phase F — precision@k cost pricing behind the G4 gate.** ``cost_mode``
      selects what the episode-scalar cost prices: ``"volume"`` (default — the
      write-volume proxy above) or ``"precision_at_k"`` (the retrieval-pollution
      rate: fraction of the retrieved set covering no labeled evidence — the most
      target-aligned signal, design §写入成本该对什么定价). precision@k is a
      **systematic best-strategy-shifting bias** when evidence labels are
      incomplete: a faithful useful write gets double-penalized (no ``W`` credit AND
      counted as pollution → trains "write less"). So it is fail-CLOSED behind a
      **G4 hard gate**: ``cost_mode="precision_at_k"`` is honored ONLY when a
      measured ``evidence_coverage`` clears ``precision_at_k_coverage_gate``
      (default 1.0); otherwise the constructor forces the effective mode back to
      ``"volume"`` and warns. ``evidence_coverage=None`` (unmeasured) never clears
      the gate. The pollution rate is derived from the carried chunk provenance via
      ``pollution_fn`` (injectable); the default ``_default_pollution_rate`` is a
      chunk-level proxy that inherits the analysis §7 R-probe biases — a
      memory-level signal from env metadata is the eventual 待接线 upgrade (a new
      ``RolloutSignals`` field, NOT a spec_hash change).

    Phase F known-attribution-bias backlog (research backlog; NOT implemented here —
    each would change attribution semantics and several would touch env metadata =
    spec_hash, so they are deliberately deferred, not silently dropped):

    * **Edit-lineage / temporal blame (analysis §7.4).** A memory later
      ``delete``d or ``update``d into a wrong value is blamed on its OWNING ingest
      event (first write) because routing uses ``per_qa_evidence_chunks`` (owning
      chunk), not the editing event. A clean fix needs a chunk-SET lineage signal,
      or a write-time ``create_chunk_idx`` that ``update`` never overwrites (analysis
      §7.3) — but a single scalar can't represent "content came from {0,5}", and
      stamping it touches env metadata (spec_hash). 待接线 / deferred.
    * **facts layer (design §原子单位).** Attribution uses evidence turns as the
      atomic unit, not a facts decomposition. Deferred by design.
    * **"write-too-much crowds the top-k" mis-blame (design line 336).** Over-
      writing that pushes a relevant memory out of top-k surfaces as ``W=1 ∧ R=0``
      and is charged to the RETRIEVAL locus, though the root cause is on the write
      side. The precision@k cost above is the partial structural mitigation (it
      prices pollution episode-globally); a precise per-event re-attribution is
      deferred.

    The cost lands only on each rollout's LAST event — the never-dropped anchor row
    (``drop.py`` force-keeps the last-step row). Must be an episode scalar on a
    never-dropped row, never per-ingest-event, or "siblings write alike → zero
    variance → dropped → cost vanishes → over-writing reopened" (design §写入成本 /
    analysis §5.5). Phase F also owns enabling ``drop_zero_advantage_events`` for
    ingest — re-check the token-mean loss interaction (analysis §5.6) first; the
    training seam ships a startup guard that raises on the dangerous combination.

    Per-event baseline is preserved everywhere (``grpo_normalize`` per event group);
    this never degrades to a baseline-free absolute reward.
    """

    def __init__(
        self,
        *,
        norm_by_std: bool = True,
        outcome_lambda: float = 0.5,
        cost_coeff: float = 0.0,
        write_volume_fn=None,
        cost_mode: str = COST_MODE_VOLUME,
        precision_at_k_coverage_gate: float = 1.0,
        evidence_coverage: float | None = None,
        pollution_fn=None,
    ):
        self.norm_by_std = norm_by_std
        self.outcome_lambda = float(outcome_lambda)
        self.cost_coeff = float(cost_coeff)
        # Default volume proxy: num_chunks. INERT (constant across siblings) — see
        # class docstring. Phase F replaces this with a real per-rollout signal.
        self.write_volume_fn = write_volume_fn or (lambda sig: float(getattr(sig, "num_chunks", 0)))

        # ---- Phase F: precision@k cost pricing + G4 evidence-coverage gate ----
        cost_mode = str(cost_mode)
        if cost_mode not in VALID_COST_MODES:
            raise ValueError(
                f"unknown cost_mode {cost_mode!r}; valid: {VALID_COST_MODES}"
            )
        self.precision_at_k_coverage_gate = float(precision_at_k_coverage_gate)
        self.evidence_coverage = (
            None if evidence_coverage is None else float(evidence_coverage)
        )
        # Injectable pollution-rate function (per rollout) for precision@k pricing.
        # Default derives it from the carried retrieved/evidence chunk provenance.
        self.pollution_fn = pollution_fn or self._default_pollution_rate

        # G4 HARD GATE: precision@k is a systematic best-strategy-shifting bias when
        # evidence coverage is incomplete (a faithful useful write gets double-
        # penalized — no W credit AND counted as pollution → trains "write less";
        # design §写入成本该对什么定价 + analysis §evidence 标签噪声). So precision@k
        # is allowed ONLY when measured evidence coverage is proven >= the gate.
        # ``evidence_coverage=None`` means "not measured" → cannot clear the gate.
        # Insufficient/unmeasured coverage forces a fall-back to volume and warns;
        # this is a fail-CLOSED gate, never a silent acceptance.
        self.cost_mode = cost_mode
        self._effective_cost_mode = cost_mode
        if cost_mode == COST_MODE_PRECISION_AT_K:
            cov = self.evidence_coverage
            if cov is None or cov < self.precision_at_k_coverage_gate:
                self._effective_cost_mode = COST_MODE_VOLUME
                warnings.warn(
                    "per_event_conditional: cost_mode='precision_at_k' requested but "
                    f"evidence_coverage={cov!r} does not clear the G4 gate "
                    f"(>= {self.precision_at_k_coverage_gate}); falling back to "
                    "'volume' pricing to avoid double-penalizing under-labeled "
                    "evidence (design §写入成本该对什么定价 / analysis §evidence 标签噪声).",
                    RuntimeWarning,
                    stacklevel=2,
                )

    # ---- per-QA signal accessors (None-safe, out-of-range → None) ----------
    @staticmethod
    def _qa_value(seq, index):
        if seq is not None and 0 <= index < len(seq):
            return seq[index]
        return None

    @classmethod
    def _w(cls, sig, i):
        v = cls._qa_value(sig.per_qa_W, i)
        return None if v is None else float(v)

    @classmethod
    def _a(cls, sig, i):
        v = cls._qa_value(sig.per_qa_A, i)
        return None if v is None else float(v)

    @classmethod
    def _category(cls, sig, i):
        v = cls._qa_value(sig.per_qa_category, i)
        try:
            return int(v) if v is not None else 0
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _is_multihop(category) -> bool:
        """cat 2/3/4 = multi-hop / temporal / aggregation → noise-floor NOT exempt."""
        return category in (2, 3, 4)

    def _anchor(self, sig, i: int) -> float:
        """Additive outcome term for QA ``i`` — nonzero only when ``W∧R`` both hold.

        ``+λ`` on a correct answer; ``+λ`` on a single-hop wrong answer (noise-floor
        exemption: not penalized); ``+0`` on a multi-hop wrong answer (relative
        penalty after the GRPO baseline). ``A=None`` → 0. Never multiplicative.
        """
        if self._w(sig, i) != 1.0:
            return 0.0
        recall = PerEventRetrieval._qa_recall(sig, i)
        if not recall:                       # None or 0.0 → R not hit → no anchor
            return 0.0
        a = self._a(sig, i)
        if a is None:                        # outcome unmeasured → no anchor
            return 0.0
        if a == 0.0 and not self._is_multihop(self._category(sig, i)):
            a = 1.0                          # single-hop W∧R∧¬A → exempt (treat as success)
        return self.outcome_lambda * float(a)

    # ---- write-loop routing helpers ---------------------------------------
    def _owning_chunks(self, sig, i):
        """Set of owning ingest chunk indices for QA ``i`` (None if unroutable)."""
        ev = self._qa_value(sig.per_qa_evidence_chunks, i)
        if not ev:                           # None or empty → can't route
            return None
        out = set()
        for c in ev:
            try:
                out.add(int(c))
            except (TypeError, ValueError):
                continue
        return out or None

    def _write_reward(self, sig, i) -> float:
        """Write-loop reward for QA ``i``: W (decoupled base) + outcome anchor.

        ``W=1`` → 1.0 base; ``W=0`` → 0.0 base. The anchor is nonzero only on a
        ``W∧R`` QA, so example 1 (R=0) leaves the write reward at pure W — the
        "ingest credit decoupled from the final answer" property.
        """
        w = self._w(sig, i)                  # caller guarantees w is not None
        return float(w) + self._anchor(sig, i)

    def _compute(self, group: SiblingGroup) -> dict[tuple[int, str], float]:
        """Full per-event advantage dict — shared by assign() and droppable_events().

        Reads only reward-side signals (W/R/A/category/volume), never ``A_ep`` /
        ``episode_advantage``, so it is safe to call from ``droppable_events`` where
        the episode GRPO advantage is not yet computed.
        """
        out: dict[tuple[int, str], float] = {}
        for ek in group.event_keys():
            kind, index = parse_event_key(ek)
            if kind == "ingest":
                self._score_write_event(group, ek, index, out)
            else:
                self._score_retrieval_event(group, ek, index, out)
        self._apply_cost(group, out)
        return out

    def _score_write_event(self, group, ek, chunk_index, out):
        """Write loop: route every routable, W-measured QA to its owning ingest
        event, average the per-QA write rewards, then GRPO-normalize across siblings.

        A sibling contributes only if it has the event AND ≥1 QA whose evidence
        owns this chunk and whose W is measured (W!=None). Siblings with no measured
        routed QA are excluded from this event's group (no entry → 0.0), mirroring
        the recall-undefined exclusion — never scored as W=0.
        """
        vals: dict[int, float] = {}
        for idx, sig in group.rollouts.items():
            if not group.rollout_has_event(idx, ek):
                continue
            rewards = []
            for i in range(len(sig.per_qa_W)):
                if self._w(sig, i) is None:          # unmeasured → exclude
                    continue
                owning = self._owning_chunks(sig, i)
                if owning is None or chunk_index not in owning:
                    continue
                rewards.append(self._write_reward(sig, i))
            if rewards:
                vals[idx] = sum(rewards) / len(rewards)
        for idx, adv in grpo_normalize(vals, norm_by_std=self.norm_by_std).items():
            out[(idx, ek)] = adv

    def _score_retrieval_event(self, group, ek, qa_index, out):
        """Retrieval loop, conditioned on {W=1}: reward = recall R (+ anchor), scored
        only where W=1 and recall is defined. W=0 / W=None / recall-undefined → not
        scored (no entry → 0.0), so retrieval never takes the blame for a write miss.
        """
        vals: dict[int, float] = {}
        for idx, sig in group.rollouts.items():
            if not group.rollout_has_event(idx, ek):
                continue
            if self._w(sig, qa_index) != 1.0:        # condition on W=1
                continue
            recall = PerEventRetrieval._qa_recall(sig, qa_index)
            if recall is None:                       # undefined → exclude
                continue
            vals[idx] = float(recall) + self._anchor(sig, qa_index)
        for idx, adv in grpo_normalize(vals, norm_by_std=self.norm_by_std).items():
            out[(idx, ek)] = adv

    @staticmethod
    def _default_pollution_rate(sig) -> float:
        """precision@k pollution rate for one rollout: fraction of the retrieved set
        (across all sampled QAs) whose chunks cover NO labeled evidence chunk.

        Approximated from the carried provenance signals
        (``per_qa_retrieved_chunks`` / ``per_qa_evidence_chunks``): pool every QA's
        retrieved chunk and count how many fall outside the union of that QA's
        evidence chunks. ``1.0`` = nothing retrieved covered any evidence (max
        pollution), ``0.0`` = every retrieved chunk covered some evidence. Returns
        ``0.0`` when nothing was retrieved (no pollution to price).

        ⚠ This is a chunk-level proxy, NOT a memory-level precision@k, and inherits
        every R-probe bias in analysis §7 (7.2 false-positive inflation when a chunk
        holds multiple memories, 7.5 chunk-less writes invisible). It is gated behind
        G4 for exactly this reason. A memory-level pollution signal fed from env
        metadata is the eventual upgrade (待接线: needs a new RolloutSignals field, NOT
        a spec_hash change) — see class docstring.
        """
        rt = sig.per_qa_retrieved_chunks or []
        ev = sig.per_qa_evidence_chunks or []
        polluting = 0
        total = 0
        for i in range(len(rt)):
            retrieved = rt[i]
            if not retrieved:
                continue
            evidence = ev[i] if 0 <= i < len(ev) else None
            evidence_set = set(evidence) if evidence else set()
            for c in retrieved:
                total += 1
                if c not in evidence_set:
                    polluting += 1
        if total == 0:
            return 0.0
        return polluting / total

    def _cost_value(self, sig) -> float:
        """Per-rollout cost magnitude under the EFFECTIVE pricing mode (post-G4).

        ``volume`` → write-volume proxy; ``precision_at_k`` → retrieval pollution
        rate. The G4 gate already forced ``_effective_cost_mode`` back to volume if
        coverage was insufficient, so this never prices precision@k ungated.
        """
        if self._effective_cost_mode == COST_MODE_PRECISION_AT_K:
            return float(self.pollution_fn(sig))
        return float(self.write_volume_fn(sig))

    def _apply_cost(self, group, out):
        """Episode-scalar write cost, GRPO-normalized across siblings and added onto
        each rollout's LAST event (the never-dropped anchor row).

        INERT by default (``cost_coeff=0``). Cost magnitude is the effective-mode
        value (volume proxy, or precision@k pollution rate behind the G4 gate). Must
        be an episode scalar on a never-dropped row — see class docstring.
        """
        if self.cost_coeff == 0.0:
            return
        vols = {idx: -self.cost_coeff * self._cost_value(sig)
                for idx, sig in group.rollouts.items()}
        cost_adv = grpo_normalize(vols, norm_by_std=self.norm_by_std)
        for idx in group.rollouts:
            eks = group.events_of_rollout(idx)
            if not eks:
                continue
            last_ek = eks[-1]                        # last event = never-dropped anchor row
            out[(idx, last_ek)] = out.get((idx, last_ek), 0.0) + cost_adv.get(idx, 0.0)

    def event_advantages(self, group: SiblingGroup) -> dict[tuple[int, str], float]:
        return self._compute(group)

    def droppable_events(self, group: SiblingGroup) -> set[str]:
        """Events whose advantage is 0.0 for EVERY sibling (reward-only, no A_ep).

        With real ingest attribution an all-zero / constant ingest group GRPO-
        normalizes to zeros and is a precise no-op to drop. The cost term lands only
        on each rollout's LAST event, so we never flag a last event as droppable
        (and ``drop.py`` force-keeps last-step rows regardless). Drop stays OFF by
        default (``drop_zero_advantage_events``); ⚠ Phase F must re-check the
        token-mean loss interaction (analysis §5.6) before enabling it for ingest.
        """
        adv = self._compute(group)
        last_eks = {group.events_of_rollout(idx)[-1]
                    for idx in group.rollouts if group.events_of_rollout(idx)}
        drop: set[str] = set()
        for ek in group.event_keys():
            if ek in last_eks:
                continue
            if all(abs(adv.get((idx, ek), 0.0)) < 1e-12
                   for idx in group.rollouts if group.rollout_has_event(idx, ek)):
                drop.add(ek)
        return drop
