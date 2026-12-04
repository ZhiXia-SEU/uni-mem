"""MemoryEnv - shared base infrastructure for AgenticMemoryEnv.

This class holds only the mechanism reused across the memory-management
environment family: task / QA parsing and sampling, conversation chunking and
per-chunk mem0 metadata, the reward-wiring + episode-end cleanup chokepoint, and
the ``from_dict`` knob-popping skeleton. The concrete event loop (reset / step /
observations) lives in the subclass ``AgenticMemoryEnv``.

Inherits BaseEnv (not ToolEnvironment) because subclasses need custom episode
logic and ``reset(task=None)`` with their own observation shape.
"""
from __future__ import annotations

import datetime
import inspect
import json
import random
import re
from typing import Any

from .._rllm_shim import BaseEnv
from ..data.conversation_utils import parse_session_date, stable_seed
from ..tools.mem0_factory import Mem0Factory
from ..tools.memory_tools import TOOL_MAP
from ..utils import progress

_DEFAULT_MAX_STEPS = 50
_DEFAULT_QA_SAMPLE = 8
_DEFAULT_QA_SAMPLE_SEED = 42
_DEFAULT_TRUNCATE_TOKENS = None


def _reward_fn_accepts_info(reward_fn) -> bool:
    try:
        sig = inspect.signature(reward_fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    return "info" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
_CHUNK_SIZE_SENTINEL_MAX = 10_000  # values >= this collapse back to single-decision mode

_RAW_TEXT_TOOL = "__raw_text__"
_SESSION_MARKER_RE = re.compile(
    r"\[\s*Session\s+(?P<session_id>\d+)(?:\s+date:\s*(?P<date>[^\]]+))?\s*\]",
    re.IGNORECASE,
)


def _stringify_tool_output(output: Any) -> str:
    """Serialize a tool output to str so rllm's chat template parser can
    string-concatenate it into the message content field.

    list/dict becomes compact JSON; everything else becomes str(...).
    """
    if isinstance(output, (list, dict)):
        try:
            return json.dumps(output, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(output)
    return "" if output is None else str(output)


def _session_marker_fields(content: str) -> tuple[int | None, str]:
    """Extract session id/date from legacy ``[Session N date: ...]`` markers."""
    m = _SESSION_MARKER_RE.search(content or "")
    if not m:
        return None, ""
    sid: int | None
    try:
        sid = int(m.group("session_id"))
    except (TypeError, ValueError):
        sid = None
    return sid, (m.group("date") or "").strip()


def _utc_iso_from_session_date(date_str: str) -> str:
    parsed = parse_session_date(date_str)
    if parsed is None:
        try:
            parsed = datetime.datetime.fromisoformat(date_str.strip().rstrip("."))
        except ValueError:
            parsed = None
    if parsed is None:
        return ""
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.timezone.utc)
    return parsed.astimezone(datetime.timezone.utc).isoformat()


class MemoryEnv(BaseEnv):
    def __init__(
        self,
        task: dict[str, Any] | None = None,
        max_steps: int = _DEFAULT_MAX_STEPS,
        reward_fn=None,
        tool_map: dict[str, type] | None = None,
        qa_sample_size: int = _DEFAULT_QA_SAMPLE,
        qa_sample_seed: int = _DEFAULT_QA_SAMPLE_SEED,
        val_qa_sample_size: int = 0,
        mem0_config: dict | None = None,
        mem0_service: dict | None = None,
        conv_truncate_tokens: int | None = _DEFAULT_TRUNCATE_TOKENS,
        seed: int | None = None,
        external_answerer: Any | None = None,
        ingestion_chunk_size: int | None = None,
        exclude_categories: list[int] | tuple[int, ...] | set[int] | None = None,
        **_kwargs,
    ):
        self.task: dict[str, Any] = dict(task) if task is not None else {}
        self.max_steps = int(max_steps)
        self.reward_fn = reward_fn
        self.tool_map = tool_map or TOOL_MAP
        self.qa_sample_size = int(qa_sample_size)
        # Base seed for per-(conversation, resample_key) deterministic QA
        # sub-sampling. The resample_key travels in ``task["_rl_resample_key"]``
        # (injected by the RL trainer seam per training step); combined with
        # conversation_id + this base seed it makes the n GRPO siblings of one
        # prompt draw the SAME subset while different steps/epochs draw fresh ones.
        self.qa_sample_seed = int(qa_sample_seed)
        # Optional validation-QA cap (0 = full pool, the default protocol).
        # When positive, validation rollouts score a FIXED seeded subset per
        # conversation instead of every QA — same subset every val round, every
        # checkpoint, every run (seed has no step/epoch component), so the val
        # curve stays comparable while costing val_qa_sample_size/len(all_qa)
        # of the answerer+judge budget. Levels are NOT comparable with
        # full-pool runs — treat flipping this as an eval-protocol change.
        self.val_qa_sample_size = int(val_qa_sample_size)
        self.mem0_config = mem0_config
        self.mem0_service = mem0_service
        self.conv_truncate_tokens = (
            int(conv_truncate_tokens) if conv_truncate_tokens is not None else None
        )
        self._rng = random.Random(seed)
        # External-answerer mode: when set, the query event hands a frozen LLM
        # the retrieved memories to synthesize the answer. None = self-answer
        # mode where the agent itself calls answer_query.
        self.external_answerer = external_answerer
        # Mem0-aligned filter: drop adversarial (cat=5) by default; those QAs
        # are unscorable, just as in the official mem0 LoCoMo benchmark.
        # Pass [] to disable filtering and keep all QAs.
        if exclude_categories is None:
            self.exclude_categories: frozenset[int] = frozenset({5})
        else:
            self.exclude_categories = frozenset(int(c) for c in exclude_categories)
        # Chunked ingestion. None / <=0 / very large = one ingest event per
        # session. Otherwise split each session's user/assistant turns into
        # chunks of this many turns. Chunks never cross session dates because
        # write tools inject that date into mem0 metadata.
        self.ingestion_chunk_size: int | None = (
            None
            if ingestion_chunk_size is None
            or int(ingestion_chunk_size) <= 0
            or int(ingestion_chunk_size) >= _CHUNK_SIZE_SENTINEL_MAX
            else int(ingestion_chunk_size)
        )

        # Episode state populated by the subclass reset(). Initialized here so the
        # shared helpers (_finish / _current_chunk_metadata / _maybe_truncate_
        # after_action) are safe to call on a freshly constructed instance.
        self.run_id: str | None = None
        self.step_count: int = 0
        self.qa_index: int = 0
        self.qa_answers: list[str] = []
        self.sampled_qa: list[dict] = []
        # Per-question retrieval cache. memory_search results are appended here
        # (dedup by id) via _cache_retrieved and dumped to the answerer.
        self._retrieved_memories: list[dict] = []
        # Chunked ingestion state (filled by _build_chunks in the subclass reset).
        self._chunks: list[list[dict]] = []
        self._chunk_idx: int = 0
        self._total_chunks: int = 0

    # -------------------------------------------------------------- lifecycle

    def _maybe_truncate_after_action(self, result: tuple[dict, float, bool, dict]) -> tuple[dict, float, bool, dict]:
        obs, reward, done, info = result
        if done or self.step_count < self.max_steps:
            return result
        _, final_reward, _, final_info = self._finish(reason="max_steps", truncated=True)
        if isinstance(info, dict) and info.get("event"):
            final_info["last_event"] = info["event"]
        return obs, final_reward, True, final_info

    def close(self):
        self._on_episode_end()

    def __del__(self):
        try:
            self._on_episode_end()
        except Exception:
            pass

    # -------------------------------------------------------------- internals

    def _task_qa_pairs(self) -> list[dict]:
        qa_pairs = self.task.get("qa_pairs", [])
        if isinstance(qa_pairs, list) and qa_pairs:
            return qa_pairs
        question = str(self.task.get("query") or self.task.get("question") or "").strip()
        if not question:
            return []
        answer = self.task.get("answer", self.task.get("ground_truth", []))
        if isinstance(answer, list):
            answers = [str(a) for a in answer]
        elif answer in (None, ""):
            answers = []
        else:
            answers = [str(answer)]
        return [{
            "question": question,
            "answer": answers,
            "category": self.task.get("category", self.task.get("question_type", "query")),
            "reference_date": self.task.get("reference_date", self.task.get("question_date", "")),
        }]

    def _sample_qa(self, all_qa: list[dict]) -> list[dict]:
        if not all_qa:
            return []
        # mem0-aligned: drop QAs whose category is in exclude_categories before
        # sampling. By default {5} = adversarial. LongMemEval has no LoCoMo
        # category scheme, so the filter is a no-op there.
        if self.exclude_categories:
            filtered: list[dict] = []
            for qa in all_qa:
                cat = qa.get("category")
                try:
                    cat_int = int(cat) if cat is not None else 0
                except (TypeError, ValueError):
                    cat_int = 0
                if cat_int in self.exclude_categories:
                    continue
                filtered.append(qa)
            all_qa = filtered
            if not all_qa:
                return []
        if self.task.get("data_source") == "longmemeval":
            return list(all_qa)  # already 1-QA-per-record
        # Validation rollouts evaluate on the FULL (post cat-filter) QA pool: the
        # RL trainer seam (rl.resample_patch) stamps ``_rl_validate`` from
        # meta_info["validate"]. Sub-sampling the test set would make each
        # validation see a different 50-QA draw (keyed by global_steps), so the
        # val curve wouldn't be comparable across checkpoints. Full coverage keeps
        # it fixed. (Training rows never carry this flag → unchanged below.)
        # Exception: ``val_qa_sample_size > 0`` opts into a FIXED seeded subset
        # per conversation (key=-1, never a training global_step) — still the
        # same draw for every val round/checkpoint, just smaller, trading QA
        # coverage for validation wall-clock (each val QA costs one answerer +
        # one judge round-trip).
        if self.task.get("_rl_validate"):
            if 0 < self.val_qa_sample_size < len(all_qa):
                conv_id = str(self.task.get("conversation_id", ""))
                rng = random.Random(stable_seed(conv_id, -1, self.qa_sample_seed))
                return rng.sample(all_qa, self.val_qa_sample_size)
            return list(all_qa)
        if self.qa_sample_size <= 0 or len(all_qa) <= self.qa_sample_size:
            return list(all_qa)
        # Dynamic per-(conversation, resample_key) sub-sampling. When the RL
        # trainer seam injects ``_rl_resample_key`` (= global_steps), seed the
        # draw by (conversation_id, key, base_seed) so the n GRPO siblings of one
        # prompt — which share both the conversation and the key — sample the
        # SAME subset (comparability), while a different key (next step/epoch)
        # reshuffles into a fresh subset. Absent the key (eval / non-RL / no
        # seam) we fall back to the instance ``self._rng`` (fresh per env).
        key = self.task.get("_rl_resample_key")
        if key is not None:
            conv_id = str(self.task.get("conversation_id", ""))
            rng = random.Random(stable_seed(conv_id, int(key), self.qa_sample_seed))
            return rng.sample(all_qa, self.qa_sample_size)
        return self._rng.sample(all_qa, self.qa_sample_size)

    def _build_chunks(self, conv: list[dict]) -> list[list[dict]]:
        """Split conversation into ingestion chunks.

        chunk_size=None means one chunk per session.

        Chunks NEVER cross session boundaries (sessions have distinct dates, so
        mixing them would confuse mem0's time-aware retrieval). Within each
        session, user/assistant turns are batched into groups of ``chunk_size``;
        when ``chunk_size`` is None the whole session is one batch.
        """
        if not conv:
            return []

        k = self.ingestion_chunk_size
        chunks: list[list[dict]] = []
        session_turns: list[dict] = []
        current_session_id = None
        current_marker_sid: int | None = None
        current_marker_date = ""

        def flush_session():
            if not session_turns:
                return
            if k is None:
                chunks.append(list(session_turns))
                return
            for i in range(0, len(session_turns), k):
                chunks.append(session_turns[i : i + k])

        for turn in conv:
            role = turn.get("role")
            if role == "system":
                flush_session()
                session_turns.clear()
                marker_sid, marker_date = _session_marker_fields(str(turn.get("content", "")))
                current_session_id = marker_sid
                current_marker_sid = marker_sid
                current_marker_date = marker_date
                continue
            sid = turn.get("session_id")
            if sid is None:
                sid = current_session_id
            if sid is None:
                sid = str(turn.get("date", "")).strip() or None
            if sid != current_session_id and session_turns:
                # session_id boundary without an intervening system marker; flush.
                flush_session()
                session_turns.clear()
                current_marker_sid = None
                current_marker_date = ""
            current_session_id = sid
            enriched = dict(turn)
            if (
                current_marker_date
                and not enriched.get("date")
                and (current_marker_sid is None or enriched.get("session_id") == current_marker_sid)
            ):
                enriched["date"] = current_marker_date
            if current_marker_sid is not None and enriched.get("session_id") is None:
                enriched["session_id"] = current_marker_sid
            session_turns.append(enriched)
        flush_session()

        return chunks if chunks else [list(conv)]

    def _current_chunk_metadata(self) -> dict[str, Any]:
        """Return mem0 metadata for writes in the current ingest chunk.

        Always carries chunk provenance (``chunk_idx`` + ``chunk_lineage``) when the
        chunk is in range — that is independent of the session date, so a chunk with
        an unparseable/ambiguous date still records WHICH ingest chunk wrote the
        memory. The date fields (``session_date``/``created_at``/``updated_at``) are
        only added when a single parseable session date exists; otherwise they are
        omitted and the memory carries chunk provenance alone. Empty only when the
        chunk index is out of range.

        Why the date/chunk decoupling: ``chunk_idx`` provenance is what lets a
        downstream "answer-wrong → localize query vs ingest" pass re-find memories
        by their owning chunk. Tying it to date parseability would silently drop it
        for chunks whose date failed to parse, producing memories that can never be
        re-found by evidence (the provenance hole).
        """
        if not (0 <= self._chunk_idx < len(self._chunks)):
            return {}
        chunk = self._chunks[self._chunk_idx]
        session_ids = {
            t.get("session_id")
            for t in chunk
            if isinstance(t, dict) and t.get("role") != "system" and t.get("session_id") is not None
        }
        raw_dates = {
            str(t.get("date", "")).strip()
            for t in chunk
            if isinstance(t, dict) and t.get("role") != "system" and str(t.get("date", "")).strip()
        }
        if not raw_dates:
            for t in chunk:
                if not isinstance(t, dict) or t.get("role") != "system":
                    continue
                marker_sid, marker_date = _session_marker_fields(str(t.get("content", "")))
                if marker_sid is not None:
                    session_ids.add(marker_sid)
                if marker_date:
                    raw_dates.add(marker_date)
        # Provenance is always stamped when the chunk is in range. It lets
        # downstream credit attribution map a memory back to the ingest event that
        # wrote/edited it. Hidden metadata — not model-visible, not part of
        # spec_hash. ``chunk_lineage`` is the accumulated set of chunks this memory
        # has passed through (create = [this chunk]; update = union with existing).
        metadata: dict[str, Any] = {
            "chunk_idx": self._chunk_idx,
            "chunk_lineage": [self._chunk_idx],
        }
        if len(raw_dates) == 1:
            session_date = next(iter(raw_dates))
            iso = _utc_iso_from_session_date(session_date)
            if iso:
                metadata["session_date"] = session_date
                metadata["created_at"] = iso
                metadata["updated_at"] = iso
        if len(session_ids) == 1:
            metadata["session_id"] = next(iter(session_ids))
        return metadata

    @staticmethod
    def _first_tool(tool_calls: list[dict], name: str) -> dict | None:
        for tc in tool_calls:
            if MemoryEnv._tc_name(tc) == name:
                return tc
        return None

    @staticmethod
    def _tc_name(tc: dict) -> str:
        fn = tc.get("function") or {}
        return fn.get("name", "") or tc.get("name", "")

    @staticmethod
    def _tc_args(tc: dict):
        fn = tc.get("function") or {}
        return fn.get("arguments", tc.get("arguments", {}))

    def _cache_retrieved(self, output: Any) -> None:
        """Append memory_search results into the per-question
        retrieval cache, deduping by id. No-op when output isn't a list of
        memory dicts (e.g. a non-list error payload that slipped through)."""
        if isinstance(output, dict) and "results" in output:
            output = output["results"]
        if not isinstance(output, list):
            return
        seen = {m.get("id") for m in self._retrieved_memories if isinstance(m, dict)}
        for item in output:
            if not isinstance(item, dict):
                continue
            mid = item.get("id")
            if mid is not None and mid in seen:
                continue
            self._retrieved_memories.append(item)
            if mid is not None:
                seen.add(mid)

    def _extra_reward_info(self) -> dict:
        """Extra episode-end signals to merge into the reward_fn ``info`` dict.

        Base returns nothing. Subclasses (e.g. AgenticMemoryEnv) override to
        surface scalars the reward fn needs for heuristic shaping, without the
        base path having to know about agentic-specific state.
        """
        return {}


    def _finish(self, reason: str, truncated: bool = False) -> tuple[dict, float, bool, dict]:
        reward = 0.0
        metadata: dict[str, Any] = {}
        is_correct = None
        # Capture run_id BEFORE _on_episode_end() nulls it, so the terminal step
        # can surface it for a post-rollout retrieval pass (run_eval --mem0-aligned-pass).
        rid = self.run_id
        if self.reward_fn is not None:
            try:
                reward_kwargs = {
                    "task_info": {**self.task, "qa_pairs": self.sampled_qa},
                    "action": list(self.qa_answers),
                }
                if _reward_fn_accepts_info(self.reward_fn):
                    reward_kwargs["info"] = {"truncated": truncated, "reason": reason}
                    # Agentic env captures per-QA retrieval evidence (parallel to
                    # qa_answers). Pass it through so the reward fn can echo it into
                    # metadata for build_eval_records. Structured env lacks these
                    # attrs → None, and the reward fn treats that as "no evidence".
                    qa_evidence = getattr(self, "_qa_evidence", None)
                    if qa_evidence is not None:
                        reward_kwargs["info"]["qa_retrieved_memories"] = list(qa_evidence)
                        reward_kwargs["info"]["qa_search_queries"] = list(
                            getattr(self, "_qa_search_queries", []) or []
                        )
                        reward_kwargs["info"]["qa_search_top_k"] = list(
                            getattr(self, "_qa_search_top_k", []) or []
                        )
                        # Write-side credit provenance: which ingest chunk(s) own
                        # each QA's evidence turns (parallel to qa_pairs). Lets the
                        # reward fn / credit strategy route write-side signal to the
                        # owning ingest event. Built once at reset off sampled_qa.
                        reward_kwargs["info"]["qa_evidence_chunks"] = list(
                            getattr(self, "_qa_evidence_chunks", []) or []
                        )
                        # Retrieval-side credit provenance (B2 / Phase B R probe),
                        # parallel to qa_answers: the ingest chunk(s) each QA's
                        # retrieval set surfaced, recovered by joining retrieved
                        # memory ids → write-time chunk_idx in the live store at
                        # query time. Absent on the structured/self-answer path →
                        # reward fn defaults to empty lists.
                        qa_retrieved_chunks = getattr(self, "_qa_retrieved_chunks", None)
                        if qa_retrieved_chunks is not None:
                            reward_kwargs["info"]["qa_retrieved_chunks"] = list(
                                qa_retrieved_chunks
                            )
                        # Reward-side graded-judge outcome A(q), parallel to
                        # qa_answers / sampled_qa. None entries where no judge ran
                        # (no judge wired, or excluded category). Absent on the
                        # structured/self-answer path → reward fn defaults to None.
                        qa_A = getattr(self, "_qa_A", None)
                        if qa_A is not None:
                            reward_kwargs["info"]["qa_A"] = list(qa_A)
                        # Answer-wrong localization: for a QA the judge marked
                        # WRONG (A=0) AND whose evidence resolves to ingest chunks,
                        # the re-answer verdict over the evidence-indexed memories.
                        # 1.0 = the memory was written enough that re-answering over
                        # the gold-evidence memory set got it right (⇒ fault is on
                        # the retrieval side); 0.0 = re-answering still failed
                        # (⇒ fault is on the write side). None = not measured (no
                        # judge, excluded category, no gold, or the switch OFF).
                        # Absent on the structured/self-answer path → [].
                        qa_reanswer = getattr(self, "_qa_reanswer", None)
                        if qa_reanswer is not None:
                            reward_kwargs["info"]["qa_reanswer"] = list(qa_reanswer)
                        # Strict-W write-fidelity outcome W(q) (Phase D / B3),
                        # parallel to qa_answers / sampled_qa. None entries where
                        # the probe didn't run (no probe wired, excluded category,
                        # no gold, or a fail-soft). Absent on the structured/
                        # self-answer path → reward fn defaults to None-fill.
                        qa_W = getattr(self, "_qa_W", None)
                        if qa_W is not None:
                            reward_kwargs["info"]["qa_W"] = list(qa_W)
                    # Subclass hook for extra reward signals (e.g. agentic write
                    # counts for heuristic shaping). Base returns {} -> structured
                    # path unaffected.
                    reward_kwargs["info"].update(self._extra_reward_info())
                rew_out = self.reward_fn(**reward_kwargs)
                reward = float(getattr(rew_out, "reward", 0.0) or 0.0)
                metadata = dict(getattr(rew_out, "metadata", {}) or {})
                is_correct = getattr(rew_out, "is_correct", None)
                # Emitted on BOTH branches (0.0 here, 1.0 below) so the batch
                # mean of the flattened scalar is the per-batch reward-crash
                # rate; episodes without a reward_fn omit the key and drop from
                # the mean. Without this, a dead answerer/judge endpoint logs as
                # ordinary reward=0 episodes — silent reward collapse
                # indistinguishable from a bad policy (SwanLab gap-audit).
                metadata["reward_error_flag"] = 0.0
            except Exception as e:  # noqa: BLE001
                # Ray forwards stdout, while the string metadata is not surfaced
                # in console metrics. Print the traceback so reward collapse is
                # diagnosable on-box without changing the fail-soft contract.
                import traceback
                print(
                    f"[reward_error] {type(e).__name__}: {e}\n{traceback.format_exc()}",
                    flush=True,
                )
                metadata = {
                    "reward_error": f"{type(e).__name__}: {e}",
                    "reward_error_flag": 1.0,
                }

        # Surface run_id on the terminal step so a post-rollout retrieval pass
        # (run_eval --mem0-aligned-pass) can re-search this episode's store. It's
        # a str, so it won't be flattened into the scalar-metric spread below.
        if rid is not None:
            metadata["run_id"] = rid

        # CRITICAL: cleanup before returning. Otherwise Mem0 instances leak across
        # rollouts and SQLite history dbs accumulate. When the factory is in defer
        # mode (mem0-aligned pass), this is a no-op until Mem0Factory.cleanup_all().
        self._on_episode_end()
        # Single exit chokepoint for both envs (agentic _finish calls super()._finish),
        # so one task_done here covers every finish reason. No-op unless run_eval armed
        # the tracker. rid was captured above before _on_episode_end nulled run_id.
        progress.task_done(rid)

        info = {
            "metadata": metadata,
            "truncated": truncated,
            "reason": reason,
            "is_correct": is_correct,
            "run_id": rid,
            "num_answered": len(self.qa_answers),
            "num_questions": len(self.sampled_qa),
            # Surface scalar reward metadata at top level: rllm's metric aggregator
            # only flattens int/float keys at the first nesting level
            # (tinker_metrics_utils.py:260-271), so nested metadata wouldn't reach wandb.
            **{k: v for k, v in metadata.items() if isinstance(v, (int, float))},
        }
        return {}, reward, True, info

    def _on_episode_end(self):
        rid = self.run_id
        self.run_id = None
        if rid is None:
            return
        try:
            Mem0Factory.cleanup(rid)
        except Exception:
            pass

    @staticmethod
    def is_multithread_safe() -> bool:
        # Mem0Factory per-run_id instance + cleanup guarantees thread safety.
        return True
