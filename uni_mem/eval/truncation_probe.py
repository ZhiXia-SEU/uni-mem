"""Live PROMPT_TRUNCATION probe.

Why this exists
---------------
``rllm``'s ``AgentExecutionEngine`` (vendor, not ours) decides a trajectory is
``PROMPT_TRUNCATION`` at the TOP of each step: it renders ``agent.chat_completions``
into a prompt string and, if the token count exceeds ``max_prompt_length``, it
``break``s the whole trajectory (agent_execution_engine.py:238-242). The only
trace it leaves is a single ``Trajectory N completed due to: PROMPT_TRUNCATION``
line — no message contents — and the regular ``--dump-trajectories`` artifact is
written only AFTER ``execute_tasks`` finishes the entire split.

So when an event blows the prompt budget you cannot see what was inside it until
the whole run is over. This probe closes that gap.

How it works
------------
The exact message list the engine measures is ``MemoryAgent.messages`` AFTER
``update_from_env`` has appended the env observation and trimmed to the current
event round. ``MemoryAgent`` calls :meth:`check_and_dump` at the end of that
method with the SAME tokenizer + chat parser the engine uses, recomputes the
prompt length, and — when it is over the threshold — records the offending
event. This fires one step BEFORE the engine's own check, so it is faithful to
what the engine is about to reject.

Output layout (two tiers, so the RATE signal survives even if full dumps are
capped)::

    <output-dir>/truncations/<phase>/summary/<pid>.jsonl   # 1 line per truncation, UNCAPPED
    <output-dir>/truncations/<phase>/step_<NNNN>/<slug>__<event_type>__<seq>.json  # full messages, CAPPED

``phase`` is ``train`` / ``val`` (RL) — bucketed separately so a val truncation
never pollutes the training-step rate curve. ``step_<NNNN>`` is the trainer's
``global_step`` (train rows carry the resample key; val rows carry the stamped
validation step). Rows with no step key land in ``step_unkeyed`` (eval / non-RL).
The per-step full-dump cap (``per_step_dump_cap``) bounds disk when a single step
truncates hundreds of episodes; the summary jsonl stays complete regardless, so
``cat truncations/train/summary/*.jsonl | jq .global_step | sort | uniq -c``
always gives the true per-step count.

The probe is opt-in: eval wires it in ``run_eval._build_workflow_engine``; RL training
wires it in ``train_memory_agent`` only when ``RL4MEM_DUMP_TRUNCATIONS`` is set
(it doubles prompt tokenization per step, so it is off by default).
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class TruncationProbe:
    """Detects + records an over-budget event prompt the moment it is built.

    One instance is shared across all parallel ``MemoryAgent``s in a process (the
    engine builds ``n_parallel_agents`` agents from the same ``agent_args``, and
    RL rollout actors likewise share one per worker), so per-step cap counters and
    file writes are guarded by a lock. Filenames are disambiguated by a monotonic
    counter rather than wall-clock time (concurrent events can collide on a
    timestamp). Summary lines go to a per-PID jsonl so parallel processes never
    contend for the same file.
    """

    def __init__(
        self,
        output_dir: str | Path,
        max_prompt_length: int,
        tokenizer: Any,
        chat_parser: Any,
        per_step_dump_cap: int = 20,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.max_prompt_length = int(max_prompt_length)
        self.tokenizer = tokenizer
        self.chat_parser = chat_parser
        self.per_step_dump_cap = int(per_step_dump_cap)
        self._lock = threading.Lock()
        self._seq = 0
        # (phase, global_step) -> full-dump count written so far this bucket.
        self._bucket_counts: dict[tuple[str, int], int] = {}

    # -- token measurement, mirroring agent_execution_engine.py:238-239 --------

    def _prompt_token_len(self, messages: list[dict]) -> int:
        """Token length of ``messages`` rendered as a generation prompt.

        Replicates the engine's measurement exactly: ``chat_parser.parse(...,
        add_generation_prompt=True, is_first_msg=True)`` then
        ``tokenizer.encode(..., add_special_tokens=False)``. Any failure here
        must never break the rollout, so we fall back to a length of 0 (= "do not
        flag"), logging once at debug.
        """
        try:
            prompt_str = self.chat_parser.parse(
                messages, add_generation_prompt=True, is_first_msg=True
            )
            return len(self.tokenizer.encode(prompt_str, add_special_tokens=False))
        except Exception as e:  # noqa: BLE001 — probe must not perturb the rollout
            logger.debug("TruncationProbe: prompt length measurement failed: %s", e)
            return 0

    # -- main entry ------------------------------------------------------------

    def check_and_dump(
        self,
        messages: list[dict],
        *,
        run_id: str | None,
        conversation_id: str | None,
        event_type: str | None,
        event: str | None,
        step_count: int | None,
        event_step_count: int | None,
        phase: str = "train",
        global_step: int = -1,
    ) -> int | None:
        """Measure ``messages``; if over budget, record it and return the length.

        Two-tier write: ALWAYS append a compact line to the phase's summary jsonl
        (uncapped rate signal); write the FULL message dump into the step bucket
        only while under ``per_step_dump_cap`` for this (phase, global_step). No
        per-call logging — the summary jsonl is the record, so this never adds to
        console noise.

        Returns the measured token length when over budget (whether or not a full
        dump was written — the summary line always is), else ``None`` (under
        budget or unmeasurable). Callers/tests use it to assert a truncation fired.
        """
        if not messages:
            return None
        token_len = self._prompt_token_len(messages)
        if token_len <= self.max_prompt_length:
            return None

        phase = str(phase or "train")
        global_step = int(global_step if global_step is not None else -1)
        step_slug = f"step_{global_step:04d}" if global_step >= 0 else "step_unkeyed"
        bucket = (phase, global_step)

        with self._lock:
            self._seq += 1
            seq = self._seq
            written = self._bucket_counts.get(bucket, 0)
            # cap <= 0 means unlimited (eval passes 0 to keep its prior behavior of
            # dumping every truncation; RL passes a positive per-step cap so a
            # single step's burst can't fill the disk).
            write_full = self.per_step_dump_cap <= 0 or written < self.per_step_dump_cap
            if write_full:
                self._bucket_counts[bucket] = written + 1

        record = {
            "phase": phase,
            "global_step": global_step,
            "run_id": run_id,
            "conversation_id": conversation_id,
            "event_type": event_type,
            "event": event,
            "step_count": step_count,
            "event_step_count": event_step_count,
            "prompt_token_len": token_len,
            "max_prompt_length": self.max_prompt_length,
            "over_by": token_len - self.max_prompt_length,
            "num_messages": len(messages),
        }

        # Tier 1: compact summary line (always, uncapped). Per-PID file so parallel
        # processes never contend; POSIX append of a small line is atomic.
        self._append_summary(phase, record)

        # Tier 2: full message dump (capped per step bucket).
        if write_full:
            slug = _safe_slug(run_id or conversation_id or "unknown")
            path = (
                self.output_dir / "truncations" / phase / step_slug
                / f"{slug}__{event_type or 'event'}__{seq:04d}.json"
            )
            payload = {
                "reason": "PROMPT_TRUNCATION (predicted)",
                **record,
                "messages": messages,
            }
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
                    encoding="utf-8",
                )
            except OSError as e:
                logger.warning("TruncationProbe: failed to write %s: %s", path, e)

        return token_len

    def _append_summary(self, phase: str, record: dict) -> None:
        """Append one compact JSON line to ``truncations/<phase>/summary/<pid>.jsonl``."""
        path = self.output_dir / "truncations" / phase / "summary" / f"{os.getpid()}.jsonl"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError as e:
            logger.warning("TruncationProbe: failed to append summary %s: %s", path, e)


def _safe_slug(s: str) -> str:
    """Filesystem-safe slug for run_id / conversation_id."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(s))[:80] or "unknown"
