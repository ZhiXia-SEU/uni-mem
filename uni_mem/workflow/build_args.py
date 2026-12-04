"""Project a ``BuiltHarness`` into ``MemoryAgentWorkflow`` construction kwargs.

Lives in ``workflow/`` because it is workflow-facing plumbing shared by BOTH
drivers — the RL entry (``entry/train_memory_agent.py``) and the eval driver
(``eval/run_eval.py``); importing it from the entry made eval depend on the
training entry (wrong direction). Kept OUT of ``memory_workflow.py`` on purpose:
importing that module arms parser_fix / estimator registration, and both drivers
need this projection at plain import time, side-effect-free. The entry re-exports
``build_workflow_args`` for backward compatibility.
"""
from __future__ import annotations


def build_workflow_args(
    built,
    *,
    mem0_config: dict | None,
    max_steps: int,
    gen_kwargs: dict | None = None,
    max_consecutive_length: int = 3,
    commit_mode: str = "episode",
    reanswer_localize: bool = False,
    query_reanswer_gate: bool = False,
    reanswer_include_superseded: bool = False,
    superseded_keep_n: int = 2,
    truncation_probe_config: dict | None = None,
) -> dict:
    """Project a ``BuiltHarness`` into ``MemoryAgentWorkflow`` construction kwargs.

    The workflow pool splats these into every instance
    (``unified_workflow_engine.py:110-115``). ``env_args`` carries the live
    reward_fn / external_answerer / event_prompts / reward_judge instances and the
    scalar env knobs; the workflow builds its env from them via
    ``AgenticMemoryEnv.from_dict``. ``max_consecutive_length`` is the H4 knob: how
    many CONSECUTIVE length-cut model turns terminate the episode (old-stack
    alignment — a single cut continues, guarded by the env's invalid-action caps).
    ``commit_mode`` selects the credit tier (M11): "episode" (broadcast, default)
    or "per_event" (one named trajectory per env event → per-event GRPO groups).
    ``truncation_probe_config`` (L1) is the RL-side SCALAR probe config — a live
    probe holds a tokenizer/parser and can't pickle to Ray actors; the workflow
    lazy-builds per worker process.
    """
    env_args = dict(built.env_args)
    if mem0_config is not None:
        env_args["mem0_config"] = mem0_config
    out = {
        "system_prompt": built.agent_args["system_prompt"],
        "tools_schema": built.tools_schema,
        "env_args": env_args,
        "max_steps": int(max_steps),
        "gen_kwargs": dict(gen_kwargs or {}),
        "max_consecutive_length": int(max_consecutive_length),
        "commit_mode": str(commit_mode),
    }
    # Answer-wrong localization (OFF by default): env knob (computes the per-QA
    # re-answer verdict over the evidence-indexed memory set) + workflow knob
    # (folds that verdict into the per_event_judge ingest reward). Both default
    # False so turning it off leaves the existing reward byte-identical.
    if reanswer_localize:
        env_args["reanswer_localize"] = True
        out["reanswer_localize"] = True
    # Query-side re-answer gating (OFF by default, dual-stage evnext): env knob
    # (computes the same re-answer verdict) + workflow knob (gates the query-event
    # reward off it). Either flag ON makes the env compute the re-answer signal;
    # this one only changes the QUERY branch's resolution.
    if query_reanswer_gate:
        env_args["query_reanswer_gate"] = True
        out["query_reanswer_gate"] = True
    # Superseded-version recall (OFF by default): env-only knob. It changes which
    # memories the evidence-indexed recalls hand the answerer (re-answer +
    # PhasedEvIndexEnv ingest scoring); the workflow needs no counterpart. Keys are
    # added ONLY when enabled, so the default env_args stays byte-identical.
    if reanswer_include_superseded:
        env_args["reanswer_include_superseded"] = True
        env_args["superseded_keep_n"] = int(superseded_keep_n)
    if truncation_probe_config is not None:
        out["truncation_probe_config"] = dict(truncation_probe_config)
    return out
