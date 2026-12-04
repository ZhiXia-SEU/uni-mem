"""Project a ``BuiltHarness`` into ``PhasedMemoryAgentWorkflow`` kwargs.

Thin wrapper over ``build_workflow_args`` (reused verbatim for the base kwargs)
that additionally:
- injects ``env_class=PhasedAgenticMemoryEnv`` (the base ``build_workflow_args``
  does not forward ``env_class``, so the workflow would otherwise build the base
  env);
- injects ``report_agentic_query`` into ``env_args`` so the env sees it at
  ``from_dict`` time;
- passes the phased workflow constructor kwargs (phase schedule + pool config).

Kept out of ``build_args.py`` so the existing (frozen) build path is untouched.
"""
from __future__ import annotations

from typing import Any

from .build_args import build_workflow_args


def build_phased_workflow_args(
    built,
    *,
    mem0_config: dict | None,
    max_steps: int,
    report_agentic_query: bool = False,
    alt_ingest_steps: int = 1,
    alt_query_steps: int = 1,
    pool_run_id_prefix: str = "pool",
    gen_kwargs: dict | None = None,
    max_consecutive_length: int = 3,
    commit_mode: str = "per_event_judge",
    reanswer_localize: bool = False,
    query_reanswer_gate: bool = False,
    reanswer_include_superseded: bool = False,
    superseded_keep_n: int = 2,
    env_class: Any | None = None,
    truncation_probe_config: dict | None = None,
) -> dict:
    """Return the kwargs dict the phased workflow pool splats into each instance.

    Reuses ``build_workflow_args`` for the base kwargs (system_prompt / tools_schema
    / env_args / max_steps / commit_mode / probe), then layers on the phased knobs.
    """
    from ..environments.phased_memory_env import PhasedAgenticMemoryEnv

    out = build_workflow_args(
        built,
        mem0_config=mem0_config,
        max_steps=max_steps,
        gen_kwargs=gen_kwargs,
        max_consecutive_length=max_consecutive_length,
        commit_mode=commit_mode,
        reanswer_localize=reanswer_localize,
        query_reanswer_gate=query_reanswer_gate,
        reanswer_include_superseded=reanswer_include_superseded,
        superseded_keep_n=superseded_keep_n,
        truncation_probe_config=truncation_probe_config,
    )
    # Env sees the phased scalar at from_dict time.
    out["env_args"] = {
        **out["env_args"],
        "report_agentic_query": bool(report_agentic_query),
    }
    # Workflow env class. Defaults to the stock phased env; the evindex driver
    # passes ``env_class=PhasedEvIndexEnv`` to swap ingest scoring. Keeping the
    # default here preserves the stock path byte-identical.
    out["env_class"] = env_class or PhasedAgenticMemoryEnv
    out["report_agentic_query"] = bool(report_agentic_query)
    out["alt_ingest_steps"] = int(alt_ingest_steps)
    out["alt_query_steps"] = int(alt_query_steps)
    out["pool_run_id_prefix"] = str(pool_run_id_prefix)
    return out
