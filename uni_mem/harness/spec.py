"""Versioned harness spec + built artifact dataclasses.

A *harness* is the versioned, parquet-affecting surface of the agent: the system
prompt, the four event-prompt templates, the policy tool selection + schema
defaults, the env behavior knobs, and the reward shaping defaults. This module
holds the data shapes only; ``builder.py`` projects a spec into a concrete
``BuiltHarness`` for a consuming mode (eval / sft / rl), and ``manifest.py``
hashes the parquet-affecting subset.

Mechanism (shared, NOT versioned) lives elsewhere: the AgenticMemoryEnv engine,
the Tool base class + mem0 plumbing, ``memory_reward_fn`` itself. Only the spec
fields below are versioned — fork = copy a ``versions/<v>/`` folder.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

# Required ``{placeholder}`` fields per event template (E3 validation, and a
# living record of the wire contract each template must honor).
_REQUIRED_PLACEHOLDERS: dict[str, tuple[str, ...]] = {
    "ingest_off": ("{search_limit}", "{convo}"),
    "ingest_window": ("{search_limit}", "{recent}", "{convo}"),
    "ingest_tool": ("{search_limit}", "{convo}"),
    "query": ("{reference_date}", "{search_limit}", "{question}"),
}

_VALID_RECENT_DIALOGUE_MODES = frozenset({"off", "window", "tool"})
_VALID_SEARCH_LIMIT_MODES = frozenset({"floor", "cap_only"})


@dataclass(frozen=True)
class EventPromptBundle:
    """The four agentic event-prompt templates a spec carries.

    ``ingest_off`` is the default ("off" recent-dialogue mode); ``ingest_window``
    pre-injects a read-only window of preceding same-session turns (expects an
    extra ``{recent}`` field); ``ingest_tool`` exposes read_recent_dialogue on
    demand instead; ``query`` is the per-question event frame.
    """

    ingest_off: str
    ingest_window: str
    ingest_tool: str
    query: str


@dataclass(frozen=True)
class HarnessSpec:
    """Immutable, named harness version.

    ``policy_tools_factory`` is the agentic tool factory with signature
    ``(*, memory_search_default_limit, include_answer_query,
    include_read_recent_dialogue) -> dict[str, type[Tool]]``. ``env_params`` /
    ``reward_defaults`` are the spec-owned defaults (keys enumerated in the v1
    ``params.py``); runtime-only knobs the spec has no opinion on (``max_steps``,
    ``qa_sample_size``) are supplied by the caller, not stored here.
    """

    name: str
    forked_from: str | None
    env_name: str
    system_prompt: str
    event_prompts: EventPromptBundle
    policy_tools_factory: Callable[..., dict[str, type]]
    env_params: dict[str, Any]
    reward_defaults: dict[str, Any]
    # Optional answerer-projected prompt variants. Used ONLY when
    # ``include_answer_query`` is False (external-answerer eval/rl): the builder
    # swaps these in so the policy is never told about answer_query while the
    # tool schema excludes it. ``None`` → fall back to the base text, so versions
    # that don't set these are byte-unchanged. NOT hashed — spec_hash always
    # digests the canonical base prompts (mirroring the canonical, answer_query-
    # included tool-schema hash), so adding/editing an external variant never
    # invalidates a parquet. Must be set together (validate() enforces).
    system_prompt_external: str | None = None
    event_prompts_external: EventPromptBundle | None = None

    def validate(self) -> None:
        """Structural self-check, run by ``registry.register`` so a fork typo
        surfaces at import time rather than mid-rollout (E3).

        Rules: search_limit ≤ query_limit ≤ max_limit; each event template
        carries its required placeholders; ``recent_dialogue_mode`` is valid; the
        produced policy tool names are a subset of the full ``TOOL_MAP`` and
        ``recent_dialogue_mode == "tool"`` iff the policy set includes
        ``read_recent_dialogue``.
        """
        p = self.env_params
        sl = int(p["agentic_search_limit"])
        ql = int(p["agentic_query_search_limit"])
        ml = int(p["agentic_search_max_limit"])
        if not (sl <= ql <= ml):
            raise ValueError(
                f"harness {self.name!r}: expected agentic_search_limit ≤ "
                f"agentic_query_search_limit ≤ agentic_search_max_limit, got "
                f"{sl} / {ql} / {ml}"
            )

        bundle = self.event_prompts
        for field, required in _REQUIRED_PLACEHOLDERS.items():
            template = getattr(bundle, field)
            missing = [ph for ph in required if ph not in template]
            if missing:
                raise ValueError(
                    f"harness {self.name!r}: event prompt {field!r} missing "
                    f"required placeholder(s) {missing}"
                )

        mode = p["recent_dialogue_mode"]
        if mode not in _VALID_RECENT_DIALOGUE_MODES:
            raise ValueError(
                f"harness {self.name!r}: recent_dialogue_mode={mode!r} not in "
                f"{sorted(_VALID_RECENT_DIALOGUE_MODES)}"
            )

        # Optional newer knobs (absent from older versions' params → env-level
        # legacy defaults apply: floor semantics, unlimited searches).
        slm = p.get("search_limit_mode", "floor")
        if slm not in _VALID_SEARCH_LIMIT_MODES:
            raise ValueError(
                f"harness {self.name!r}: search_limit_mode={slm!r} not in "
                f"{sorted(_VALID_SEARCH_LIMIT_MODES)}"
            )
        mspe = int(p.get("max_searches_per_event", 0))
        if mspe < 0:
            raise ValueError(
                f"harness {self.name!r}: max_searches_per_event must be >= 0 "
                f"(0 = unlimited), got {mspe}"
            )

        # Subset check must CALL the factory. include_answer_query=True yields the
        # superset of policy tools (strongest ⊆ check); the read_recent_dialogue
        # toggle must mirror the mode so the iff below is meaningful.
        from ..tools.memory_tools import TOOL_MAP  # lazy: keep spec import-light

        tool_names = set(
            self.policy_tools_factory(
                memory_search_default_limit=sl,
                include_answer_query=True,
                include_read_recent_dialogue=(mode == "tool"),
            )
        )
        extra = tool_names - set(TOOL_MAP)
        if extra:
            raise ValueError(
                f"harness {self.name!r}: policy tools {sorted(extra)} not in TOOL_MAP"
            )
        has_rrd = "read_recent_dialogue" in tool_names
        if (mode == "tool") != has_rrd:
            raise ValueError(
                f"harness {self.name!r}: recent_dialogue_mode={mode!r} must agree "
                f"with read_recent_dialogue presence (present={has_rrd})"
            )

        # search_render must name a registered renderer (its impl lives shared in
        # tools.memory_tools; the name is what goes into spec_hash).
        from ..tools.memory_tools import SEARCH_RENDERERS  # lazy: import-light

        sr = p.get("search_render", "compact")
        if sr not in SEARCH_RENDERERS:
            raise ValueError(
                f"harness {self.name!r}: search_render={sr!r} not in "
                f"{sorted(SEARCH_RENDERERS)}"
            )

        # External-answerer prompt variants (optional). Must be set together; the
        # external event bundle must satisfy the same placeholder contract; and
        # neither variant may mention answer_query (the whole point is that the
        # external-answerer policy never sees a tool it cannot call).
        sp_ext = self.system_prompt_external
        ep_ext = self.event_prompts_external
        if (sp_ext is None) != (ep_ext is None):
            raise ValueError(
                f"harness {self.name!r}: system_prompt_external and "
                f"event_prompts_external must be set together (got "
                f"{'sp' if sp_ext else 'no sp'} / {'ep' if ep_ext else 'no ep'})"
            )
        if sp_ext is not None:
            for field, required in _REQUIRED_PLACEHOLDERS.items():
                template = getattr(ep_ext, field)
                missing = [ph for ph in required if ph not in template]
                if missing:
                    raise ValueError(
                        f"harness {self.name!r}: external event prompt {field!r} "
                        f"missing required placeholder(s) {missing}"
                    )
            leak_sources = [("system_prompt_external", sp_ext)] + [
                (f"event_prompts_external.{f}", getattr(ep_ext, f))
                for f in ("ingest_off", "ingest_window", "ingest_tool", "query")
            ]
            leaked = [name for name, text in leak_sources if "answer_query" in text]
            if leaked:
                raise ValueError(
                    f"harness {self.name!r}: external prompt variant(s) {leaked} "
                    f"mention 'answer_query', which is unavailable in external-"
                    f"answerer mode — strip it so the policy is never told about it"
                )


@dataclass
class BuiltHarness:
    """Concrete projection of a spec for one consuming mode.

    ``agent_args`` is the 3-key dict rllm's agent expects (entry-specific extras
    like eval's ``truncation_probe`` are added by the entry, not the builder).
    ``_hash_fields`` is the realized, answerer-independent hash input captured by
    the builder; ``manifest()`` digests it. ``_bake_params`` records the
    non-hash knobs (reward weights, runtime guards, include_answer_query).
    """

    version: str
    agent_args: dict[str, Any]
    env_args: dict[str, Any]
    tools_schema: list[dict]
    env_class: type
    _hash_fields: dict[str, Any]
    _bake_params: dict[str, Any]

    def manifest(self) -> dict:
        from .manifest import compute_spec_hash_from_fields

        return {
            "version": self.version,
            "spec_hash": compute_spec_hash_from_fields(self._hash_fields),
            "bake_params": dict(self._bake_params),
        }
