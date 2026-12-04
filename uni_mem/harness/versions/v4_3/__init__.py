"""Assemble and self-register the v4_3 harness spec.

Fork of v4_1. It removes two explicit action-ranking constraints: the system
prompt sentence preferring create_memory over update_memory, and the uppercase
``ONLY`` in update_memory's top-level tool description. The v4_1 explicit
correction/supersession trigger, anti-detail guards, event prompts, params, and
bake params remain unchanged.

Expected ``harness diff v4_1 v4_3`` surface: system_prompt and
tools_schema[update_memory] only.
"""
from __future__ import annotations

from ...registry import register
from ...spec import HarnessSpec
from .params import ENV_PARAMS, REWARD_DEFAULTS
from .prompts import (
    EVENT_PROMPTS,
    EVENT_PROMPTS_EXTERNAL,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_EXTERNAL,
)
from .tools import policy_tools_factory

SPEC = HarnessSpec(
    name="v4_3",
    forked_from=None,  # root of this repo; lineage (v4_1) documented above
    env_name="agentic_memory_env",
    system_prompt=SYSTEM_PROMPT,
    event_prompts=EVENT_PROMPTS,
    policy_tools_factory=policy_tools_factory,
    env_params=ENV_PARAMS,
    reward_defaults=REWARD_DEFAULTS,
    system_prompt_external=SYSTEM_PROMPT_EXTERNAL,
    event_prompts_external=EVENT_PROMPTS_EXTERNAL,
)

register("v4_3", SPEC)
