"""Shared per-event output-token budget derivation.

The agentic env's ``max_event_output_tokens`` gate force-finishes an event once
its cumulative tool-output estimate crosses a budget, BEFORE the engine's
``max_prompt_length`` check would hard-break the whole trajectory (losing every
later QA in the conversation). This matters most on the RL path, where
``enforce_max_prompt_length=True`` turns an over-budget event into a
trajectory-level hard break.

The budget is DERIVED from ``max_prompt_length`` so it tracks the real context
window: leave a fixed reserve for everything OUTSIDE the current event's tool
outputs (system prompt + tool schemas, the event's own user prompt, one
assistant turn, plus slack), and let the rest be the tool-output budget. eval
and RL share this one derivation so the reserve can never drift between them.
"""
from __future__ import annotations

# Tokens reserved for everything OUTSIDE the current event's tool outputs when
# deriving the event budget from max_prompt_length. The env's output-token
# estimate only counts tool outputs, so the budget must leave room for this
# fixed overhead to guarantee the event ends before the engine's
# max_prompt_length check fires.
EVENT_OUTPUT_BUDGET_RESERVE_TOKENS = 8000

# Floor so a tiny prompt budget can't silently disable the guard by deriving a
# non-positive (== "off") value.
EVENT_OUTPUT_BUDGET_FLOOR_TOKENS = 2000


def derive_event_output_budget(requested: int, max_prompt_length: int) -> int:
    """Resolve the concrete per-event output-token budget passed to the env.

    ``requested`` is three-state:
      * ``-1`` (or any negative) → DERIVE ``max_prompt_length - reserve``,
        floored at ``EVENT_OUTPUT_BUDGET_FLOOR_TOKENS``;
      * ``0``  → disable the gate (verbatim);
      * positive → use verbatim.

    Pure function, locally testable — no argparse / OmegaConf dependency.
    """
    requested = int(requested)
    if requested >= 0:
        return requested
    return max(
        EVENT_OUTPUT_BUDGET_FLOOR_TOKENS,
        int(max_prompt_length) - EVENT_OUTPUT_BUDGET_RESERVE_TOKENS,
    )
