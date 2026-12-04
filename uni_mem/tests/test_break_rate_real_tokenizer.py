"""Real-tokenizer break-rate audit (G1's load-bearing check) — SKIPPED locally.

The migration doc §7 G1 / R-6 require verifying the row-break rate with a REAL
Qwen3 tokenizer and REAL harness prompts (not synthetic ids): under message-level
rollout, does per-event trimming actually break token-prefix continuity at each
event boundary (→ one row per event), and does it survive a mid-conversation
assistant re-render (the thinking-strip footgun)?

The local ``.venv`` has no ``transformers``/``torch`` (only mem0), and the full
break computation additionally needs ``verl``+``tensordict`` for
``transform._process_trajectory``. So this test is written but SKIPPED here and
must be run on the A800 (P4/A2). Per the P0-P1 plan decision: shim-only locally,
tokenizer parity deferred to the box.

When run on the box it should:
  1. Build v2_2 harness prompts for a real multi-event LoCoMo conversation.
  2. Render each event's message window with the Qwen3 chat template.
  3. Tokenize and assert consecutive-event prompts are NOT prefix-extensions
     (break rate ~= 1.0 per event boundary), including one 2-round conversation
     whose middle assistant turn is re-rendered.
"""
from __future__ import annotations

import importlib.util

import pytest

_HAVE_TRANSFORMERS = importlib.util.find_spec("transformers") is not None

pytestmark = pytest.mark.skipif(
    not _HAVE_TRANSFORMERS,
    reason="real-tokenizer break-rate audit runs on A800 (no transformers/torch locally); see G1/R-6",
)


@pytest.mark.skip(reason="A800-only: needs Qwen3 tokenizer + verl transform; placeholder for P4/A2")
def test_event_boundary_break_rate_with_real_tokenizer():
    # Intentionally a placeholder. The real implementation lands with P4 when the
    # A800 env exists. Keeping the test id here documents the G1 obligation so it
    # can't be silently forgotten.
    raise NotImplementedError("implement on A800 during P4/A2")
