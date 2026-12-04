"""Contract tests for the agentic memory-manager prompts."""
from __future__ import annotations

import re

from uni_mem.prompts.agentic_memory_agent import (
    AGENTIC_FEWSHOT_EXAMPLES,
    AGENTIC_INGEST_EVENT_PROMPT,
    AGENTIC_MEMORY_SYSTEM_PROMPT,
    AGENTIC_QUERY_EVENT_PROMPT,
)


def test_agentic_system_prompt_is_markdown_contract_with_write_gate():
    prompt = AGENTIC_MEMORY_SYSTEM_PROMPT

    assert "# Role" in prompt
    assert "# Memory Write Gate" in prompt
    assert "# Tool Contract" in prompt
    assert "create_memory, update_memory, and delete_memory require previously observed" in prompt
    assert "in an earlier assistant" in prompt
    assert "same assistant response is not yet observed" in prompt
    assert "If you have not observed relevant retrieval evidence, do not write" in prompt
    assert "Retrieve and observe enough relevant memories before answering" in prompt
    assert "finish_event must be the only tool call" in prompt
    assert "Do not bundle" in prompt
    assert "memory_get_all" not in prompt


def test_agentic_ingest_event_prompt_has_conditional_write_protocol():
    prompt = AGENTIC_INGEST_EVENT_PROMPT.format(
        convo="Alice: I prefer jasmine tea.",
        search_limit=10,
    )
    compact = " ".join(prompt.split())

    assert "EVENT TYPE: ingest" in prompt
    assert "DEFAULT MEMORY_SEARCH LIMIT: 10" in prompt
    assert "Decide whether these messages change long-term memory" in prompt
    assert "Follow the system-level memory write gate" in compact
    assert "call finish_event alone" in prompt
    assert "first decide whether durable memory work is needed" in compact
    assert "If no write is needed, call finish_event alone" in compact
    assert "If you choose to create, update, or delete memory" in compact
    assert "first call memory_search" in compact
    assert "After observing retrieval evidence" in compact
    assert "After observing the last tool result" in compact
    assert "Workflow:" not in prompt
    assert "1." not in prompt


def test_agentic_query_event_prompt_is_event_goal_not_fixed_steps():
    prompt = AGENTIC_QUERY_EVENT_PROMPT.format(
        question="What does Alice prefer?",
        reference_date="2024-01-01",
        search_limit=20,
    )
    compact = " ".join(prompt.split())

    assert "EVENT TYPE: query" in prompt
    assert "DEFAULT MEMORY_SEARCH LIMIT: 20" in prompt
    assert "answer the current question from remembered evidence" in compact
    assert "submit the final answer with answer_query when it is ready" in compact
    assert "retrieve useful evidence and call finish_event alone" in compact
    assert "For list or multi-entity questions" in compact
    assert "limit such as 20" in compact
    assert "Do not claim there are no other items" in compact
    assert "Workflow:" not in prompt
    assert "finish_event alone in the next response" not in compact


def test_fewshot_examples_not_baked_into_shared_system_prompt():
    """Sentinel: the eval-only few-shot block must never leak into the shared
    system-prompt constant, which SFT imports. If it did, editing the examples
    would silently drift the training distribution."""
    shared = AGENTIC_MEMORY_SYSTEM_PROMPT
    assert "# Examples" not in shared
    assert "## Example 1" not in shared
    assert "aerial yoga" not in shared
    assert "kickboxing" not in shared


def test_fewshot_examples_cover_the_targeted_failure_modes():
    fewshot = AGENTIC_FEWSHOT_EXAMPLES

    # Both worked examples are present.
    assert "## Example 1" in fewshot
    assert "## Example 2" in fewshot
    assert "aerial yoga" in fewshot
    assert "kickboxing" in fewshot

    compact = " ".join(fewshot.split())
    # 1. distill, not copy: shows a BAD copy vs a GOOD distilled memory.
    assert "BAD" in fewshot and "GOOD" in fewshot
    # 2. drop pleasantries / questions.
    assert "finish_event alone" in compact
    # 3. a single search returns full memory text; no separate per-memory fetch.
    assert "single search" in compact and "memory_get" not in fewshot
    # 4. no fabrication / no folding a question into a memory.
    assert "fabrication" in fewshot


def test_fewshot_examples_use_tool_call_wire_format():
    # Every tool call uses the <tool_call>{...}</tool_call> wire format.
    blocks = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", AGENTIC_FEWSHOT_EXAMPLES, re.DOTALL)
    assert len(blocks) >= 4
    for body in blocks:
        assert '"name"' in body
        assert '"arguments"' in body
        # finish_event is never bundled with another tool in the same call:
        # a block naming finish_event must contain exactly one "name" key.
        if "finish_event" in body:
            assert body.count('"name"') == 1
