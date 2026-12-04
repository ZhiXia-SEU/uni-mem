"""v4_3 policy tools — v4_1 with ONLY removed from the update gate.

Only the uppercase ``ONLY`` is removed from update_memory's top-level
description. The explicit correction/supersession trigger, anti-detail/new-fact
guard, parameter schema, and every non-update schema remain byte-identical to
v4_1.

The build order is byte-significant: ``get_tools_schema`` iterates the map in
insertion order, that ordered list feeds both ``tools_schema`` and the manifest
hash. So this reproduces the legacy order exactly — memory_search (position 0,
swapped in place for the tuned-limit subclass) → create → update → delete →
answer_query (popped when excluded) → finish_event → read_recent_dialogue
(appended on demand).
"""
from __future__ import annotations

from typing import Any

from ....tools.memory_tools import (
    DEFAULT_MEMORY_SEARCH_LIMIT,
    AnswerQueryTool,
    CreateMemoryTool,
    DeleteMemoryTool,
    FinishEventTool,
    MemorySearchTool,
    ReadRecentDialogueTool,
    UpdateMemoryTool,
    make_memory_search_tool,
)

__all__ = ["policy_tools_factory"]


class CreateMemoryToolV4_3(CreateMemoryTool):
    """v4_3 create_memory: schema-identical to v4_1."""

    DESCRIPTION = (
        "Create one focused, self-contained memory in long-term memory: a single "
        "event, preference, decision, or relationship, preserving proper nouns, "
        "dates, and quantities verbatim. Prefer creating a new memory for each "
        "new fact the conversation states — do not skip one because it seems "
        "minor, and do not fold it into an existing memory. During agentic "
        "ingest, use this only after you have already observed memory_search or "
        "memory_get results for the related entity/topic. Use update_memory only "
        "when the current messages explicitly correct or supersede the same "
        "event, preference, or relationship described by a retrieved memory, "
        "making its stored claim wrong or stale."
    )

    def __init__(self, name: str = CreateMemoryTool.NAME, description: str = DESCRIPTION):
        super().__init__(name=name, description=description)

    @property
    def json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": (
                                "A focused, self-contained memory. Start with the "
                                "speaker's actual name, avoid pronouns, use "
                                "absolute dates anchored to the Observation Date "
                                "(resolve relative weekdays to their absolute "
                                "date), and keep proper nouns/quantities/"
                                "qualifiers verbatim. One focused unit — a single "
                                "event, preference, decision, or relationship — "
                                "not multiple unrelated facts."
                            ),
                        },
                    },
                    "required": ["content"],
                },
            },
        }


class UpdateMemoryToolV4_3(UpdateMemoryTool):
    """v4_3 update_memory: v4_1 with the uppercase ONLY removed."""

    DESCRIPTION = (
        "Overwrite an existing memory by id while preserving that id. Use this "
        "when the current messages explicitly correct or supersede the same "
        "event, preference, or relationship described by a retrieved memory, "
        "making its stored claim wrong or stale and requiring in-place correction. "
        "Do not use it to append new detail or a compatible new fact — create a "
        "separate memory with create_memory for anything new, including a different "
        "event, date, or topic."
    )

    def __init__(self, name: str = UpdateMemoryTool.NAME, description: str = DESCRIPTION):
        super().__init__(name=name, description=description)

    @property
    def json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "memory_id": {
                            "type": "string",
                            "description": "Id of the memory to overwrite.",
                        },
                        "content": {
                            "type": "string",
                            "description": (
                                "Replacement focused, self-contained memory that "
                                "corrects the SAME single event, preference, or "
                                "relationship the memory being overwritten already "
                                "describes. Use this only for an explicit correction "
                                "or supersession from the current messages; do not "
                                "append compatible details or unrelated facts. Start "
                                "with the speaker's actual name, absolute dates, and "
                                "keep proper nouns/quantities verbatim."
                            ),
                        },
                    },
                    "required": ["memory_id", "content"],
                },
            },
        }


def policy_tools_factory(
    *,
    memory_search_default_limit: int = DEFAULT_MEMORY_SEARCH_LIMIT,
    include_answer_query: bool = True,
    include_read_recent_dialogue: bool = False,
) -> dict[str, type]:
    """Agentic policy tools with a tuned memory_search schema default.

    Mirrors the legacy ``make_agentic_policy_tool_map`` exactly (selection,
    order, classes) so the realized tool set is byte-identical to today's.
    """
    search_cls = make_memory_search_tool(memory_search_default_limit)
    tool_map: dict[str, type] = {
        MemorySearchTool.NAME: search_cls,
        CreateMemoryToolV4_3.NAME: CreateMemoryToolV4_3,
        UpdateMemoryToolV4_3.NAME: UpdateMemoryToolV4_3,
        DeleteMemoryTool.NAME: DeleteMemoryTool,
        AnswerQueryTool.NAME: AnswerQueryTool,
        FinishEventTool.NAME: FinishEventTool,
    }
    if not include_answer_query:
        tool_map.pop(AnswerQueryTool.NAME, None)
    if include_read_recent_dialogue:
        tool_map[ReadRecentDialogueTool.NAME] = ReadRecentDialogueTool
    return tool_map
