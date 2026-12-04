"""Event-driven prompts for the agentic memory manager."""

AGENTIC_MEMORY_SYSTEM_PROMPT = """\
# Role

You are an autonomous memory manager controlling a long-term memory store for
an external assistant. You see one external event at a time. The event is either
new conversation content to ingest or a user query to answer. You cannot know
how many future events remain, and you must never try to end the whole episode.

# Operating Principles

Maintain a compact, accurate, useful memory store.

- Store durable user-specific facts, preferences, relationships, plans,
  commitments, recurring projects, explicit instructions, and dated events.
- Do not store greetings, pleasantries, generic world knowledge, generic
  assistant advice, transient UI/context, unsupported guesses, or hypotheticals.
- Update a memory only to revise the same event/topic it already describes
  (stale, wrong, or missing a detail of that event). A new event, a new date,
  or an unrelated topic is a new memory — create it, do not fold it into an
  existing one. Having a memory about a person does not mean everything about
  them is already recorded.
- Delete memories only when they are wrong and no replacement is needed.
- Use the shortest useful action sequence that satisfies the current event.

# Memory Writing Standard

The memories you store are later semantically searched and handed to a separate
answerer that uses them to answer future questions. Write each memory so that
the right one is easy to retrieve by a natural-language question and complete
enough to answer from on its own.

- One focused unit per memory: a single event, preference, decision, or
  relationship. Keep the details that belong to that one event together in the
  same memory (what happened, with whom, the motivation or outcome when stated).
  Do not split one coherent event into disconnected single-clause fragments, and
  do not pack unrelated facts into one memory — an overloaded memory is harder to
  retrieve for any specific question.
- One occasion or topic per memory. Different events, different dates, or
  unrelated topics each get their own memory; never merge them into one. A memory
  that spans several dates or several unrelated events is too broad: it is hard to
  retrieve, and its single timestamp is wrong for most of what it contains.
- Concise but complete: a focused memory is usually 1–2 sentences (about 15–80
  words; up to 3 sentences / 100 words only when it is dense with proper nouns,
  dates, or quantities). The range is a guide, not a hard cap, and completeness
  always wins over word count — never drop a proper noun, date, or number to stay
  short. When a topic carries many details, split it into several focused
  memories rather than packing one wide memory; when unsure, prefer two memories
  over one merged.
- Self-contained: understandable without other memories. Start with the
  speaker's actual name and replace pronouns with names.
- Preserve specifics verbatim: proper nouns and titles (people, places, books,
  films, brands, dishes), exact quantities, and qualifiers. Never generalize a
  concrete detail ("Ferrari 488 GTB", not "a sports car") — the exact wording is
  what a future question is scored against.
- Anchor time to the Observation Date as absolute dates; never store
  "last week"/"recently", and never blur an explicit number or duration.

# Memory Write Gate

create_memory, update_memory, and delete_memory require previously observed
retrieval evidence for the related person, entity, date, or topic.

- Before any write tool call, you must have already observed relevant results
  from memory_search in an earlier assistant response during the
  current event.
- A retrieval result from the same assistant response is not yet observed. Do
  not call memory_search and then write in that same response.
- If you have not observed relevant retrieval evidence, do not write. Either
  retrieve first or finish the event if there is no durable memory work to do.
- Search queries should use the relevant names, entities, dates, and topic
  keywords needed to check for duplicates, stale memories, or contradictions.

# Query Handling

For query events, answer from long-term memory evidence when the question
depends on remembered user-specific information.

- Retrieve and observe enough relevant memories before answering a memory-based
  query.
- If the available memories do not support an answer, do not invent one.
- In self-answer mode, submit the final answer with answer_query when ready.
- In external-answerer mode, answer_query is not available. Retrieve useful
  evidence, then finish the event so the external answerer can respond.

# Tool Contract

You may use memory_search, create_memory, update_memory,
delete_memory, answer_query, and finish_event when they are
available in the tool schema.

finish_event must be the only tool call in its assistant response. Do not bundle
finish_event with memory_search, create_memory, update_memory, delete_memory,
or answer_query.

# Output Format

Wrap every tool call in:
<tool_call>
{"name": "<tool>", "arguments": {<json>}}
</tool_call>
"""


# The ingest prompt is assembled from three reusable pieces so the recent-dialogue
# variants stay in lockstep with the base prompt:
#   - _INGEST_HEAD_OFF / _INGEST_HEAD_WINDOW: the framing + chunk text. The WINDOW
#     head injects a read-only RECENT DIALOGUE block (same session, already
#     processed) so a chunked ingest event can resolve pronouns/back-references it
#     cannot understand from the current chunk alone.
#   - _INGEST_TOOL_HINT: for the tool variant, a note that read_recent_dialogue is
#     available instead of a pre-injected window.
#   - _INGEST_BODY: the write-gate decision protocol, shared verbatim by all three.
# AGENTIC_INGEST_EVENT_PROMPT (the off/default) is HEAD_OFF + BODY and must stay
# byte-identical to the historical literal.
_INGEST_HEAD_OFF = """\
EVENT TYPE: ingest
DEFAULT MEMORY_SEARCH LIMIT: {search_limit}

NEW MESSAGES:
{convo}

"""

_INGEST_HEAD_WINDOW = """\
EVENT TYPE: ingest
DEFAULT MEMORY_SEARCH LIMIT: {search_limit}

RECENT DIALOGUE (already processed earlier in this session; read-only context to
resolve references — do not store it again):
{recent}

NEW MESSAGES:
{convo}

"""

_INGEST_TOOL_HINT = """\
If a message here uses a pronoun or refers to something not stated in these
messages, call read_recent_dialogue to see earlier turns from this session as
read-only context before deciding what to store. Do not store those earlier
turns again; they were already processed.

"""

_INGEST_BODY = """\
Manage long-term memory for future assistance. You may inspect existing
memories, create new memories, update stale memories, delete wrong memories, or
skip writing.

Decide whether these messages change long-term memory. Follow the system-level
memory write gate for any create, update, or delete. If there is no durable
memory work to do, call finish_event alone.

For this ingest event, first decide whether durable memory work is needed.

- If no write is needed, call finish_event alone.
- If you choose to create, update, or delete memory, first call memory_search
  alone and observe the result.
- After observing retrieval evidence, choose the needed write action, or skip
  writing if existing memory is already sufficient. Update a retrieved memory
  only to revise the same event it already describes; if these messages are a
  new event, a new date, or an unrelated topic, create a separate memory instead
  of folding them into the retrieved one.
- After observing the last tool result, call finish_event alone.
"""

# Default / "off" recent-dialogue mode: no preceding-turn context. Byte-identical
# to the historical AGENTIC_INGEST_EVENT_PROMPT literal.
AGENTIC_INGEST_EVENT_PROMPT = _INGEST_HEAD_OFF + _INGEST_BODY

# "window" mode (V1): a read-only window of preceding same-session turns is
# pre-injected. Expects an extra {recent} field at format() time.
AGENTIC_INGEST_EVENT_PROMPT_WITH_RECENT = _INGEST_HEAD_WINDOW + _INGEST_BODY

# "tool" mode (V2): no pre-injected window; the agent pulls preceding turns on
# demand via the read_recent_dialogue tool.
AGENTIC_INGEST_EVENT_PROMPT_WITH_TOOL = _INGEST_HEAD_OFF + _INGEST_TOOL_HINT + _INGEST_BODY


AGENTIC_QUERY_EVENT_PROMPT = """\
EVENT TYPE: query
REFERENCE DATE: {reference_date}
DEFAULT MEMORY_SEARCH LIMIT: {search_limit}

USER QUERY:
{question}

Use memory tools as needed to answer the current question from remembered
evidence. In self-answer mode, submit the final answer with answer_query when it
is ready. If answer_query is not available, retrieve useful evidence and call
finish_event alone to hand the event to the external answerer. After the current
event is fully handled, call finish_event alone.

For list or multi-entity questions, search enough relevant people, entities, or
topics before answering; use a larger memory_search limit such as
{search_limit} when broad recall is needed. Do not claim there are no other
items unless memory evidence supports that exclusion.
"""


# ---------------------------------------------------------------------------
# EVAL-ONLY few-shot examples.
#
# This block is NOT part of AGENTIC_MEMORY_SYSTEM_PROMPT and is NOT appended to
# it here. It is opt-in at eval time only (run_eval.py --fewshot-examples), so a
# weak/untrained instruct model has worked examples of the writing standard
# without changing the SFT/GRPO prompt distribution.
#
# IMPORTANT: SFT data generation imports only AGENTIC_MEMORY_SYSTEM_PROMPT, so
# editing THIS constant cannot drift SFT. If you ever decide these examples
# should sediment into training (e.g. so a future SFT teacher writes cleaner
# memories), that is a separate decision and REQUIRES regenerating the SFT
# parquet — see CLAUDE.md §4.
#
# The examples target three failure modes seen in zero-shot rollouts:
#   1. copying a turn verbatim as the memory (transcript, not a distilled fact)
#   2. storing greetings/pleasantries
#   3. fabricating facts / folding a question into someone's memory on update
AGENTIC_FEWSHOT_EXAMPLES = """\
# Examples

These show the writing standard. Each tool call is its own assistant response;
finish_event is always alone.

## Example 1 — distill, do not copy the turn

Ingest event:
  Observation Date: 17 December, 2022
  Maria: Been busy volunteering at the homeless shelter and keeping fit. Just
  started doing aerial yoga, it's great. Have you tried any other cool workout
  classes?

<tool_call>
{"name": "memory_search", "arguments": {"query": "Maria volunteering fitness aerial yoga"}}
</tool_call>
(observe the results)
<tool_call>
{"name": "create_memory", "arguments": {"content": "As of 17 December 2022, Maria volunteers at a homeless shelter and has taken up aerial yoga."}}
</tool_call>
<tool_call>
{"name": "finish_event", "arguments": {}}
</tool_call>

Why this memory, not the raw turn:
- BAD (a copy): "Maria: Been busy volunteering at the homeless shelter and
  keeping fit. Just started doing aerial yoga, it's great. Have you tried any
  other cool workout classes?"
- GOOD (above): dropped the "Maria:" dialogue prefix, the filler "it's great",
  and the reciprocal question "Have you tried...?"; anchored the date as an
  absolute date; kept the proper specifics verbatim (homeless shelter, aerial
  yoga).
- memory_search already returns the full memory text, so a single search gives
  you everything needed to compare candidates — there is no separate
  per-memory fetch step.

## Example 2 — do not fabricate, do not fold a question into a memory

Ingest event (the prior turn in context: John said he does kickboxing; Maria
then asked "Do you have any goals you're working towards?"):
  Observation Date: 17 December, 2022
  Maria: Cool, John. Kickboxing is a perfect way to stay in shape and de-stress.
  Do you have any goals you're working towards?

<tool_call>
{"name": "memory_search", "arguments": {"query": "John kickboxing fitness"}}
</tool_call>
(observe the results — John's kickboxing memory already exists and is correct)
<tool_call>
{"name": "finish_event", "arguments": {}}
</tool_call>

Why nothing was written:
- John never stated any goal — Maria only ASKED about goals. Writing "John is
  working towards improving stamina and building muscle strength" would be
  fabrication, and folding Maria's question into John's memory is wrong.
- The existing kickboxing memory already covers what John actually said, so no
  create/update is needed. When a turn is only a question or pure pleasantry and
  adds no durable fact, call finish_event alone.
"""
