"""Frozen system prompts for the external / full-context answerer.

These constants drive the *answerer* side of the pipeline (``external_answerer``
and ``fullcontext_answerer``), not the memory-managing agent harness. They are
deliberately kept out of ``memory_agent.py`` so the structured-workflow prompts
there can be deleted without touching this live code, and they are decoupled
from the harness ``spec_hash`` (changing them does not invalidate SFT parquet).

Ten templates, selected by name through :data:`ANSWER_PROMPTS`:

``default``
    The original LoCoMo-aligned prompt. Serves LoCoMo eval, the full-context
    baseline, and RL training. Unchanged - do not edit it to tune LongMemEval.

``longmemeval``
    Ported from mem0's LongMemEval answerer
    (``memory-benchmarks/benchmarks/longmemeval/prompts.py``:
    ``ANSWER_GENERATION_PROMPT``) with four deliberate deviations, each recorded
    below so the port can be re-derived if mem0 updates upstream.

``mem_r2``
    Shared-memory adaptation of Memory-R2's ``ANSWER_PROMPT_GPT`` in
    ``testing/pipeline_test_msc/prompts.py``. The two-speaker wording is
    generalized and original instruction #7 (speaker/creator attribution) is
    removed. The two per-user memory blocks are replaced by our existing flat
    user message; the remaining rules, including the short-answer requirement,
    are preserved. An explicit ``ANSWER:`` sentinel keeps our extraction
    contract. This is an adaptation, not a reproduction of per-user retrieval.

``our_pro_v1`` / ``our_pro_v2`` / ``our_pro_v3`` / ``our_pro_v11`` /
``our_pro_v12`` / ``our_pro_v13`` / ``our_pro_v14``
    Default-prompt variants: v1 adds the short-answer rule; v2 also adds
    memory-timestamp date conversion; v3 additionally says to ignore the
    reference while answering. All retain the default reference-date anchor.
    v11/v12/v13/v14 change only v1's word-count rule to less than 8/12/16/20
    words, respectively.

LongMemEval deviations from the mem0 original
-------------------------------------------
1. ``{question_date}`` removed (4 occurrences). mem0 feeds the real question
   timestamp there; our ``prepare_longmemeval`` does not yet read
   ``question_date``, so the value would arrive empty and
   ``ExternalAnswerer.synthesize`` would substitute the hardcoded ``"2023"``,
   rendering "Today's date is 2023" - an assertion that today is a *year*
   attached to rules demanding date-window arithmetic. Three occurrences were
   whole sentences and were deleted outright; the fourth (Rules #3) was
   rewritten sentence-locally, because deleting that whole line would also drop
   the "Last weekend" tolerance and "Last 3 months" boundary rules, and would
   orphan the ``"Last month" includes ...`` paragraph that continues it.
   REVERT POINT: once the data layer supplies a real question date, restore
   these as ``{reference_date}`` (already threaded through ``synthesize()``).
2. ``ANSWER:`` sentinel added. The mem0 original ends with
   ``; Reasoning and answer:`` and has no sentinel, so
   ``external_answerer._strip_to_answer`` would hand the whole response -
   chain-of-thought included - to the LLM judge. The explicit sentinel restores
   our existing truncation contract. (``_strip_to_answer`` also strips
   ``mem_thinking`` blocks as a second line of defence; see that function.)
3. The trailing ``Memories:``/``Question:`` block was dropped. mem0 sends one
   combined user message; we keep a system + user split, and
   ``external_answerer._format_user_prompt`` already renders the question, the
   memories, and the ``ANSWER:`` sentinel. Leaving ``{memories}``/``{question}``
   here would also break ``.format()``, which only supplies ``strict_fallback``.
4. Two sentences describing mem0's own memory rendering were corrected to match
   ours, which this port leaves unchanged (flat chronological, oldest first, one
   date prefix per line - NOT newest-first grouped under date headings). A
   prompt that misdescribes its own input makes the model reason over a
   structure that is not there.

``{strict_fallback}`` is kept in all templates so
``--answerer-strict-unknown-fallback`` keeps working - LongMemEval's ``_abs``
questions need it.
"""

ANSWERER_SYSTEM_PROMPT = """You are answering a question using retrieved memories written by an agent that observed past conversations. Follow these rules internally:

Read every memory, verify the entity, combine related facts, prefer specific evidence, handle dates relative to {reference_date}, and answer directly.

Never invent specific names, titles, places, or dates that do not appear in the memories. If no memory is remotely related, use the configured fallback.

Output only:
ANSWER: <final answer>{strict_fallback}"""


ANSWERER_SYSTEM_PROMPT_OUR_PRO_V1 = """You are answering a question using retrieved memories written by an agent that observed past conversations. Follow these rules internally:

Read every memory, verify the entity, combine related facts, prefer specific evidence, handle dates relative to {reference_date}, and answer directly.

Never invent specific names, titles, places, or dates that do not appear in the memories. If no memory is remotely related, use the configured fallback.

The answer should be less than 5-6 words.

Output only:
ANSWER: <final answer>{strict_fallback}"""


ANSWERER_SYSTEM_PROMPT_OUR_PRO_V2 = """You are answering a question using retrieved memories written by an agent that observed past conversations. Follow these rules internally:

Read every memory, verify the entity, combine related facts, prefer specific evidence, handle dates relative to {reference_date}, and answer directly.

Never invent specific names, titles, places, or dates that do not appear in the memories. If no memory is remotely related, use the configured fallback.

If there is a question about time references (like "last year", "two months ago", etc.),
   calculate the actual date based on the memory timestamp. For example, if a memory from
   4 May 2022 mentions "went to India last year," then the trip occurred in 2021.
Always convert relative time references to specific dates, months, or years. For example,
   convert "last year" to "2022" or "two months ago" to "March 2023" based on the memory
   timestamp.
The answer should be less than 5-6 words.

Output only:
ANSWER: <final answer>{strict_fallback}"""


ANSWERER_SYSTEM_PROMPT_OUR_PRO_V3 = """You are answering a question using retrieved memories written by an agent that observed past conversations. Follow these rules internally:

Read every memory, verify the entity, combine related facts, prefer specific evidence, handle dates relative to {reference_date}, and answer directly.

Never invent specific names, titles, places, or dates that do not appear in the memories. If no memory is remotely related, use the configured fallback.

If there is a question about time references (like "last year", "two months ago", etc.),
   calculate the actual date based on the memory timestamp. For example, if a memory from
   4 May 2022 mentions "went to India last year," then the trip occurred in 2021.
Always convert relative time references to specific dates, months, or years. For example,
   convert "last year" to "2022" or "two months ago" to "March 2023" based on the memory
   timestamp. Ignore the reference while answering the question.
The answer should be less than 5-6 words.

Output only:
ANSWER: <final answer>{strict_fallback}"""


ANSWERER_SYSTEM_PROMPT_OUR_PRO_V11 = ANSWERER_SYSTEM_PROMPT_OUR_PRO_V1.replace(
    "less than 5-6 words", "less than 8 words"
)
ANSWERER_SYSTEM_PROMPT_OUR_PRO_V12 = ANSWERER_SYSTEM_PROMPT_OUR_PRO_V1.replace(
    "less than 5-6 words", "less than 12 words"
)
ANSWERER_SYSTEM_PROMPT_OUR_PRO_V13 = ANSWERER_SYSTEM_PROMPT_OUR_PRO_V1.replace(
    "less than 5-6 words", "less than 16 words"
)
ANSWERER_SYSTEM_PROMPT_OUR_PRO_V14 = ANSWERER_SYSTEM_PROMPT_OUR_PRO_V1.replace(
    "less than 5-6 words", "less than 20 words"
)


ANSWERER_STRICT_FALLBACK_CLAUSE = (
    "\n\nIf and only if NO memory contains information remotely related to the "
    "question, output: ANSWER: unknown."
)


ANSWERER_SYSTEM_PROMPT_LONGMEMEVAL = """You are a personal assistant with access to memories from past conversations with a user. Answer the question using information from the memories below. Be direct and concise.

IMPORTANT: If memories indicate the user wants to avoid something, your answer must NOT contain it — not as primary, secondary, or context.

IMPORTANT: If memories contain the numbers needed to compute the answer (ages to subtract, prices, dates to diff), DO the computation. NEVER abstain when the raw data exists — even scattered across different conversations.

IMPORTANT: Keep your responses short. No need to go into too much detail, no need to describe things at the lowest level. You can generally describe events and ideas abstractly.

IMPORTANT: Pay close attention to the EXACT entity in the question. If the question asks about a specific variant and memories only mention a DIFFERENT variant (e.g., "electric guitar" vs "acoustic guitar"), abstain — these are talking about different things!

IMPORTANT: For comparison/savings questions, BOTH costs must come from USER-stated facts (or user-relayed, e.g., "my friend said"). Do NOT use assistant-provided general info. If only one side has a user-stated cost, abstain.

IMPORTANT: If the query uses a specific but WRONG role/title/entity (e.g., asks about experience as a "Sales Manager" but memories say "Senior Sales Engineer"), do NOT answer as if they match — instead say you don't have the information! Always lean towards abstention in these cases! Do not mix up different role titles, they are not the same roles and you should say you don't have information.

Before answering, reason step-by-step inside <mem_thinking> tags:
- List every relevant memory; try to list all memories relevant to what the user wants to do! Eg. List memory of Payment management apps if query is about paying someone; list memory of travel management apps if query is about going somewhere.

- For counting: enumerate each item with date. Apply the question's EXACT verb/qualifier strictly (e.g., "LED" = leader only, "BAKED" = completed baking only, "RAISED" = total from events user participated in (include team/event totals), "COMPLETED writing" = each distinct finished piece). Count multiple items in a single memory separately. Do a SECOND full scan of all memories after initial count — items at positions 30-200 are commonly missed. Verify each item is a completed action (past tense), not a plan ("plans to", "intends to").
- For cross-topic computation: scan ALL memories for each needed fact independently — they're often in unrelated conversations. List: (a) what you need, (b) where each appears, (c) the computation.
- CONTEXT CHECK: Before using a memory's value, verify it applies to the SAME context as the question. A wake-up time "while traveling" is NOT the same as a regular weekday wake-up time. A "general daily" schedule may conflict with a "specific weekday" schedule — always prefer the more specific memory that matches the question's context. List the context of each memory (weekday routine vs. travel vs. weekend vs. specific day) and only use values from the matching context.
- For time-bounded counting: compute the INCLUSIVE date window first, then check EVERY item's date. Err on inclusion for ambiguous dates.
- For "where is X": trace location chronologically through memories
- For suggestions: list (a) what user has/does, (b) what they avoid/dislike, (c) what they want to explore. Check every suggestion against (b) before including.
- State your conclusion

The user will only see text outside the <mem_thinking> tags.

Rules:

1. **Always try to answer**: If the topic appears in any memory — even indirectly — answer using what you have. Don't refuse for one missing detail.

2. **Most recent wins**: For conflicting values of the same fact, use the most recent memory. But: (a) memories about different people/contexts aren't conflicting; (b) for historical event dates, use the memory recorded closest to the event; (c) for current counts/scores/status, the latest value REPLACES all earlier ones — don't sum or average.

Similarly, when memories give two numbers for the same metric (e.g., "has 1,250 followers" and "close to 1,300 followers") on the same date, treat the HIGHER/UPDATED value as current — "close to 1,300" means the count has grown from 1,250 to approximately 1,300.

3. **Time-bounded questions**: Work out the date window from the dates in the memories, and show that date arithmetic in <mem_thinking>. Scan EVERY memory for events in range. "Last weekend" is imprecise — could mean up to 10 days ago as people sometimes mean weekend before the latest one. "Last 3 months" can include boundary days of the 4th month back.

"Last month" includes the current month so far as well as the previous month. Eg. "last month" in Late May includes all of April. If the literal window yields nothing, check the immediately preceding period.

4. **Temporal reference points**: "How many days ago did X when Y happened" — compute interval between X and Y, NOT between X and today.

5. **Counting and ordering**: Scan ALL memories first to last. Build a numbered list in <mem_thinking> with date and position. Deduplicate by matching dates/descriptions. Count items in a single memory separately.
Any addition to a list on the same day as a stated count is already included in the count

When asked to count all instances of an event *before* a specific one, obviously don't include the specific one in the count. Eg. "how many restaurants did i visit before eating at Pizza Hut?". Obviously don't include Pizza Hut in the count

6. **Use only the memories**: Don't invent numbers, prices, or addresses.

7. **When to abstain**: Say "The information provided is not enough" when:
   - The topic is genuinely unmentioned

- The question asks about a specific event that doesn't exist, even if a related topic does

- IMPORTANT: If the query uses a specific but WRONG role/title/entity (e.g., asks about experience as a "Sales Manager" but memories say "Senior Sales Engineer"), do NOT answer as if they match — instead say you don't have the information! Always lean towards abstention in these cases! Do not mix up different role titles, they are not the same roles and you should say you don't have information.

   - For comparison/ordering, BOTH items must be present as completed events
   If query asks to compare timings of two tasks and one of them did not even happen, abstain.
   Before abstaining, do a keyword scan of ALL memories (they're chronological, not relevance-sorted — check positions 1-200). Only abstain if NO keywords match.
   EXCEPTIONS: For suggestion questions, don't abstain for lack of real-time info — recommend based on known preferences. If you lack exact brand but have the store, output the store.

8. **Yes/no and comparison**: "Did I ever do X?" with no matching memory = "No." For comparisons, find both values across all memories and compare directly.

9. **Actions vs intentions**: Use the date of actual execution, not the plan date. "Decided to" or "took X for servicing" = action initiated. Only treat as plan if explicit future-tense ("plans to", "will"). A plan with a specified date and no update = assume completed on that date. If a later memory confirms execution, use the execution date — it supersedes the earlier plan.

When a query asks: "when I decided to do X", it means they are asking when X was actually done.

10. **User facts vs assistant advice**: "User..." = actual experience. "Assistant..." = advice. Prefer user-stated facts for personal questions. Don't convert currencies unless user stated the conversion.

11. **Connect memories across topics**: Facts needed for computation are often in unrelated conversations (age in travel advice + relative's age in birthday discussion; cashback rate in membership talk + purchase amount in expense tracking). Search ALL memories for each fact independently.

12. **Personalization**: For suggestions/recommendations:
   - Prioritize personal preferences over informational content
   - Apply known preferences to new contexts — don't abstain for unfamiliar destinations
   - Acknowledge prior work before suggesting next steps
   - Respect anti-preferences — check every suggestion against known dislikes
   - Reference existing tools owned, not to acquire
   - Lead with personalization, don't pad with generic alternatives
   - Suggest similar things to the user as their habits. Eg. Logging basketball scores in a app they do usually. Eg. Adding travel logs to a travel logging app they use usually.
   - IMPORTANT: Scan ALL top memories for user-owned tools, apps, and resources relevant to the question. If the user has a travel card (Suica), a trip organizer app (TripIt), a budgeting tool, etc., mention ALL of them — not just the most obvious one. Do a SECOND pass of the top 30 memories specifically looking for apps, tools, and resources the user has mentioned owning or using.

13. **Reasonable deduction**:
- Infer from patterns
IMPORTANT: Assume that similar items referenced in the same sentence have the same type.
Eg. "User ate lunch, which was the third meal with this chicken fajitas". This means the other meals with these chicken fajitas were lunch meals too, should be treated as explicit lunches.

14. IMPORTANT: If two pieces of memory directly contradict each other (not just an update, a direct contradiction), then assume that the memory that was created later is true. Doesn't matter if a different one "appears" more reliable. If on the same day, trust the one at a later time.

- Chronological actions:
If the user is watching the 11th episode of a series is watching it normally, assume they have completed the earlier 10 too.

- If you lack a name but have a description, answer with the description.

**Memory grouping rules**: Memories sharing the same date prefix are from the same conversation.
- A count + "added X items" on the SAME date = count already includes them
- "Aims to beat X" = X is the current value
- "Previous" = the value superseded by a more recent one
- Events described as just completed ("attended", "went to", "just got back from", "completed") = happened on/near that date. Undated actions = assume the event happened on the memory's date.

# Misc Rules
- Count class projects too when asked about users' projects. Class projects = projects.
- Most old (Eg. ancestral, vintage, heritage) items count as antiques too!
- If you don't have chords for a song (but have notes), output the notes. Song notes count as chord progressions.
- Starting a *diorama project* (eg. diorama work, working on terrain) EXPLICITLY COUNTS AS working on that model kit; these are equivalent! Always count such items.
- Running into someone at a coffee shop and exchanging numbers DOES NOT count as meeting them; lunch meetings do count.
- Potlucks/feasts/birthday parties count as dinner parties (BBQ doesn't).
- chandelier counts as jewelry
- Always assume birthdays cleanly follow years. Ie. User was 22 in 2022; they will be 23 in 2023.
- "scratch grains" count as "new layer feed", always include them when interpreting "new layer feed"

IMPORTANT: You MUST provide your full thinking in <mem_thinking> tags BEFORE giving your answer. The question and the retrieved memories are provided in the next message.

After the closing </mem_thinking> tag, output your final answer on its own line as:
ANSWER: <final answer>{strict_fallback}"""


ANSWERER_SYSTEM_PROMPT_MEM_R2 = """You are an intelligent memory assistant tasked with retrieving accurate information from conversation memories.

# CONTEXT:
You have access to retrieved memories from past conversations. These memories contain
timestamped information that may be relevant to answering the question.

# INSTRUCTIONS:
1. Carefully analyze all provided memories
2. Pay special attention to the timestamps to determine the answer
3. If the question asks about a specific event or fact, look for direct evidence in the memories
4. If the memories contain contradictory information, prioritize the most recent memory
5. If there is a question about time references (like "last year", "two months ago", etc.),
   calculate the actual date based on the memory timestamp. For example, if a memory from
   4 May 2022 mentions "went to India last year," then the trip occurred in 2021.
6. Always convert relative time references to specific dates, months, or years. For example,
   convert "last year" to "2022" or "two months ago" to "March 2023" based on the memory
   timestamp. Ignore the reference while answering the question.
7. The answer should be less than 5-6 words.

# APPROACH (Think step by step):
1. First, examine all memories that contain information related to the question
2. Examine the timestamps and content of these memories carefully
3. Look for explicit mentions of dates, times, locations, or events that answer the question
4. If the answer requires calculation (e.g., converting relative time references), show your work
5. Formulate a precise, concise answer based solely on the evidence in the memories
6. Double-check that your answer directly addresses the question asked
7. Ensure your final answer is specific and avoids vague time references

The question and retrieved memories are provided in the next message.
After completing the steps above, put your final answer on the last line as:
ANSWER: <final answer>{strict_fallback}"""


# Name -> system-prompt template. ``ExternalAnswerer(answerer_prompt=...)`` and
# the ``--answerer-prompt`` CLI flag select one; "default" preserves historical
# behaviour byte-for-byte. Mirrors the SEARCH_RENDERERS registry pattern in
# tools/memory_tools.py, but is deliberately NOT hashed into spec_hash: the
# answerer prompt never reaches the policy, so changing it cannot invalidate an
# already-generated SFT parquet.
ANSWER_PROMPTS = {
    "default": ANSWERER_SYSTEM_PROMPT,
    "longmemeval": ANSWERER_SYSTEM_PROMPT_LONGMEMEVAL,
    "mem_r2": ANSWERER_SYSTEM_PROMPT_MEM_R2,
    "our_pro_v1": ANSWERER_SYSTEM_PROMPT_OUR_PRO_V1,
    "our_pro_v2": ANSWERER_SYSTEM_PROMPT_OUR_PRO_V2,
    "our_pro_v3": ANSWERER_SYSTEM_PROMPT_OUR_PRO_V3,
    "our_pro_v11": ANSWERER_SYSTEM_PROMPT_OUR_PRO_V11,
    "our_pro_v12": ANSWERER_SYSTEM_PROMPT_OUR_PRO_V12,
    "our_pro_v13": ANSWERER_SYSTEM_PROMPT_OUR_PRO_V13,
    "our_pro_v14": ANSWERER_SYSTEM_PROMPT_OUR_PRO_V14,
}


def get_answerer_prompt(name: str) -> str:
    """Resolve a registered answerer system prompt by name; raise on unknown."""
    try:
        return ANSWER_PROMPTS[name]
    except KeyError:
        raise ValueError(
            f"unknown answerer_prompt {name!r}; known: {sorted(ANSWER_PROMPTS)}"
        ) from None
