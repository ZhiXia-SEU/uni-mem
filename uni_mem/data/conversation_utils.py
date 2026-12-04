"""Utilities for formatting and truncating multi-session conversations.

Used by:
- prepare_locomo.py / prepare_longmemeval.py — flatten raw json into chat turns
- environments/agentic_memory_env.py — truncate conversation to fit prompt budget at reset()
- prepare_locomo.py — resolve_evidence / max_session_date for mem0-aligned judge + answerer
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Any

CHARS_PER_TOKEN = 4  # rough heuristic; Phase 4 will switch to vLLM tokenizer


def stable_seed(conv_id: str, key: int, base_seed: int) -> int:
    """Reproducible integer seed from ``(conv_id, key, base_seed)``.

    Python's built-in ``hash()`` randomizes string hashes when PYTHONHASHSEED is
    unset, so we use sha256 to get a seed that is identical across runs AND across
    processes (driver, Ray workers, vLLM workers). Used by both the RL env's
    per-``(conversation, resample_key)`` QA sub-sampling and prepare_locomo's
    frozen-subset expansion, so equal ``key`` provably yields the same subset on
    either path.
    """
    h = hashlib.sha256(f"{conv_id}:{key}:{base_seed}".encode()).digest()
    return int.from_bytes(h[:8], "big")

# Real LoCoMo session dates look like "1:56 pm on 8 May, 2023". We strip the
# "HH:MM [am|pm] on " prefix and then try day-first + month-first formats.
_DATE_TIME_PREFIX_RE = re.compile(
    r"^\s*\d{1,2}:\d{2}\s*(?:am|pm)?\s+on\s+", re.IGNORECASE
)
_DATE_FORMATS = ("%d %B, %Y", "%d %B %Y", "%B %d, %Y", "%B %d %Y")
# LoCoMo evidence / dia_id format: "D{session}:{turn}". Real data is messy —
# some records pack multiple ids into one string separated by whitespace or
# "; ", and a few use zero-padded turns ("D30:05"). _DIA_ID_RE is permissive
# about the turn digits; _iter_evidence_ids handles the packing.
_DIA_ID_RE = re.compile(r"D(?P<session>\d+):(?P<turn>\d+)")


def _iter_evidence_ids(raw: str) -> list[str]:
    """Split a raw evidence string into normalized ``D{sid}:{turn}`` ids.

    Handles:
    - Packed ids: ``"D8:6; D9:17"``, ``"D9:1 D4:4 D4:6"``.
    - Zero-padding: ``"D30:05"`` → ``"D30:5"`` (so we can dia_id-match turns
      that are written without leading zeros).
    """
    if not raw:
        return []
    out: list[str] = []
    for m in _DIA_ID_RE.finditer(raw):
        sid = int(m["session"])
        turn = int(m["turn"])
        out.append(f"D{sid}:{turn}")
    return out


def build_dia_to_chunk_index(chunks: list[list[dict]]) -> dict[str, int]:
    """Map each ingested turn's (canonical) ``dia_id`` to the chunk that wrote it.

    ``chunk_idx`` is the turn's position in the chunk list ``MemoryEnv._build_chunks``
    produces; it is also stamped into mem0 write metadata, so this map is the
    ground-truth "which ingest event owns this turn" needed to route write-side
    credit back to the owning ingest event (event key ``i{chunk_idx}``) and to
    scope the strict-``W`` probe.

    dia_ids are canonicalized through :func:`_iter_evidence_ids` (zero-padding
    stripped) so evidence ids match regardless of the ``D30:05`` vs ``D30:5`` form.
    Turns with no parseable dia_id are skipped. ``setdefault`` guards the rare
    duplicate id (a dia_id is unique in practice; first chunk wins).
    """
    out: dict[str, int] = {}
    for ci, chunk in enumerate(chunks):
        for turn in chunk:
            if not isinstance(turn, dict):
                continue
            for did in _iter_evidence_ids(str(turn.get("dia_id") or "")):
                out.setdefault(did, ci)
    return out


def evidence_owning_chunks(
    evidence_ids: list[Any] | None, dia_to_chunk: dict[str, int]
) -> list[int]:
    """Sorted unique chunk indices that own a QA's evidence turns.

    For each evidence id (LoCoMo ``D{sid}:{turn}``, possibly packed/zero-padded),
    look up the ingest chunk that wrote that turn. Evidence whose turn never made
    it into any chunk — truncated out at reset, or a malformed/missing id — is
    silently dropped, so an empty result means "none of this QA's evidence was
    ingestable" (a real ``W=0``-by-construction signal: you can't write what you
    never saw). Returns sorted ints for deterministic logging/hashing.
    """
    hit: set[int] = set()
    for eid_raw in evidence_ids or []:
        for eid in _iter_evidence_ids(str(eid_raw)):
            ci = dia_to_chunk.get(eid)
            if ci is not None:
                hit.add(ci)
    return sorted(hit)



def estimate_tokens(text: str) -> int:
    """Cheap token count: len(text) // 4. Good enough for budget gating."""
    return max(1, len(text) // CHARS_PER_TOKEN)


def format_conversation(turns: list[dict]) -> str:
    """Render flattened turns as a plain-text transcript.

    Turn schema: {"role": "system"|"user"|"assistant", "content": str,
    "speaker": str?, "date": str?}.

    Time grounding (mem0-aligned): turns carry their session date in a ``date``
    field. Whenever the date changes while walking the turns, we emit an
    ``Observation Date: <date>`` marker line (date normalized via
    parse_session_date, e.g. "1:56 pm on 8 May, 2023" → "8 May, 2023"). For a
    chunk that stays inside one session this yields a single marker at the top
    (the mem0 format); for a whole-conversation chunk it yields one marker per
    session boundary. The agent uses this to rewrite relative time
    ("yesterday") into absolute dates before writing memories.

    Legacy ``role=="system"`` date markers (older fixtures) are still rendered
    verbatim on their own line. Non-system turns are rendered
    ``"<speaker>: <content>"`` when a speaker is present (mem0-aligned two-speaker
    grounding), falling back to ``"<role>: <content>"`` otherwise.
    """
    lines: list[str] = []
    current_date: str | None = None
    for t in turns:
        role = t.get("role", "user")
        content = t.get("content", "")
        if role == "system":
            lines.append(content)
            continue
        date = (t.get("date") or "").strip()
        if date and date != current_date:
            current_date = date
            parsed = parse_session_date(date)
            pretty = (
                f"{parsed.day} {parsed.strftime('%B')}, {parsed.year}"
                if parsed is not None
                else date
            )
            lines.append(f"Observation Date: {pretty}")
        speaker = (t.get("speaker") or "").strip()
        prefix = speaker if speaker else role
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def format_recent_dialogue(turns: list[dict]) -> str:
    """Render already-ingested turns as a compact read-only context block.

    Used for the recent-dialogue window/tool features: when ingestion is chunked
    (e.g. chunk_size=1), a chunk often cannot be understood on its own — pronouns
    and cross-turn facts refer back to turns the agent already processed in an
    earlier event. This renders those preceding turns purely so the manager can
    resolve references; they are NOT new ingestion targets.

    Unlike ``format_conversation`` this omits ``Observation Date:`` markers: the
    window is always within a single session (callers must not cross session
    boundaries) and the current chunk already carries that session's date.
    """
    lines: list[str] = []
    for t in turns:
        if t.get("role") == "system":
            continue
        content = t.get("content", "")
        speaker = (t.get("speaker") or "").strip()
        prefix = speaker if speaker else t.get("role", "user")
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def truncate_conversation(turns: list[dict], budget_tokens: int) -> list[dict]:
    """Truncate turns to fit within budget, keeping all system date markers.

    Strategy:
    1. All system turns (date markers) are always preserved.
    2. Walk non-system turns from the END backwards, accumulating until we'd exceed
       the budget. This keeps the most recent context which is usually most relevant
       to QA, while preserving session structure via the markers.
    3. Re-stitch in original order so that markers stay anchored to their sessions.
    """
    if not turns:
        return []

    indexed = list(enumerate(turns))
    system_idx = {i for i, t in indexed if t.get("role") == "system"}

    sys_tokens = sum(estimate_tokens(t.get("content", "")) for t in turns if t.get("role") == "system")
    remaining = max(0, budget_tokens - sys_tokens)

    kept_non_system: set[int] = set()
    used = 0
    for i, t in reversed(indexed):
        if i in system_idx:
            continue
        cost = estimate_tokens(t.get("content", ""))
        if used + cost > remaining:
            break
        kept_non_system.add(i)
        used += cost

    keep_idx = system_idx | kept_non_system
    return [t for i, t in indexed if i in keep_idx]


# ---------------------------------------------------------- mem0-aligned prompt plumbing


def parse_session_date(date_str: str) -> datetime | None:
    """Parse a LoCoMo ``session_N_date_time`` string into ``datetime``.

    Accepts both the real-data form ``"1:56 pm on 8 May, 2023"`` and the
    simpler month-first form ``"August 15, 2023"`` used by our fixtures.
    Returns None on failure; callers decide how to handle that.
    """
    if not date_str:
        return None
    cleaned = _DATE_TIME_PREFIX_RE.sub("", date_str).strip().rstrip(".")
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    return None


def _pretty_date(date_str: str) -> str:
    parsed = parse_session_date(date_str)
    if parsed is None:
        return date_str
    return f"{parsed.day} {parsed.strftime('%B')}, {parsed.year}"


def max_session_date(conv: dict[str, Any]) -> str:
    """Return the latest ``session_N_date_time`` in a LoCoMo conversation.

    Used as ``reference_date`` for the answerer prompt — the mem0 baseline uses
    "around {reference_date}. All events occurred in 2022-2024" to prevent the
    answerer from hallucinating 2025/2026 dates. We return the original string
    so the answerer sees the same phrasing humans do. Empty string if nothing
    parseable is found.
    """
    best: tuple[datetime, str] | None = None
    for key, value in conv.items():
        if not key.startswith("session_") or not key.endswith("_date_time"):
            continue
        if not isinstance(value, str):
            continue
        parsed = parse_session_date(value)
        if parsed is None:
            continue
        if best is None or parsed > best[0]:
            best = (parsed, value)
    return best[1] if best else ""


def resolve_evidence(conv: dict[str, Any], evidence_ids: list[str]) -> str:
    """Resolve LoCoMo evidence ids (e.g. ``"D1:3"``) into a compact transcript block.

    The result is the text fed to the mem0 ``with_evidence`` judge prompt's
    ``{evidence_context}`` slot. Format (one turn per line, grouped by session):

        Session 1 (8 May, 2023)
        - Alice: ...
        - Bob: ...

        Session 2 (25 May, 2023)
        - Alice: ...

    Unresolvable ids (wrong format / session missing / turn dia_id not found)
    are skipped silently. Empty input → empty string.
    """
    if not evidence_ids:
        return ""

    by_session: dict[int, list[dict[str, Any]]] = {}
    seen: set[str] = set()
    for eid_raw in evidence_ids:
        if not isinstance(eid_raw, str):
            continue
        for eid in _iter_evidence_ids(eid_raw):
            if eid in seen:
                continue
            seen.add(eid)
            sid_str, _ = eid[1:].split(":", 1)
            sid = int(sid_str)
            session = conv.get(f"session_{sid}")
            if not isinstance(session, list):
                continue
            # Match dia_id both with and without zero-padding (real data
            # occasionally encodes turn numbers as "05" instead of "5", and
            # the raw conv turn's dia_id may match either form).
            padded = f"D{sid}:{eid.split(':')[1].zfill(2)}"
            turn = next(
                (
                    t
                    for t in session
                    if isinstance(t, dict) and t.get("dia_id") in (eid, padded)
                ),
                None,
            )
            if turn is None:
                continue
            by_session.setdefault(sid, []).append(turn)

    if not by_session:
        return ""

    lines: list[str] = []
    for sid in sorted(by_session.keys()):
        date = conv.get(f"session_{sid}_date_time", "")
        pretty_date = _pretty_date(date) if date else ""
        header = f"Session {sid}"
        if pretty_date:
            header += f" ({pretty_date})"
        lines.append(header)
        for turn in by_session[sid]:
            speaker = turn.get("speaker", "")
            text = turn.get("text", "")
            lines.append(f"- {speaker}: {text}")
        lines.append("")
    return "\n".join(lines).rstrip()
