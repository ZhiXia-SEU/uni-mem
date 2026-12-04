"""Parse LoCoMo raw json into DatasetRegistry rows.

This is the upstream data normalizer for the training pipeline: it turns raw
LoCoMo json into rows with ``conversation_id``, ``conversation``, ``qa_pairs``,
``evidence_text``, and ``reference_date``. It also expands each conversation
with frozen 8-QA subsets for GRPO sibling comparisons.

LoCoMo structure (per record):
    {
      "sample_id": "...",
      "conversation": {
         "speaker_a": "Nate", "speaker_b": "Joanna",
         "session_1": [ {"speaker": "Nate", "dia_id": "session_1_0", "text": "..."}, ... ],
         "session_1_date_time": "August 15, 2023",
         "session_2": [...], "session_2_date_time": "...",
         ...  # dynamic session_N keys, NOT an array
      },
      "qa": [ {"question": "...", "answer": "...", "category": "...", "evidence": [...]} ]
    }

The parsing logic is split from the registry call so unit tests can exercise it
without depending on rllm being installed locally.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .conversation_utils import (
    _iter_evidence_ids,
    max_session_date,
    parse_session_date,
    resolve_evidence,
    stable_seed as _stable_seed,
)

DEFAULT_RAW_PATH = Path("raw_data/locomo/locomo10.json")
DEFAULT_NAME = "locomo"
DEFAULT_EXPANDED_NAME = "locomo_expanded"
DEFAULT_REPEAT_N = 20
DEFAULT_QA_SAMPLE_SIZE = 8
SESSION_KEY_RE = re.compile(r"^session_(\d+)$")


def _build_photo_tag(raw: dict[str, Any]) -> str:
    """Translate LoCoMo image fields into the mem0-aligned photo tag.

    Mirrors mem0/memory-benchmarks/benchmarks/locomo/run.py session_to_chunks
    (commit ref: CHUNK_SIZE=1 path). Empty string when no image fields present.
    """
    blip = (raw.get("blip_caption") or "").strip()
    query = (raw.get("query") or "").strip()
    if query and blip:
        return f"[Sharing image - query: {query}. The image shows: {blip}]"
    if query:
        return f"[Sharing image - query for: {query}]"
    if blip:
        return f"[Sharing image that shows: {blip}]"
    return ""


def _flatten_conversation(conv: dict[str, Any]) -> list[dict[str, Any]]:
    """Walk dynamic session_N keys in numeric order and emit chat turns.

    Each turn carries its session's raw ``session_N_date_time`` string in a
    ``date`` field (structured metadata, not a fake system turn). speaker_a → user,
    else → assistant. Preserves dia_id on each turn for downstream
    retrieval-recall analysis.

    Photo / blip_caption / query fields are folded into ``content`` as a
    ``[Sharing image ...]`` tag — same behavior as mem0's official LoCoMo
    benchmark. Roughly 1 in 8 LoCoMo turns has a photo; dropping these costs
    a measurable chunk of judge accuracy.
    """
    speaker_a = conv.get("speaker_a")
    session_ids: list[int] = []
    for key in conv.keys():
        m = SESSION_KEY_RE.match(key)
        if m:
            session_ids.append(int(m.group(1)))
    session_ids.sort()

    turns: list[dict[str, Any]] = []
    for n in session_ids:
        session = conv.get(f"session_{n}", [])
        date = conv.get(f"session_{n}_date_time", "")
        for raw in session:
            speaker = raw.get("speaker", "")
            role = "user" if speaker == speaker_a else "assistant"
            text = (raw.get("text") or "").strip()
            photo_tag = _build_photo_tag(raw)
            if text and photo_tag:
                content = f"{text} {photo_tag}"
            else:
                content = text or photo_tag
            if not content:
                continue  # silent turn with neither text nor image
            turns.append(
                {
                    "role": role,
                    "content": content,
                    "speaker": speaker,
                    "dia_id": raw.get("dia_id"),
                    "session_id": n,
                    "date": date,
                }
            )
    return turns


def _coerce_category(raw: Any) -> int:
    """LoCoMo category field is sometimes int, sometimes str-int. 0 = unknown."""
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if s.isdigit():
            return int(s)
    return 0


def _normalize_qa(
    qa: list[dict[str, Any]],
    *,
    conv: dict[str, Any] | None = None,
    reference_date: str = "",
) -> list[dict[str, Any]]:
    """Normalize answers + attach ``reference_date`` / ``evidence_text``.

    ``reference_date`` and ``evidence_text`` are used by the mem0-aligned answerer
    + with_evidence judge. Resolving evidence here (at prepare time) means the
    eval / training loops never need to keep the raw conversation around.
    """
    out = []
    for item in qa:
        # LoCoMo answers can be str or list (rare). Always store as list for uniform downstream handling.
        ans = item.get("answer")
        if ans is None:
            ans_list = []
        elif isinstance(ans, list):
            ans_list = [str(a) for a in ans]
        else:
            ans_list = [str(ans)]
        evidence_ids = item.get("evidence", []) or []
        evidence_text = (
            resolve_evidence(conv, list(evidence_ids)) if conv is not None else ""
        )
        out.append(
            {
                "question": item.get("question", ""),
                "answer": ans_list,
                "category": _coerce_category(item.get("category")),
                "evidence": evidence_ids,
                "evidence_text": evidence_text,
                "reference_date": reference_date,
            }
        )
    return out


def parse_locomo_record(record: dict[str, Any]) -> dict[str, Any]:
    """Transform one raw LoCoMo record into a DatasetRegistry row."""
    conv = record.get("conversation", {})
    turns = _flatten_conversation(conv)
    reference_date = max_session_date(conv)
    qa_pairs = _normalize_qa(
        record.get("qa", []), conv=conv, reference_date=reference_date
    )
    all_answers = [a for qa in qa_pairs for a in qa["answer"]]
    return {
        "conversation_id": str(record.get("sample_id", "")),
        "conversation": turns,
        "qa_pairs": qa_pairs,
        "data_source": "locomo",
        # rllm DatasetRegistry doesn't require these but planv1.md documents them as
        # convention so that downstream code (eval/judge/sft generators) has stable keys.
        "question": "placeholder",
        "ground_truth": all_answers,
        "reference_date": reference_date,
    }


def parse_locomo_file(path: str | Path) -> list[dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a list of records in {path}, got {type(raw).__name__}")
    return [parse_locomo_record(r) for r in raw]


# --------------------- Prefix curriculum (方案 D / E1-1) ---------------------
# Training rows become (conversation, first-k sessions): the agent ingests from
# an EMPTY store up to the end of session k, and only answers QA whose evidence
# is fully contained in those k sessions. This is a genuine prefix episode — no
# prefix bank, no replay, no state injection (that was the rejected 方案 B). The
# cutoff is applied at the SOURCE here (we drop session > k turns), so the env's
# _build_chunks needs no changes: with no session-(k+1) turn in the list, it
# simply never ingests one. eval stays full-conversation + full-QA (背题监控),
# so this dataset is registered under a SEPARATE name and is train-only.


def _evidence_session_set(evidence_ids: list[Any] | None) -> set[int]:
    """Session numbers referenced by a QA's evidence ids.

    LoCoMo evidence is ``D{sid}:{turn}`` — ``sid`` is the session number. Returns
    the set of distinct sessions the evidence lives in (empty when there is no
    parseable evidence, e.g. most cat-5 adversarial QA).
    """
    out: set[int] = set()
    for eid_raw in evidence_ids or []:
        for eid in _iter_evidence_ids(str(eid_raw)):
            # _iter_evidence_ids canonicalizes to "D{sid}:{turn}"
            m = re.match(r"^D(\d+):", eid)
            if m:
                out.add(int(m.group(1)))
    return out


def _prefix_reference_date(conv: dict[str, Any], allowed: set[int]) -> str:
    """``max_session_date`` restricted to the first-k sessions.

    Using the full conversation's last date would leak a *future* anchor (a
    session the agent never ingested) into the answerer's time prompt, letting it
    reason about facts not yet in the store — a silent reward-poisoning path. So
    the reference date must be the latest date among the ALLOWED sessions only.
    """
    best: tuple[datetime, str] | None = None
    for n in allowed:
        value = conv.get(f"session_{n}_date_time", "")
        if not isinstance(value, str) or not value:
            continue
        parsed = parse_session_date(value)
        if parsed is None:
            continue
        if best is None or parsed > best[0]:
            best = (parsed, value)
    return best[1] if best else ""


def make_prefix_row(
    record: dict[str, Any],
    k: int,
    *,
    exclude_categories: set[int] | None = None,
) -> dict[str, Any] | None:
    """Build the ``(conversation, first-k sessions)`` training row for one record.

    - conversation: only turns from sessions 1..k (numeric order), so the env
      ingests exactly the prefix.
    - qa_pairs: only QA whose evidence is a NON-EMPTY subset of {1..k}. A QA that
      needs any session > k is unanswerable from the prefix — scoring it would be
      pure noise, so it is dropped.
    - data_source stays "locomo" (same semantics: multi-QA, needs sampling,
      D{sid}:{turn} evidence); only the registered dataset NAME differs.
    - conversation_id gets an ``@k{k}`` suffix so prefix rows never collide with
      the full-length locomo ids (keeps GRPO sibling seeding isolated per depth).

    Returns ``None`` when the prefix has no turns or no answerable QA (skip it).
    """
    exclude = exclude_categories if exclude_categories is not None else {5}
    conv = record.get("conversation", {})
    session_ids: list[int] = sorted(
        int(m.group(1)) for key in conv if (m := SESSION_KEY_RE.match(key))
    )
    if k <= 0:
        raise ValueError(f"prefix k must be positive, got {k}")
    allowed = set(session_ids[:k])
    if not allowed:
        return None

    turns = [t for t in _flatten_conversation(conv) if t.get("session_id") in allowed]
    if not turns:
        return None

    reference_date = _prefix_reference_date(conv, allowed)
    kept_qa: list[dict[str, Any]] = []
    for qa in _normalize_qa(
        record.get("qa", []), conv=conv, reference_date=reference_date
    ):
        if int(qa.get("category", 0)) in exclude:
            continue
        ev_sessions = _evidence_session_set(qa.get("evidence"))
        if ev_sessions and ev_sessions <= allowed:
            kept_qa.append(qa)
    if not kept_qa:
        return None

    all_answers = [a for qa in kept_qa for a in qa["answer"]]
    return {
        "conversation_id": f'{record.get("sample_id", "")}@k{k}',
        "conversation": turns,
        "qa_pairs": kept_qa,
        "data_source": "locomo",
        "prefix_k": k,
        "question": "placeholder",
        "ground_truth": all_answers,
        "reference_date": reference_date,
    }


def build_prefix_rows(
    records: list[dict[str, Any]],
    k: int,
    *,
    exclude_categories: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Prefix rows for every raw record at depth ``k`` (drops empty ones)."""
    out: list[dict[str, Any]] = []
    for rec in records:
        row = make_prefix_row(rec, k, exclude_categories=exclude_categories)
        if row is not None:
            out.append(row)
    return out


def split_train_test(
    rows: list[dict[str, Any]],
    train_ratio: float = 0.8,
    seed: int = 42,
    *,
    full_test: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into train/test, deterministically by ``seed``.

    ``full_test=True`` overlays the full pool into the test split so evaluation
    numbers can be compared directly against external work (e.g. mem0 / LoCoMo
    paper) that report on all 10 conversations. In this mode train and test
    overlap by construction — the caller accepts the contamination tradeoff
    in exchange for apples-to-apples numbers with external baselines.
    """
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    cut = max(1, min(len(shuffled), int(len(shuffled) * train_ratio)))
    train = shuffled[:cut]
    test = list(shuffled) if full_test else shuffled[cut:]
    return train, test


def filter_qa_by_category(
    qa_pairs: list[dict[str, Any]],
    exclude_categories: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Drop QA entries whose ``category`` is in ``exclude_categories``.

    Default excludes nothing — callers explicitly pass {5} to align with the
    mem0 LoCoMo benchmark, which treats category 5 (adversarial) as unscorable.
    """
    if not exclude_categories:
        return list(qa_pairs)
    return [qa for qa in qa_pairs if int(qa.get("category", 0)) not in exclude_categories]


def expand_with_frozen_qa_subsets(
    rows: list[dict[str, Any]],
    repeat_n: int = DEFAULT_REPEAT_N,
    qa_sample_size: int = DEFAULT_QA_SAMPLE_SIZE,
    seed: int = 42,
    *,
    exclude_categories: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Generate ``repeat_n`` shallow copies of each row, each with a deterministically
    sampled QA subset frozen into ``row["qa_pairs"]``.

    Why: GRPO group-relative advantage assumes sibling rollouts compete on the SAME
    task. The default behavior (MemoryEnv._sample_qa with seed=None per env instance)
    gives each sibling a different random subset, so reward variance conflates task
    difficulty with policy quality. By freezing the subset per (conversation_id,
    repeat_id), all GRPO siblings of one prompt see the same questions, while the
    ``repeat_n`` copies still cover different subsets across epochs.

    ``exclude_categories`` filters QA before sampling — passes {5} to drop
    LoCoMo adversarial questions, mirroring the mem0 benchmark.

    Skip rules:
    * ``data_source == "longmemeval"`` (already 1-QA-per-record): no sub-sampling
    * ``len(qa_pairs) <= qa_sample_size`` or ``qa_sample_size <= 0``: keep all QAs
    """
    if repeat_n <= 0:
        raise ValueError(f"repeat_n must be positive, got {repeat_n}")

    expanded: list[dict[str, Any]] = []
    for row in rows:
        all_qa = filter_qa_by_category(
            row.get("qa_pairs", []) or [], exclude_categories
        )
        conv_id = str(row.get("conversation_id", ""))
        skip_sample = (
            row.get("data_source") == "longmemeval"
            or qa_sample_size <= 0
            or len(all_qa) <= qa_sample_size
        )
        for r in range(repeat_n):
            new_row = dict(row)
            new_row["repeat_id"] = r
            if skip_sample:
                # Detach the list reference so future readers can't accidentally
                # mutate the original row's qa_pairs through one of the copies.
                new_row["qa_pairs"] = list(all_qa)
            else:
                rng = random.Random(_stable_seed(conv_id, r, seed))
                new_row["qa_pairs"] = rng.sample(all_qa, qa_sample_size)
            expanded.append(new_row)
    return expanded


def register(rows_train: list[dict[str, Any]], rows_test: list[dict[str, Any]], name: str = DEFAULT_NAME):
    """Register splits to rllm DatasetRegistry. Imports rllm lazily so tests can run without it."""
    from rllm.data import DatasetRegistry  # type: ignore

    DatasetRegistry.register_dataset(name, rows_train, "train")
    DatasetRegistry.register_dataset(name, rows_test, "test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--name", type=str, default=DEFAULT_NAME)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument(
        "--full-test",
        action="store_true",
        help="Register the full 10-conversation pool as the test split "
             "(train is still sliced by --train-ratio). Use this to align "
             "with external baselines (mem0 / LoCoMo paper) that report on "
             "the entire dataset. train and test will overlap.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prefix-k",
        type=int,
        default=0,
        help="If >0, ALSO register a prefix-curriculum train split (方案 D / E1-1): "
             "each training conversation is truncated to its first k sessions and "
             "only QA whose evidence is fully inside those k sessions is kept. "
             "Registered under '--prefix-name' (default 'locomo_prefix_k{k}'), "
             "TRAIN-ONLY — its test split mirrors the full-length locomo test so "
             "eval stays full-conversation (背题监控). 0 disables.",
    )
    parser.add_argument(
        "--prefix-name",
        type=str,
        default="",
        help="Dataset name for the prefix train split; defaults to "
             "'locomo_prefix_k{prefix_k}'.",
    )
    parser.add_argument(
        "--legacy-expanded",
        action="store_true",
        help="ALSO register the legacy pre-materialized '<expanded-name>' split "
             "(one row per (conversation_id, repeat_id) with a frozen QA subset). "
             "OFF by default: RL now reads the plain '<name>/train' split and "
             "sub-samples QA dynamically per training step (see MemoryEnv._sample_qa "
             "+ rl.resample_patch), so the expanded split is no longer needed for "
             "training. Kept behind this flag for A/B against the old frozen path.",
    )
    parser.add_argument(
        "--repeat-n",
        type=int,
        default=DEFAULT_REPEAT_N,
        help="[--legacy-expanded only] number of QA-frozen copies per train row",
    )
    parser.add_argument(
        "--qa-sample-size",
        type=int,
        default=DEFAULT_QA_SAMPLE_SIZE,
        help="[--legacy-expanded only] QA subset size frozen per copy; 0 disables sub-sampling",
    )
    parser.add_argument(
        "--expanded-name",
        type=str,
        default=DEFAULT_EXPANDED_NAME,
        help="[--legacy-expanded only] dataset name for the expanded train split",
    )
    parser.add_argument(
        "--exclude-categories",
        type=str,
        default="5",
        help="[--legacy-expanded only] Comma-separated LoCoMo categories to drop "
             "from the expanded train split; aligned with mem0 benchmark (cat 5 = "
             "adversarial, unscorable). The plain train/test splits always keep all "
             "categories; the RL env drops these at sample time (env_args.exclude_categories).",
    )
    args = parser.parse_args()

    rows = parse_locomo_file(args.raw)
    train, test = split_train_test(
        rows, args.train_ratio, args.seed, full_test=args.full_test
    )
    register(train, test, name=args.name)
    overlap = " (full_test=True — train/test overlap)" if args.full_test else ""
    print(
        f"[prepare_locomo] {len(train)} train + {len(test)} test rows "
        f"registered as '{args.name}'{overlap}"
    )

    if args.prefix_k > 0:
        raw_records = json.loads(Path(args.raw).read_text(encoding="utf-8"))
        # Prefix rows are built from the SAME training conversations (by
        # conversation_id) so no test conversation leaks into the prefix train
        # pool. We match on sample_id since parse rows carry it as conversation_id.
        train_ids = {str(r.get("conversation_id", "")) for r in train}
        train_records = [
            rec for rec in raw_records
            if str(rec.get("sample_id", "")) in train_ids
        ]
        prefix_train = build_prefix_rows(train_records, args.prefix_k)
        prefix_name = args.prefix_name or f"locomo_prefix_k{args.prefix_k}"
        # TRAIN-ONLY dataset: test split mirrors the full-length locomo test so
        # held-out eval never sees a truncated conversation (背题监控 gap needs
        # the full-conversation number on both sides).
        register(prefix_train, test, name=prefix_name)
        n_qa = sum(len(r["qa_pairs"]) for r in prefix_train)
        print(
            f"[prepare_locomo] prefix k={args.prefix_k}: {len(prefix_train)} train "
            f"rows ({n_qa} QA total) registered as '{prefix_name}/train'; "
            f"test split = full-length '{args.name}' test ({len(test)} rows)"
        )

    if not args.legacy_expanded:
        return

    exclude_set: set[int] = set()
    if args.exclude_categories.strip():
        for tok in args.exclude_categories.split(","):
            tok = tok.strip()
            if tok:
                exclude_set.add(int(tok))

    # Legacy expanded split: one row per (conversation_id, repeat_id), with a
    # frozen QA subset so all GRPO siblings of the same prompt answer identical
    # questions. Superseded by dynamic per-step sampling; kept for A/B.
    expanded_train = expand_with_frozen_qa_subsets(
        train,
        repeat_n=args.repeat_n,
        qa_sample_size=args.qa_sample_size,
        seed=args.seed,
        exclude_categories=exclude_set or None,
    )
    from rllm.data import DatasetRegistry  # type: ignore

    DatasetRegistry.register_dataset(args.expanded_name, expanded_train, "train")
    DatasetRegistry.register_dataset(args.expanded_name, test, "test")
    print(
        f"[prepare_locomo] expanded {len(expanded_train)} train rows "
        f"(repeat_n={args.repeat_n}, qa_sample_size={args.qa_sample_size}) "
        f"+ {len(test)} test rows registered as '{args.expanded_name}'"
    )


if __name__ == "__main__":
    main()
