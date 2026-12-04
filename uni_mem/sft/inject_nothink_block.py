"""Bake the Qwen3 empty-think block into SFT rows so SFT matches no-think RL / eval.

Why: ``RLLMSFTDataset`` renders with ``ChatTemplateParser.get_parser(tokenizer)``
(``disable_thinking=False``), so SFT sees bare ``<|im_start|>assistant\\n<tool_call>…``.
RL / eval with ``disable_thinking=True`` render EVERY assistant turn (history and the
generation prefix) as ``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n<tool_call>…``.
This script prepends that block to every assistant message's content, so the default
parser reproduces the no-think rendering byte for byte.

The block is never hand-written: it is derived from the box's own parser as
``p_nothink.assistant_token - p_raw.assistant_token``. Before anything is written,
every message is checked::

    p_raw.parse([new_msg]) == p_nothink.parse([old_msg])

and every assistant message is checked for a token merge across the block / content
boundary. Any failure exits non-zero and writes nothing.

Rows whose assistant content already carries a literal ``<think>`` / ``</think>``
(teacher reasoning headings leaking into the content) are dropped whole — adding the
empty block in front would teach "empty block, then a reasoning section".

    PYTHONPATH=. python -m uni_mem.sft.inject_nothink_block \
        --input  <D>/data/sft_r02_train.parquet \
        --output <D>/data_nothink/sft_r02_train_nothink.parquet \
        --tokenizer-path /home/ma-user/work/zenglingan/model_zoom/hf_cache/Qwen3-8B \
        [--max-length 16336] [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

MANIFEST_FILENAME = "harness.json"
_THINK_TAGS = ("<think>", "</think>")


class VerifyError(RuntimeError):
    """A conversion invariant failed; nothing must be written."""


# ------------------------------------------------------------------ block


def derive_block(p_raw: Any, p_nt: Any) -> str:
    """The empty-think block, taken from the parser itself (never hand-written)."""
    for p in (p_raw, p_nt):
        if "qwen" not in type(p).__name__.lower():
            raise VerifyError(
                f"expected a Qwen chat parser, got {type(p).__name__}; the no-think "
                "block is only defined for Qwen"
            )
    if not p_nt.assistant_token.startswith(p_raw.assistant_token):
        raise VerifyError(
            f"no-think assistant_token {p_nt.assistant_token!r} does not extend the "
            f"raw one {p_raw.assistant_token!r}"
        )
    block = p_nt.assistant_token[len(p_raw.assistant_token):]
    if not block:
        raise VerifyError("disable_thinking=True adds no block on this parser")
    if not p_nt.generation_prompt.endswith(block):
        raise VerifyError("no-think generation prompt does not end with the block")
    return block


# ------------------------------------------------------------------ transform


def split_block(content: str, block: str) -> tuple[bool, str]:
    """(already_has_block, body)."""
    if content.startswith(block):
        return True, content[len(block):]
    return False, content


def row_has_literal_think(messages: list[dict], block: str) -> bool:
    """True if any assistant body (block prefix excluded) carries a think tag."""
    for m in messages:
        if m.get("role") != "assistant":
            continue
        _, body = split_block(str(m.get("content", "")), block)
        if any(t in body for t in _THINK_TAGS):
            return True
    return False


def inject_row(messages: list[dict], block: str) -> list[dict]:
    """Prepend the block to every assistant message that lacks it. Other roles and
    extra message keys are untouched."""
    out: list[dict] = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "assistant":
            has, _ = split_block(str(m.get("content", "")), block)
            if not has:
                m["content"] = block + str(m.get("content", ""))
        out.append(m)
    return out


# ------------------------------------------------------------------ verify


def verify_row(old: list[dict], new: list[dict], p_raw: Any, p_nt: Any,
               tokenizer: Any, block: str) -> None:
    """Raise VerifyError unless `new` under the raw parser == `old` under no-think."""
    if len(old) != len(new):
        raise VerifyError("message count changed")
    for k, (o, n) in enumerate(zip(old, new)):
        want = p_nt.parse([o])
        got = p_raw.parse([n])
        if want != got:
            raise VerifyError(
                f"render mismatch at message {k} (role={o.get('role')}):\n"
                f"  raw-parser(new) = {got[:300]!r}\n  nothink-parser(old) = {want[:300]!r}"
            )
        if o.get("role") != "assistant":
            continue
        # no token merge across the block / content boundary
        prefix = p_raw.assistant_token + block
        if not got.startswith(prefix):
            raise VerifyError(f"assistant render at message {k} does not start with prefix")
        whole = tokenizer.encode(got, add_special_tokens=False)
        split = (tokenizer.encode(prefix, add_special_tokens=False)
                 + tokenizer.encode(got[len(prefix):], add_special_tokens=False))
        if whole != split:
            raise VerifyError(
                f"token merge across block/content boundary at message {k}: "
                f"whole={whole[:12]} split={split[:12]}"
            )


def render_len(messages: list[dict], parser: Any, tokenizer: Any) -> int:
    """Per-message render token total (approximates the trainer's cumulative length)."""
    return sum(len(tokenizer.encode(parser.parse([m]), add_special_tokens=False))
               for m in messages)


def _pct(xs: list[int], q: float) -> int:
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))] if s else 0


# ------------------------------------------------------------------ core


def convert_messages_column(
    all_messages: list[list[dict]], p_raw: Any, p_nt: Any, tokenizer: Any,
    max_length: int | None = None,
) -> dict:
    """Convert every row. Returns ``{"keep": [idx...], "new": {idx: messages},
    "dropped": [idx...], "stats": {...}}``. Raises VerifyError on any failed check."""
    block = derive_block(p_raw, p_nt)
    keep: list[int] = []
    new: dict[int, list[dict]] = {}
    dropped: list[int] = []
    already = 0
    old_lens: list[int] = []
    new_lens: list[int] = []
    for i, msgs in enumerate(all_messages):
        msgs = [dict(m) for m in msgs]
        if row_has_literal_think(msgs, block):
            dropped.append(i)
            continue
        converted = inject_row(msgs, block)
        if converted == msgs:
            already += 1
        verify_row(msgs if not _all_have_block(msgs, block) else _strip_block(msgs, block),
                   converted, p_raw, p_nt, tokenizer, block)
        keep.append(i)
        new[i] = converted
        old_lens.append(render_len(_strip_block(msgs, block), p_raw, tokenizer))
        new_lens.append(render_len(converted, p_raw, tokenizer))
    stats = {
        "rows_in": len(all_messages), "rows_out": len(keep), "rows_dropped": len(dropped),
        "rows_already_converted": already,
        "tokens_old_p50": _pct(old_lens, 0.5), "tokens_new_p50": _pct(new_lens, 0.5),
        "tokens_new_p90": _pct(new_lens, 0.9), "tokens_new_p99": _pct(new_lens, 0.99),
        "tokens_new_max": max(new_lens, default=0),
        "tokens_added_total": sum(new_lens) - sum(old_lens),
    }
    if max_length is not None:
        stats["rows_over_max_length"] = sum(1 for n in new_lens if n > max_length)
        stats["max_length"] = max_length
    return {"keep": keep, "new": new, "dropped": dropped, "stats": stats, "block": block}


def _all_have_block(msgs: list[dict], block: str) -> bool:
    a = [m for m in msgs if m.get("role") == "assistant"]
    return bool(a) and all(str(m.get("content", "")).startswith(block) for m in a)


def _strip_block(msgs: list[dict], block: str) -> list[dict]:
    """The original (pre-injection) view of a row, for verification of re-runs."""
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("role") == "assistant":
            _, body = split_block(str(m.get("content", "")), block)
            m["content"] = body
        out.append(m)
    return out


# ------------------------------------------------------------------ io


def _find_manifest(src: Path) -> Path | None:
    for d in (src.parent, src.parent.parent):
        f = d / MANIFEST_FILENAME
        if f.exists():
            return f
    return None


def _md5(path: str) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokenizer-path", required=True)
    p.add_argument("--max-length", type=int, default=16336,
                   help="Report rows whose rendered length exceeds this (default 16336).")
    p.add_argument("--dry-run", action="store_true",
                   help="Verify and print stats / a sample; write nothing.")
    args = p.parse_args(argv)

    import inspect

    import pandas as pd
    from transformers import AutoTokenizer  # type: ignore
    from rllm.parser import ChatTemplateParser  # type: ignore

    tok = AutoTokenizer.from_pretrained(args.tokenizer_path)
    p_raw = ChatTemplateParser.get_parser(tok)
    p_nt = ChatTemplateParser.get_parser(tok, disable_thinking=True)
    block = derive_block(p_raw, p_nt)
    parser_file = inspect.getfile(type(p_raw))
    ids = tok.encode(block, add_special_tokens=False)
    print(f"[inject] parser={type(p_raw).__name__} file={parser_file} md5={_md5(parser_file)}")
    print(f"[inject] block={block!r} ids={ids}")

    df = pd.read_parquet(args.input)
    if "messages" not in df.columns:
        raise SystemExit(f"[inject] {args.input} has no 'messages' column: {list(df.columns)}")
    all_messages = [[dict(m) for m in ms] for ms in df["messages"]]
    try:
        res = convert_messages_column(all_messages, p_raw, p_nt, tok, args.max_length)
    except VerifyError as e:
        print(f"[inject] VERIFY FAILED, nothing written:\n{e}", file=sys.stderr)
        return 2
    st = res["stats"]
    print(f"[inject] {args.input}: {json.dumps(st, ensure_ascii=False)}")
    if res["dropped"]:
        print(f"[inject] dropped rows (literal think tag): {res['dropped']}")
    if not res["keep"]:
        raise SystemExit("[inject] every row was dropped; refusing to write an empty file")

    sample = res["new"][res["keep"][0]]
    print("[inject] sample render (row %d):\n%s" % (
        res["keep"][0], "".join(p_raw.parse([m]) for m in sample)[:900]))
    if args.dry_run:
        print("[inject] dry-run: all checks passed, nothing written")
        return 0

    out_df = df.iloc[res["keep"]].copy().reset_index(drop=True)
    out_df["messages"] = [res["new"][i] for i in res["keep"]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.output, index=False)

    meta = {
        "input": str(args.input), "output": str(args.output),
        "block": block, "block_ids": ids, "tokenizer_path": args.tokenizer_path,
        "parser_class": type(p_raw).__name__, "parser_file": parser_file,
        "parser_md5": _md5(parser_file), "dropped_row_indices": res["dropped"],
        "stats": st,
    }
    side = args.output.with_suffix(args.output.suffix + ".nothink.json")
    side.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    dst = args.output.parent / MANIFEST_FILENAME
    if not dst.exists():
        src = _find_manifest(args.input)
        if src is not None:
            shutil.copyfile(src, dst)
            print(f"[inject] copied {src} -> {dst}")
        else:
            print("[inject] WARN: no harness.json beside input or its parent; none copied")
    print(f"[inject] wrote {args.output} rows={len(out_df)} (+ {side.name})")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
