"""Mean next-token entropy of a checkpoint at T=1.0 (RL-readiness signal).

The SFT-checkpoint-selection brief: RL's ceiling is ~ a function of the starting
policy entropy (R = -a*exp(H) + b). A low-entropy (over-confident) SFT
checkpoint caps GRPO no matter how high its greedy accuracy. So we measure mean
per-token entropy on held-out probe prompts under the RL sampling temperature
(T=1.0) and PREFER HIGHER entropy among gate survivors.

Approximation: vLLM returns the top-N logprobs per generated position (not the
full vocab). We estimate entropy as the partial sum H ~ -sum(p_i * log p_i) over
the returned top-N tokens (a LOWER BOUND on the true entropy) and also report the
mean probability mass covered by the top-N (coverage), so the approximation
quality is visible. For RANKING checkpoints this is sound: a sharp low-entropy
policy has near-1 coverage and an accurate estimate, so it can't be mistaken for
high-entropy; a flat policy is under-estimated, which is conservative for the
"prefer high entropy" rule.

Probe prompts come from the held-out SFT val parquet (split_train_val.py output):
each row's messages truncated to just before its final assistant turn, so the
model regenerates the assistant target and we measure the entropy of THAT under
T=1.0. Uses the chat/completions API with logprobs=True (SFT data is already in
chat form, so no local tokenizer / chat-template apply is needed).

Usage:
    python -m uni_mem.sft.entropy_probe \
        --base-url http://localhost:9001/v1 --model qwen3-4b \
        --prompts-parquet outputs/sft/sft_r02_val.parquet \
        --num-prompts 64 --max-tokens 128 --temperature 1.0 --top-logprobs 20 [--json]

Emits mean_entropy (higher = more exploration headroom), mean_coverage
(approximation quality), and counts. Env OPENAI_API_KEY is used if --api-key is
omitted; for a local vLLM any non-empty value works (it is not validated).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def _load_probe_prompts(parquet: Path, messages_col: str, num_prompts: int) -> list[list[dict]]:
    """Read the val parquet and return each row's messages truncated to the
    context BEFORE its final assistant turn (the model regenerates that turn)."""
    import pandas as pd  # lazy: not needed for --help

    df = pd.read_parquet(parquet)
    if messages_col not in df.columns:
        raise SystemExit(
            f"[entropy] column {messages_col!r} not in parquet (have {list(df.columns)})"
        )
    prompts: list[list[dict]] = []
    for raw in df[messages_col].tolist():
        msgs = _coerce_messages(raw)
        if not msgs:
            continue
        # Truncate to just before the LAST assistant turn so the model generates it.
        last_asst = max(
            (i for i, m in enumerate(msgs) if str(m.get("role")) == "assistant"),
            default=-1,
        )
        ctx = msgs[:last_asst] if last_asst > 0 else msgs
        if ctx:
            prompts.append(ctx)
        if len(prompts) >= num_prompts:
            break
    if not prompts:
        raise SystemExit("[entropy] no usable probe prompts extracted from parquet")
    return prompts


def _coerce_messages(raw: Any) -> list[dict]:
    """Normalize a parquet cell into a list[{role, content}] dict list."""
    seq = raw.tolist() if hasattr(raw, "tolist") else raw
    if isinstance(seq, str):
        try:
            seq = json.loads(seq)
        except ValueError:
            return []
    out: list[dict] = []
    for m in seq or []:
        md = dict(m) if isinstance(m, dict) else None
        if md and "role" in md:
            out.append({"role": str(md.get("role")), "content": md.get("content", "")})
    return out


def _position_entropy(top_logprobs: list[Any]) -> tuple[float, float]:
    """(entropy_lower_bound, covered_prob_mass) from one position's top-N logprobs.

    Each entry has a ``.logprob`` (natural log). Partial-sum entropy over the
    returned tokens; coverage is the summed probability mass of those tokens.
    """
    h = 0.0
    cov = 0.0
    for t in top_logprobs:
        lp = float(getattr(t, "logprob", None) if not isinstance(t, dict) else t["logprob"])
        p = math.exp(lp)
        cov += p
        h -= p * lp
    return h, cov


def _probe_one(client: Any, model: str, messages: list[dict], max_tokens: int,
               temperature: float, top_logprobs: int) -> tuple[float, float, int]:
    """Return (sum_entropy, sum_coverage, n_positions) for one probe prompt."""
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=1.0,
        logprobs=True,
        top_logprobs=top_logprobs,
    )
    content = resp.choices[0].logprobs.content if resp.choices[0].logprobs else None
    if not content:
        return 0.0, 0.0, 0
    sum_h = sum_cov = 0.0
    n = 0
    for pos in content:
        tl = getattr(pos, "top_logprobs", None) or []
        if not tl:
            continue
        h, cov = _position_entropy(tl)
        sum_h += h
        sum_cov += cov
        n += 1
    return sum_h, sum_cov, n


def compute(base_url: str, api_key: str, model: str, prompts: list[list[dict]],
            max_tokens: int, temperature: float, top_logprobs: int,
            concurrency: int) -> dict:
    from openai import OpenAI  # lazy: not needed for --help

    client = OpenAI(base_url=base_url, api_key=api_key or "dummy")
    tot_h = tot_cov = 0.0
    tot_pos = 0
    ok = fail = 0

    def _run(msgs: list[dict]):
        return _probe_one(client, model, msgs, max_tokens, temperature, top_logprobs)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = {ex.submit(_run, m): i for i, m in enumerate(prompts)}
        for fut in as_completed(futs):
            try:
                sh, sc, n = fut.result()
            except Exception as e:  # noqa: BLE001 — one bad probe shouldn't kill the sweep
                fail += 1
                print(f"[entropy] probe {futs[fut]} failed: {e}", file=sys.stderr)
                continue
            ok += 1
            tot_h += sh
            tot_cov += sc
            tot_pos += n

    return {
        "mean_entropy": (tot_h / tot_pos) if tot_pos else None,
        "mean_coverage": (tot_cov / tot_pos) if tot_pos else None,
        "n_positions": tot_pos,
        "n_prompts_ok": ok,
        "n_prompts_failed": fail,
        "temperature": temperature,
        "top_logprobs": top_logprobs,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Mean next-token entropy of a served checkpoint at T=1.0 (RL-readiness)."
    )
    p.add_argument("--base-url", required=True, help="vLLM OpenAI-compatible base url (e.g. http://localhost:9001/v1).")
    p.add_argument("--model", required=True, help="Served model name.")
    p.add_argument("--prompts-parquet", type=Path, required=True, help="Held-out val parquet (split_train_val output).")
    p.add_argument("--messages-col", default="messages", help="Parquet column holding the message list.")
    p.add_argument("--api-key", default=None, help="Defaults to $OPENAI_API_KEY; any value works for local vLLM.")
    p.add_argument("--num-prompts", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=1.0, help="RL sampling temperature; keep 1.0.")
    p.add_argument("--top-logprobs", type=int, default=20, help="top-N logprobs per position for the entropy estimate.")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON only.")
    args = p.parse_args(argv)

    prompts = _load_probe_prompts(args.prompts_parquet, args.messages_col, args.num_prompts)
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "dummy")
    res = compute(
        args.base_url, api_key, args.model, prompts,
        args.max_tokens, args.temperature, args.top_logprobs, args.concurrency,
    )

    if args.json:
        print(json.dumps(res, ensure_ascii=False))
        return 0

    me = res["mean_entropy"]
    mc = res["mean_coverage"]
    print(f"mean_entropy  = {me:.4f} nats  (higher = more exploration headroom)" if me is not None else "mean_entropy  = NA")
    print(f"mean_coverage = {mc:.4f}  (top-{args.top_logprobs} prob mass; ~1.0 = sharp/low-entropy, accurate estimate)" if mc is not None else "mean_coverage = NA")
    print(f"positions={res['n_positions']} prompts_ok={res['n_prompts_ok']} failed={res['n_prompts_failed']} T={res['temperature']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
