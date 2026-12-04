"""Eval CLI with a PLUGGABLE policy transport — the driver for cross-model
memory-manager comparisons.

Why this exists
===============
``run_eval`` drives the policy through rllm's ``OpenAIEngine`` with a LOCAL
tokenizer, which routes generation through ``/v1/completions`` so the workflow
can parse the verbatim decode (``<tool_call>`` blocks intact). That is mandatory
for RL-shaped rollout and works against a local vLLM — but many relays serve
``/v1/chat/completions`` ONLY. (Measured 2026-08-05: a relay returned
``model_not_supported ... for OpenAI compatibility mode`` on /completions for
every Qwen model it happily served over /chat/completions.) So a relay-hosted
model simply cannot be driven by ``run_eval``.

The other half already exists: ``sft/teacher_rollout.run_eval_episode_async``
drives the SAME env / harness / answerer / judge / report path over a plain
``messages`` + native-``tools`` chat client, no tokenizer. What was missing is a
single entry where both live behind one flag, so a comparison matrix can hold
EVERY other axis byte-identical across arms.

    --policy-transport vllm_completions   (default)  local vLLM  -> run_eval's engine
    --policy-transport openai_chat                   relay chat  -> teacher_rollout

Everything after the rollout — run_id recovery, the mem0-aligned pass, the LLM
judge, report writing, manifests — is shared verbatim between the two branches
and imported from ``legacy_runner`` / ``run_eval``, so an arm cannot silently
diverge in scoring.

Explicit endpoints (why the guards are strict)
==============================================
Three independent LLM roles are in play — policy, answerer, judge — and their
clients ALL fall back to the same ``$OPENAI_BASE_URL`` / ``$OPENAI_API_KEY``
pair. With three roles pointing at potentially three endpoints, that fallback is
a silent-corruption hazard rather than a convenience: an answerer that lands on
the wrong host doesn't crash, it just zeroes the reward, and a judge that lands
on the wrong host scores every record WRONG while the report still renders
normally. So endpoints must be named on the command line (``--allow-env-fallback``
opts back into the old behavior), and the resolved config is printed AND probed
before any rollout spends money.

Run (relay-hosted policy):
    python -m uni_mem.eval.run_eval_api --policy-transport openai_chat \
      --policy-base-url https://relay/v1 --policy-model qwen3-30b-a3b --policy-api-key ... \
      --policy-extra-body '{"enable_thinking": false}' \
      --answerer-base-url ... --answerer-api-key ... --judge-base-url ... --judge-api-key ...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from uni_mem.eval import legacy_runner as legacy
from uni_mem.eval import run_eval as vllm_driver
from uni_mem.utils.logging_setup import configure_eval_logging

logger = logging.getLogger(__name__)

VLLM_COMPLETIONS = "vllm_completions"
OPENAI_CHAT = "openai_chat"


# ------------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    """``legacy_runner``'s full eval parser + the transport / endpoint flags.

    EXTENDS rather than copies: ``run_eval_teacher`` took the copy route and fell
    behind on ``--search-limit-mode`` / ``--max-searches-per-event`` (both
    required by v2_2), which is exactly the drift this avoids. Every knob
    ``run_eval`` understands is therefore available here with identical defaults.
    """
    p = legacy.build_parser()
    p.description = (
        "Run evaluation with a pluggable policy transport (local vLLM completions "
        "or an OpenAI-compatible chat relay), sharing one env/answerer/judge/report path."
    )

    g = p.add_argument_group("policy transport")
    g.add_argument("--policy-transport", choices=[VLLM_COMPLETIONS, OPENAI_CHAT],
                   default=VLLM_COMPLETIONS,
                   help=f"'{VLLM_COMPLETIONS}' (DEFAULT) drives the policy through rllm's "
                        f"OpenAIEngine + a LOCAL tokenizer via /v1/completions — use for a "
                        f"local vLLM checkpoint (needs --tokenizer-path / --vllm-*). "
                        f"'{OPENAI_CHAT}' drives it as a plain chat client with native tool "
                        f"calling and NO tokenizer — the only option for a relay that serves "
                        f"chat/completions only (needs --policy-base-url / --policy-model).")
    g.add_argument("--policy-base-url", default=None,
                   help=f"OpenAI-compatible endpoint for the policy ({OPENAI_CHAT} only). "
                        f"Required — no $OPENAI_BASE_URL fallback.")
    g.add_argument("--policy-model", default=None,
                   help=f"Model name sent to the policy endpoint ({OPENAI_CHAT} only).")
    g.add_argument("--policy-api-key", default=None,
                   help=f"API key for the policy endpoint ({OPENAI_CHAT} only).")
    g.add_argument("--policy-temperature", type=float, default=0.0,
                   help="Policy sampling temperature; 0.0 = deterministic eval. "
                        f"({OPENAI_CHAT} only; the {VLLM_COMPLETIONS} path uses --temperature.)")
    g.add_argument("--policy-max-tokens", type=int, default=1024,
                   help="max_tokens per policy chat completion (one think+tool_call turn). "
                        f"({OPENAI_CHAT} only.)")
    g.add_argument("--policy-retries", type=int, default=3,
                   help="Client-side FAST retry budget for a failed policy chat call "
                        "(short backoff). A sustained outage is handled by "
                        "--policy-turn-retries below.")
    g.add_argument("--policy-timeout", type=float, default=120.0,
                   help="Per-request timeout (s) for one policy chat call. Raised above "
                        "the SDK's 60s default because a relay can intermittently stall on "
                        "first byte; the resulting APITimeoutError IS retried (transient), "
                        "but each stall burns the whole timeout, so too small a value only "
                        "wastes wall clock.")
    g.add_argument("--policy-turn-retries", type=int, default=5,
                   help="Episode-level retry budget for a TRANSIENT policy failure that "
                        "survived --policy-retries. policy.chat is a pure read before "
                        "env.step, so replaying a turn is idempotent — this lets a long "
                        "episode ride out a multi-minute relay outage instead of aborting "
                        "mid-ingest. A PERMANENT 4xx is never retried. 0 disables.")
    g.add_argument("--policy-turn-backoff-base", type=float, default=5.0,
                   help="Base seconds for the episode-level transient-retry backoff.")
    g.add_argument("--policy-turn-backoff-cap", type=float, default=60.0,
                   help="Max seconds per episode-level transient-retry backoff step.")
    g.add_argument("--max-assistant-turns", type=int, default=-1,
                   help=f"Hard cap on TOTAL policy turns per episode ({OPENAI_CHAT} only; "
                        "ingest + query events SHARE this budget). -1 (default) follows "
                        "--max-steps so it never trips before a full conversation finishes; "
                        "a LoCoMo episode has hundreds of events, so a low value would "
                        "force-finish mid-ingest and evaluate a half-built store.")

    e = p.add_argument_group("vendor request fields (extra_body)")
    _EB_HELP = (
        "JSON object merged into the request body for the %s endpoint (the OpenAI "
        "SDK's extra_body). MUST be per-endpoint: a relay-served Qwen3-30B-A3B "
        "REQUIRES '{\"enable_thinking\": false}' for non-streaming calls, while an "
        "OpenAI model 400s on that exact field. Omit for a plain OpenAI endpoint."
    )
    e.add_argument("--policy-extra-body", default=None, help=_EB_HELP % "policy")
    e.add_argument("--answerer-extra-body", default=None, help=_EB_HELP % "answerer")
    e.add_argument("--judge-extra-body", default=None, help=_EB_HELP % "judge")

    p.add_argument("--allow-env-fallback", action="store_true",
                   help="Permit answerer/judge endpoints to fall back to $OPENAI_BASE_URL / "
                        "$OPENAI_API_KEY. OFF by default: with three roles sharing one env "
                        "pair, an implicit default sends one of them to the wrong host, and "
                        "for the answerer/judge that does not crash — it silently zeroes the "
                        "reward / scores everything WRONG.")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse, then resolve the three ``--*-extra-body`` JSON strings into dicts.

    Parsing here (not at use site) means a typo fails at startup rather than on
    the first API call, deep into a paid rollout.
    """
    args = build_parser().parse_args(argv)
    for role in ("policy", "answerer", "judge"):
        setattr(args, f"{role}_extra_body",
                _parse_extra_body(getattr(args, f"{role}_extra_body"), role))
    return args


def _parse_extra_body(raw: str | None, role: str) -> dict | None:
    """``None``/empty → None; otherwise a JSON OBJECT. Anything else exits."""
    if raw is None or not str(raw).strip():
        return None
    try:
        val = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"[run_eval_api] --{role}-extra-body is not valid JSON: {exc}\n"
            f"  got: {raw!r}\n"
            f"  example: --{role}-extra-body '{{\"enable_thinking\": false}}'"
        ) from exc
    if not isinstance(val, dict):
        raise SystemExit(
            f"[run_eval_api] --{role}-extra-body must be a JSON OBJECT, got "
            f"{type(val).__name__}: {raw!r}"
        )
    return val


# --------------------------------------------------------------------- guards


def require_explicit_endpoints(args: argparse.Namespace) -> None:
    """Fail at startup listing EVERY missing endpoint at once.

    One error naming all gaps beats discovering them one relaunch at a time.
    Mirrors ``generate_sft_data_api._require_explicit_endpoints``.
    """
    missing: list[str] = []

    if args.policy_transport == OPENAI_CHAT:
        if not args.policy_base_url:
            missing.append("--policy-base-url     (the endpoint serving --policy-model)")
        if not args.policy_model:
            missing.append("--policy-model        (e.g. qwen3-30b-a3b)")
        if not args.policy_api_key:
            missing.append("--policy-api-key")
    else:
        if not args.tokenizer_path:
            missing.append(
                f"--tokenizer-path      (required for --policy-transport {VLLM_COMPLETIONS}; "
                "the engine applies the chat template locally)"
            )

    if not args.allow_env_fallback:
        if getattr(args, "external_answerer", False) or getattr(args, "mem0_aligned_pass", False):
            if not args.answerer_base_url:
                missing.append("--answerer-base-url   (the endpoint serving --answerer-model)")
            if not args.answerer_api_key:
                missing.append("--answerer-api-key")
        if getattr(args, "judge", "none") != "none":
            if not args.judge_base_url:
                missing.append("--judge-base-url      (the endpoint serving --judge-model)")
            if not args.judge_api_key:
                missing.append("--judge-api-key")

    if missing:
        raise SystemExit(
            "[run_eval_api] missing required endpoint arguments:\n"
            + "\n".join(f"    {m}" for m in missing)
            + "\n  These are REQUIRED rather than defaulted from $OPENAI_BASE_URL / "
              "$OPENAI_API_KEY.\n"
              "  Policy, answerer and judge are three separate roles sharing one pair of\n"
              "  fallback env vars, so an implicit default silently sends one of them to the\n"
              "  wrong host. For the answerer that zeroes the reward; for the judge it scores\n"
              "  every record WRONG — both while the report still renders normally.\n"
              "  Pass --allow-env-fallback to opt into env defaults for answerer/judge."
        )

    # Not fatal, but a passed tokenizer on the chat path means someone expects
    # local templating that will not happen — say so rather than ignore it.
    if args.policy_transport == OPENAI_CHAT and args.tokenizer_path:
        logger.warning(
            "--tokenizer-path=%s is IGNORED with --policy-transport %s (the endpoint "
            "tokenizes server-side; no chat template is applied locally).",
            args.tokenizer_path, OPENAI_CHAT,
        )


def _mask(key: str | None) -> str:
    if not key:
        return "(unset->env)"
    return key[:6] + "…" if len(key) > 6 else "***"


def log_resolved_config(args: argparse.Namespace, built: Any) -> None:
    """Print what each role WILL actually use, before any money is spent.

    Together with the preflight (which really calls each endpoint) and
    ``run_config.json`` (which archives the parsed args), this closes the loop on
    "was the flag I passed actually used": declared -> probed -> archived.
    """
    import os

    def _url(explicit: str | None) -> str:
        return explicit or f"$OPENAI_BASE_URL={os.environ.get('OPENAI_BASE_URL') or '(unset)'}"

    lines = ["", "=" * 78, "RESOLVED CONFIG (what each role will actually use)", "=" * 78]
    if args.policy_transport == OPENAI_CHAT:
        lines.append(
            f"  policy    [{OPENAI_CHAT}] model={args.policy_model} url={args.policy_base_url} "
            f"key={_mask(args.policy_api_key)} temp={args.policy_temperature} "
            f"max_tokens={args.policy_max_tokens} extra_body={args.policy_extra_body}"
        )
    else:
        lines.append(
            f"  policy    [{VLLM_COMPLETIONS}] model={args.vllm_model} url={args.vllm_base_url} "
            f"tokenizer={args.tokenizer_path} temp={args.temperature} "
            f"max_prompt={args.max_prompt_length} max_resp={args.max_response_length}"
        )
    lines.append(
        f"  answerer  {'external' if args.external_answerer else 'SELF (no external answerer)'} "
        f"model={args.answerer_model} url={_url(args.answerer_base_url)} "
        f"key={_mask(args.answerer_api_key)} max_tokens={args.answerer_max_tokens} "
        f"extra_body={args.answerer_extra_body}"
    )
    lines.append(
        f"  judge     {args.judge} model={args.judge_model} mode={args.judge_mode} "
        f"url={_url(args.judge_base_url)} key={_mask(args.judge_api_key)} "
        f"extra_body={args.judge_extra_body}"
    )
    lines.append(
        f"  embedder  model={args.embedder_model} dims={args.embedder_dims} "
        f"collection={args.collection_name} "
        f"($EMBEDDING_BASE_URL={os.environ.get('EMBEDDING_BASE_URL') or '(unset)'}) "
        f"mem0_config={args.mem0_config}"
    )
    man = built.manifest()
    lines.append(
        f"  harness   version={man['version']} spec_hash={man['spec_hash'][:8]} "
        f"(all arms of a comparison MUST show the same spec_hash)"
    )
    lines.append(
        f"  env       chunk={args.ingestion_chunk_size} event_steps={args.max_event_steps} "
        f"search={args.agentic_search_limit}/{args.agentic_query_search_limit} "
        f"limit_mode={args.search_limit_mode} "
        f"max_searches/event={args.max_searches_per_event} "
        f"recent={args.recent_dialogue}/k={args.recent_dialogue_k}"
    )
    lines.append("=" * 78)
    for ln in lines:
        logger.info("%s", ln)


# ------------------------------------------------------------------- wiring


def runtime_overrides_from_args(args: argparse.Namespace) -> dict:
    """Env knobs realized from the CLI — the SINGLE source for BOTH transports.

    Shared so the two rollout branches can never disagree about the environment:
    an A/B across transports is only meaningful if every env knob is byte-equal.
    Verbatim port of ``run_eval._build_workflow_engine``'s block, including the
    ``is not None`` conditional injection for the v2_2+ knobs (threading a
    baseline default there would clobber the spec value).
    """
    overrides = {
        "max_steps": args.max_steps,
        "ingestion_chunk_size": None if args.ingestion_chunk_size <= 0 else args.ingestion_chunk_size,
        "max_event_steps": args.max_event_steps,
        "max_consecutive_invalid_actions": args.max_consecutive_invalid,
        "max_consecutive_duplicate_search": args.max_consecutive_duplicate_search,
        "max_event_output_tokens": legacy._resolve_max_event_output_tokens(args),
        "agentic_search_limit": args.agentic_search_limit,
        "agentic_query_search_limit": args.agentic_query_search_limit,
        "agentic_search_max_limit": args.agentic_search_max_limit,
        "strict_agentic_protocol": not args.no_strict_agentic_protocol,
        "recent_dialogue_mode": args.recent_dialogue,
        "recent_dialogue_k": args.recent_dialogue_k,
        "memory_id_alias": getattr(args, "memory_id_alias", True),
    }
    if getattr(args, "search_limit_mode", None) is not None:
        overrides["search_limit_mode"] = args.search_limit_mode
    if getattr(args, "max_searches_per_event", None) is not None:
        overrides["max_searches_per_event"] = int(args.max_searches_per_event)
    return overrides


def build_answerer(args: argparse.Namespace, *, memory_time_field: str) -> Any:
    """Frozen ExternalAnswerer (T=0) with this run's endpoint + extra_body.

    ``memory_time_field`` is load-bearing: "updated_at" for the agentic pass
    (agent stores expose updated_at on search dicts), "created_at" for the
    mem0-aligned pass. Same split as ``run_eval._answerer_from_args``, which this
    cannot simply call because that helper predates ``extra_body``.
    """
    from uni_mem.utils.external_answerer import ExternalAnswerer

    return ExternalAnswerer(
        model=args.answerer_model,
        api_key=args.answerer_api_key,
        base_url=args.answerer_base_url,
        temperature=0.0,
        max_retries=args.answerer_max_retries,
        backoff_initial=args.answerer_backoff_initial,
        backoff_max=args.answerer_backoff_max,
        timeout=args.answerer_timeout,
        max_tokens=args.answerer_max_tokens,
        strict_unknown_fallback=args.answerer_strict_unknown_fallback,
        memory_time_field=memory_time_field,
        answerer_prompt=getattr(args, "answerer_prompt", "default"),
        content_filter_max_retries=args.answerer_content_filter_retries,
        extra_body=args.answerer_extra_body,
    )


def build_chat_harness(args: argparse.Namespace, answerer: Any) -> Any:
    """Project the harness for the chat transport (mode='eval').

    Identical projection to the vLLM branch — same version, same
    ``runtime_overrides``, same reward overrides — so the two differ ONLY in how
    model turns are obtained.
    """
    from uni_mem.harness.builder import build_harness

    return build_harness(
        args.harness_version,
        mode="eval",
        answerer=answerer,
        fewshot=getattr(args, "fewshot_examples", False),
        reward_overrides={
            "exclude_categories": legacy._parse_exclude_categories(args.exclude_categories)
        },
        runtime_overrides=runtime_overrides_from_args(args),
    )


def build_chat_policy(args: argparse.Namespace) -> Any:
    """OpenAI-compatible chat client for the policy (no tokenizer).

    Reuses ``OpenAITeacherClient`` — the same client the SFT teacher rollout uses
    — via ``build_teacher``. Tool calls go over native OpenAI function calling;
    a local vLLM must therefore be started with ``--enable-auto-tool-choice
    --tool-call-parser <hermes|qwen>`` if pointed here (relays already do it).
    """
    from uni_mem.sft.teacher_client import build_teacher

    return build_teacher(
        kind="openai",
        model=args.policy_model,
        api_key=args.policy_api_key,
        base_url=args.policy_base_url,
        max_retries=args.policy_retries,
        temperature=args.policy_temperature,
        max_tokens=args.policy_max_tokens,
        extra_body=args.policy_extra_body,
        timeout=args.policy_timeout,
    )


async def run_chat_rollout(args: argparse.Namespace, tasks: list[dict], policy, built) -> list:
    """Drive every task through a chat-transport episode, bounded by --parallel.

    Port of ``run_eval_teacher._run_all``. Per-task failures are swallowed to
    None (and dropped by the caller) so one bad conversation cannot lose an
    otherwise-complete batch — matching the vLLM branch's ``raise_on_error=False``.
    """
    from uni_mem.sft.teacher_rollout import run_eval_episode_async

    sem = asyncio.Semaphore(max(1, int(args.parallel)))
    tools_schema = built.tools_schema
    system_prompt = built.agent_args["system_prompt"]

    def env_factory():
        return built.env_class.from_dict(built.env_args)

    # -1 => follow --max-steps, matching run_eval semantics where there is no low
    # per-episode turn cap (the env's per-event timeouts advance events). A
    # LoCoMo conversation has hundreds of events, so a small total-turn cap would
    # force-finish mid-ingest and evaluate a half-built store.
    max_turns = args.max_assistant_turns if args.max_assistant_turns > 0 else args.max_steps

    async def _one(task: dict, idx: int):
        try:
            return await run_eval_episode_async(
                task, policy, env_factory,
                tools_schema=tools_schema,
                system_prompt=system_prompt,
                max_assistant_turns=max_turns,
                uid=f"{task.get('conversation_id', '')}_{idx}",
                sem=sem,
                policy_turn_retries=args.policy_turn_retries,
                policy_turn_backoff_base=args.policy_turn_backoff_base,
                policy_turn_backoff_cap=args.policy_turn_backoff_cap,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "task %s (idx %d) failed: %s",
                task.get("conversation_id", "?"), idx, _exc_chain_summary(e), exc_info=e,
            )
            return None

    return await asyncio.gather(*(_one(t, i) for i, t in enumerate(tasks)))


def _exc_chain_summary(exc: BaseException, *, max_depth: int = 6) -> str:
    """Compact ``A: msg <- B: msg`` walk of the __cause__/__context__ chain.

    The top-level exception is often ``ExternalAnswererError: ... failed after 10
    attempts``, which HIDES what those attempts actually failed with (relay 4xx /
    context-length / timeout / SSL). This surfaces the underlying cause on one
    greppable line, pulling ``status_code`` / ``body`` when present.
    """
    parts: list[str] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    depth = 0
    while cur is not None and depth < max_depth and id(cur) not in seen:
        seen.add(id(cur))
        label = f"{type(cur).__name__}: {cur}".strip()
        status = getattr(cur, "status_code", None)
        if status is not None:
            label += f" [status={status}]"
        body = getattr(cur, "body", None)
        if body:
            label += f" body={str(body)[:300]}"
        parts.append(label)
        cur = cur.__cause__ or cur.__context__
        depth += 1
    return " <- ".join(parts)


def _build_vllm_engine(args: argparse.Namespace, output_dir: Path):
    """rllm engine + harness for the vLLM branch, with this run's answerer.

    ``run_eval._build_workflow_engine`` builds its answerer internally via
    ``_answerer_from_args`` (no extra_body). We temporarily install our own
    ``_answerer_from_args`` so the engine picks up the extra_body-aware answerer
    while every other line of that function — the runtime_overrides translation,
    chat parser, truncation probe, OpenAIEngine and UnifiedWorkflowEngine wiring
    — is reused as-is rather than duplicated (duplication is what let
    run_eval_teacher drift). Restored in ``finally``.
    """
    original = vllm_driver._answerer_from_args
    vllm_driver._answerer_from_args = lambda a, *, memory_time_field: build_answerer(
        a, memory_time_field=memory_time_field
    )
    try:
        return vllm_driver._build_workflow_engine(args, output_dir=output_dir)
    finally:
        vllm_driver._answerer_from_args = original


# ---------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    configure_eval_logging()
    args = parse_args(argv)

    from uni_mem.utils.mem0_config import (
        configure_mem0,
        overrides_from_args,
        reject_shared_mem0_pool_in_standalone_eval,
    )

    # Check this before endpoint validation so an inherited training-pool flag
    # always fails at the standalone boundary, independent of other CLI gaps.
    reject_shared_mem0_pool_in_standalone_eval("uni_mem.eval.run_eval_api")
    require_explicit_endpoints(args)

    from uni_mem.eval.llm_judge import JudgeClient, run_judge
    from uni_mem.eval.report import build_eval_records, write_outputs
    from uni_mem.eval.trajectory_dump import dump_trajectories
    from uni_mem.harness import manifest as harness_manifest
    from uni_mem.tools.mem0_factory import Mem0Factory
    from uni_mem.utils import progress

    chat_transport = args.policy_transport == OPENAI_CHAT

    # 1. Mem0 — class-level state; must precede any env construction.
    configure_mem0(
        use_mock=args.use_mock_mem0,
        config_yaml_path=args.mem0_config,
        overrides=overrides_from_args(args),
    )

    # 2. Tasks + output dir. Config is archived BEFORE the rollout so a mid-run
    # crash still leaves the exact invocation on disk.
    tasks = legacy._load_tasks(args.dataset, args.split, args.max_tasks)
    logger.info("Loaded %d tasks from %s/%s", len(tasks), args.dataset, args.split)

    output_dir = args.output_dir or legacy._default_output_dir(args)
    # _write_run_config redacts a fixed set of *_api_key fields; --policy-api-key
    # postdates it, so redact that one here on a shallow copy (the real args keep
    # the key for the client below).
    import copy as _copy

    cfg_args = _copy.copy(args)
    if getattr(cfg_args, "policy_api_key", None) not in (None, ""):
        cfg_args.policy_api_key = "***"
    cfg_path = legacy._write_run_config(output_dir, cfg_args, argv)
    logger.info("Wrote run config to %s", cfg_path)

    # 3. Build the rollout side (the ONLY branch in this file).
    wfe = policy = None
    if chat_transport:
        answerer = build_answerer(args, memory_time_field="updated_at") if args.external_answerer else None
        built = build_chat_harness(args, answerer)
        policy = build_chat_policy(args)
    else:
        wfe, built = _build_vllm_engine(args, output_dir)

    log_resolved_config(args, built)

    # 3b. Connectivity preflight — probe every service the run WILL use, in
    # parallel, in seconds. AFTER the config banner so a failure reads against
    # the config that produced it.
    if not args.skip_preflight:
        from uni_mem.utils.preflight import run_eval_preflight

        if not run_eval_preflight(args, logger=logger):
            logger.error(
                "Preflight failed — fix the dead service(s) above, or pass "
                "--skip-preflight to run anyway."
            )
            return 2

    manifest_path = harness_manifest.write_manifest(output_dir, built.manifest())
    logger.info("Wrote harness manifest to %s", manifest_path)

    # Defer per-episode store teardown so the mem0-aligned pass can re-search each
    # agent-built store after the rollout; cleanup_all() runs in finally.
    if args.mem0_aligned_pass:
        Mem0Factory.set_defer_cleanup(True)

    exclude_for_report = legacy._parse_exclude_categories(args.exclude_categories)

    prog_stop = None
    if args.progress_interval > 0:
        progress.enable(len(tasks))
        prog_stop = progress.start_heartbeat(args.progress_interval, logger)

    try:
        if chat_transport:
            trajectories = [
                t for t in asyncio.run(run_chat_rollout(args, tasks, policy, built))
                if t is not None
            ]
        else:
            trajectories = vllm_driver._run_rollout(wfe, tasks)
        logger.info("Got %d trajectories", len(trajectories))
        if args.progress_interval > 0:
            logger.info("Rollout complete — %s", progress.format_line())
        if prog_stop is not None:
            prog_stop()

        if args.dump_trajectories:
            traj_dir = output_dir / "trajectories"
            dump_trajectories(trajectories, traj_dir)
            logger.info("Wrote trajectory dump to %s", traj_dir)

        # 4. Agentic-policy records (full-agent behavior).
        records = build_eval_records(trajectories)
        for r in records:
            r.harness_version = args.harness_version
        abnormal_event_summary: dict[str, Any] = legacy._agentic_abnormal_event_stats(trajectories)
        legacy._annotate_records_with_abnormal_events(records, abnormal_event_summary)
        if chat_transport:
            # The chat transport commits ONE terminal Step per episode
            # (teacher_rollout.run_eval_episode), so the per-step scan above finds
            # no mid-episode force-advance flags — this summary is structurally
            # empty here, NOT evidence of a clean run. Every aggregate counter
            # (agentic_*, per_qa_*) is flattened onto the terminal step by
            # MemoryEnv._finish and is unaffected.
            logger.info(
                "Note: per-step abnormal-event detail is unavailable on the %s transport "
                "(single committed Step); aggregate agentic_* counters are unaffected.",
                OPENAI_CHAT,
            )
        else:
            logger.info(
                "Agentic abnormal event ends: total=%d affected_trajectories=%d by_reason=%s",
                abnormal_event_summary.get("total", 0),
                abnormal_event_summary.get("affected_trajectories", 0),
                abnormal_event_summary.get("by_reason", {}),
            )
        logger.info("Built %d eval records (flattened across tasks)", len(records))

        # 4b. Optional mem0-aligned records (memory-store quality) over the same store.
        mem0_records: list[Any] = []
        mem0_failures = 0
        run_ids: list[str | None] = []
        if args.mem0_aligned_pass:
            # Recover run_ids keyed by conversation_id, NOT by position: a task
            # whose episode committed zero trajectories is simply absent, and a
            # positional list would be short + shifted and pair every later task
            # with the wrong conversation's store.
            run_ids = vllm_driver._aligned_run_ids(trajectories, tasks)
            logger.info(
                "mem0-aligned pass: recovered %d/%d run_ids",
                sum(1 for r in run_ids if r), len(run_ids),
            )
            mem0_records, mem0_failures = legacy._mem0_aligned_records(
                tasks, run_ids,
                answerer=build_answerer(args, memory_time_field="created_at"),
                top_k=args.mem0_aligned_top_k,
                exclude_categories=exclude_for_report,
                max_pred_len=args.max_pred_len,
                qa_concurrency=args.mem0_aligned_concurrency,
            )
            for r in mem0_records:
                r.harness_version = args.harness_version
            logger.info(
                "mem0-aligned pass built %d records (answerer_failures=%d)",
                len(mem0_records), mem0_failures,
            )

        # 5. Optional LLM-judge — applied to whichever record sets exist.
        judge = None
        if args.judge == "gpt-4o":
            judge = JudgeClient(
                model=args.judge_model,
                concurrency=args.judge_concurrency,
                base_url=args.judge_base_url,
                api_key=args.judge_api_key,
                mode=args.judge_mode,
                extra_body=args.judge_extra_body,
            )

        excluded_cats = {str(c) for c in exclude_for_report}

        def _maybe_judge(recs: list[Any], label: str) -> list[Any]:
            if judge is None or not recs:
                return recs
            to_judge, skipped = legacy._partition_records_for_judge(recs, excluded_cats)
            for r in skipped:
                r.is_correct_judge = None
                r.judge_text = "skipped: excluded category"
            if to_judge:
                asyncio.run(run_judge(to_judge, judge, skip_em_one=args.judge_skip_em_one))
            judged = sum(1 for r in recs if r.is_correct_judge is not None)
            # A judge endpoint that rejects every request still "succeeds" here
            # (JudgeClient swallows the error into is_correct=False), which reads
            # as a real J-score of 0. Surface the error count so the failure is
            # visible in the run log instead of only in records.json.
            n_err = sum(1 for r in recs if str(getattr(r, "judge_text", "") or "").startswith(
                ("judge_error:", "judge_unparseable:")))
            logger.info(
                "Judged %d/%d %s records with %s (mode=%s; skipped %d excluded-cat; %d errors)",
                judged, len(recs), label, args.judge_model, args.judge_mode, len(skipped), n_err,
            )
            if n_err and n_err >= 0.5 * max(1, judged):
                logger.error(
                    "%d/%d %s judge calls FAILED — the reported judge_acc is meaningless. "
                    "Check --judge-base-url / --judge-model / --judge-extra-body "
                    "(a relay-served Qwen3-30B-A3B needs '{\"enable_thinking\": false}').",
                    n_err, judged, label,
                )
            return recs

        records = _maybe_judge(records, "agentic")
        if args.mem0_aligned_pass:
            mem0_records = _maybe_judge(mem0_records, "mem0-aligned")

        # 6. Output.
        base_metadata = {
            "dataset": args.dataset,
            "split": args.split,
            "model": args.policy_model if chat_transport else args.vllm_model,
            "policy_transport": args.policy_transport,
            "policy_endpoint": args.policy_base_url if chat_transport else args.vllm_base_url,
            "policy_extra_body": args.policy_extra_body,
            "judge": args.judge,
            "judge_model": args.judge_model,
            "judge_extra_body": args.judge_extra_body,
            "answerer_model": args.answerer_model,
            "answerer_extra_body": args.answerer_extra_body,
            "disable_thinking": legacy._resolve_disable_thinking(args),
            "n_tasks": len(tasks),
            "excluded_categories": sorted(exclude_for_report),
            "harness_version": args.harness_version,
            "spec_hash": built.manifest()["spec_hash"],
            "retrieval_mode": "policy",
            "answerer": "external" if args.external_answerer else "self",
            "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "framework": "rllm-main" if not chat_transport else "openai-chat",
        }
        base_metadata.update(legacy._agentic_diagnostics_metadata(trajectories))
        base_metadata.update(legacy._abnormal_event_metadata(abnormal_event_summary))

        if args.mem0_aligned_pass:
            ap_paths = write_outputs(
                records, output_dir / "agentic_policy",
                title=f"{args.dataset}/{args.split} — agentic policy retrieval "
                      f"({args.policy_transport})",
                metadata={**base_metadata, "source": "agentic_policy", "n_records": len(records)},
                exclude_categories=[str(c) for c in exclude_for_report],
            )
            logger.info("Wrote %s and %s", *ap_paths)
            ma_paths = write_outputs(
                mem0_records, output_dir / "mem0_aligned",
                title=f"{args.dataset}/{args.split} — mem0-aligned retrieval "
                      f"(top_k={args.mem0_aligned_top_k})",
                metadata={
                    **base_metadata,
                    "source": "mem0_aligned",
                    "retrieval": "original_question_topk",
                    "top_k": args.mem0_aligned_top_k,
                    "answerer_time_field": "created_at",
                    "n_records": len(mem0_records),
                    "n_answerer_failures": mem0_failures,
                },
                exclude_categories=[str(c) for c in exclude_for_report],
            )
            logger.info("Wrote %s and %s", *ma_paths)
            if args.keep_store:
                mpath = legacy._write_run_manifest(output_dir, tasks, run_ids, args)
                logger.info("Wrote %s; stores kept (no cleanup).", mpath)
        else:
            paths = write_outputs(
                records, output_dir,
                title=f"{args.dataset}/{args.split} evaluation ({args.policy_transport})",
                metadata={**base_metadata, "n_records": len(records)},
                exclude_categories=[str(c) for c in exclude_for_report],
            )
            logger.info("Wrote %s and %s", *paths)
    finally:
        if prog_stop is not None:
            prog_stop()  # idempotent — ensures the heartbeat dies even on exception.
        if args.mem0_aligned_pass:
            Mem0Factory.set_defer_cleanup(False)
            if not args.keep_store:
                Mem0Factory.cleanup_all()
                logger.info("Cleaned up all deferred run_id stores.")

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
