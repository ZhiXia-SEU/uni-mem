"""Generate SFT data via teacher rollouts on LoCoMo (or LongMemEval).

End result: a parquet at ``--output`` containing rows ``{"messages": [...], "reward": float}``
where each ``messages`` list is the OpenAI-canonical chat history with assistant
turns carrying Qwen ``<tool_call>{...}</tool_call>`` text inside ``content``.
This is exactly the shape that AgentSFTTrainer.process_trajectories expects
(rllm-0.3.0-pre/rllm/trainer/agent_sft_trainer.py:99) — except we inline a
~5-line filter so we can sidestep the broken example
(``filter_tool_calls=True`` kwarg doesn't exist on that method).

Two data sources:
  * ``--data-source registry``  : load via rllm DatasetRegistry (remote / A800)
  * ``--data-source json``      : load LoCoMo/LongMemEval raw JSON directly (local smoke)

Two Mem0 modes:
  * ``--use-mock-mem0``         : in-memory dict; no Qdrant / mem0ai deps
  * ``--mem0-config-yaml PATH`` : real Mem0 with embedder + vector store

Three teachers:
  * ``--teacher openai``        : OpenAI API (env ``OPENAI_API_KEY``)
  * ``--teacher anthropic``     : Anthropic API (env ``ANTHROPIC_API_KEY``)
  * ``--teacher mock``          : deterministic in-process scripted responses (smoke)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from ..harness import build_harness
from ..harness import manifest as harness_manifest
from ..tools.mem0_factory import Mem0Factory
from ..utils import progress
from ..utils.logging_setup import configure_eval_logging
from ..utils.mem0_config import add_mem0_override_args, configure_mem0, overrides_from_args
from .format_convert import NormalizedToolCall
from .rollout import run_teacher_episode_async
from .teacher_client import (
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_OPENAI_MODEL,
    MockTeacherClient,
    TeacherResponse,
    build_teacher,
)

# The SFT teacher rollout REUSES the eval rollout (sft/teacher_rollout.py, migrated
# from the legacy stack's eval/) so the generated data is byte-identical to what
# run_eval_teacher produces: external answerer, role:tool tool feedback, and the SAME
# event-window trimming (system + current event) the RL MemoryAgent applies per model
# call. Storing the full episode instead would (a) diverge from that windowing and
# (b) at chunk<K blow the SFT trainer's max_length=16384 right-truncation (dropping
# all QA events). We window the stored record history per event AFTER the rollout
# (see ``window_messages_by_event``). Import is safe: teacher_rollout depends on
# sft.rollout/teacher_client, never on this module → no import cycle.
# The two shared eval helpers live in eval/legacy_runner.py in this stack (the next
# stack split run_eval.py's argparse/rollout body out into it); same code, new address.
from ..eval.legacy_runner import (  # noqa: E402
    _parse_exclude_categories,
    _resolve_max_event_output_tokens,
)

# Progress heartbeat + preflight report go through logging (the rest of this module
# prints); ``run()`` calls configure_eval_logging so both surface without the
# third-party per-request chatter drowning them.
logger = logging.getLogger("generate_sft_data")


# ---------------------------------------------------------- data sources


def _load_from_registry(dataset: str, split: str) -> list[dict]:
    from rllm.data.dataset import DatasetRegistry  # type: ignore  # lazy

    ds = DatasetRegistry.load_dataset(dataset, split)
    if ds is None:
        raise RuntimeError(
            f"Dataset {dataset!r}/{split!r} not registered. Run "
            f"`python -m uni_mem.data.prepare_{dataset}` first."
        )
    return list(ds.get_data())


def _load_from_json(dataset: str, path: Path | None) -> list[dict]:
    if dataset == "locomo":
        from ..data.prepare_locomo import DEFAULT_RAW_PATH, parse_locomo_file

        return parse_locomo_file(path or DEFAULT_RAW_PATH)
    if dataset == "longmemeval":
        from ..data.prepare_longmemeval import DEFAULT_RAW_PATH, parse_longmemeval_file

        return parse_longmemeval_file(path or DEFAULT_RAW_PATH)
    raise ValueError(f"Unknown dataset for json source: {dataset!r}")


# ---------------------------------------------------------- teacher builder


def _build_mock_script(task: dict, *, external: bool = True) -> list[TeacherResponse]:
    """Deterministic happy-path script for the agentic ingestion harness.

    Per ingestion chunk: create_memory → finish_event.
    Per question: memory_search → (answer_query only in self-answer mode) →
    finish_event. In external-answerer mode the frozen answerer synthesizes each
    answer inside the query event, so the teacher NEVER calls answer_query (the
    tool is not even in the schema). Used by the ``--teacher mock`` branch so local
    smoke runs exercise the harness end-to-end without an API key.
    """
    conv = task.get("conversation", [])
    fact = "; ".join(
        str(t.get("content", ""))[:80] for t in conv[:8] if t.get("role") != "system"
    ) or "no content"
    script = [
        TeacherResponse(
            content=None,
            tool_calls=[NormalizedToolCall(name="create_memory", arguments={"content": fact})],
        ),
        TeacherResponse(
            content=None,
            tool_calls=[NormalizedToolCall(name="finish_event", arguments={})],
        ),
    ]
    for qa in task.get("qa_pairs", []):
        ans = qa.get("answer", [""])
        first = ans[0] if isinstance(ans, list) and ans else (ans if isinstance(ans, str) else "")
        script.append(
            TeacherResponse(
                content=None,
                tool_calls=[NormalizedToolCall(
                    name="memory_search",
                    arguments={"query": str(qa.get("question", ""))[:80]},
                )],
            )
        )
        if not external:
            script.append(
                TeacherResponse(
                    content=None,
                    tool_calls=[NormalizedToolCall(name="answer_query", arguments={"answer": str(first)})],
                )
            )
        script.append(
            TeacherResponse(
                content=None,
                tool_calls=[NormalizedToolCall(name="finish_event", arguments={})],
            )
        )
    return script


def _make_teacher(args, task: dict | None = None):
    # A caller (e.g. generate_sft_data_api) can inject a fully-configured teacher
    # builder instead of extending this module's CLI. The hook keeps model-family
    # specifics — sampling profiles, thinking-trace handling — out of the mainline
    # entry point, so adding a teacher backend needs no change here.
    factory = getattr(args, "teacher_factory", None)
    if factory is not None:
        return factory(args, task)
    if args.teacher == "mock":
        return MockTeacherClient(
            script=_build_mock_script(task, external=args.external_answerer)
            if task is not None else []
        )
    return build_teacher(
        kind=args.teacher,
        model=args.teacher_model,
        api_key=args.teacher_api_key,
        base_url=args.teacher_base_url,
        max_retries=args.teacher_retries,
        temperature=args.teacher_temperature,
        max_tokens=args.teacher_max_tokens,
    )


# ---------------------------------------------------------- mem0 setup


def _configure_mem0(args) -> None:
    """Thin shim — real loader lives in ``uni_mem.utils.mem0_config``.

    ``overrides`` threads the shared ``--embedder-model`` / ``--embedder-dims`` /
    ``--collection-name`` / ``--memllm-*`` / ``--mem0-override`` flags into the yaml,
    exactly as run_eval / run_eval_teacher / run_mem0_baseline do. Before it was
    wired, this was the ONE mem0 entry point pinned to whatever the yaml literally
    said — and configs/mem0.yaml ships a deliberate no-override fallback embedder
    (0.6b/1024) that the A800 launchers all override. With the embedder outside
    ``spec_hash``, the resulting SFT-vs-RL divergence passed the manifest check
    silently; the only symptom was worse retrieval.
    """
    configure_mem0(
        use_mock=bool(args.use_mock_mem0),
        config_yaml_path=args.mem0_config_yaml,
        overrides=overrides_from_args(args),
    )


# ---------------------------------------------------------- startup preflight


def _resolve_teacher_extra_body(args) -> dict | None:
    """Vendor request-body fields the REAL teacher call will carry.

    preflight's fidelity rule: a relay-served model can REQUIRE a vendor field
    (Qwen3-30B-A3B rejects a non-streaming call without ``enable_thinking``) or
    REJECT it, so a probe that doesn't mirror the real body can fail while the run
    works — or pass while the run fails. ``--teacher api`` resolves these from a
    per-family profile inside the client, so ask the client itself; otherwise honor
    the optional ``args.teacher_extra_body`` (same convention run_eval uses for
    ``answerer_extra_body``). Best-effort: a construction failure degrades the probe
    to a plain call rather than aborting the run before it starts.
    """
    explicit = getattr(args, "teacher_extra_body", None)
    if explicit:
        return dict(explicit)
    if args.teacher != "api":
        return None
    try:
        client = _make_teacher(args, task=None)
    except Exception:  # noqa: BLE001 — probe fidelity is best-effort, never fatal
        return None
    merged: dict = {}
    for attr in ("_extra_body", "extra_body"):
        val = getattr(client, attr, None)
        if isinstance(val, dict):
            merged.update(val)
    return merged or None


def _plan_sft_checks(args, mem0_cfg) -> list:
    """The services THIS entry point will actually hit, as preflight checks.

    Deliberately not ``plan_run_eval_checks``: that one hard-requires
    ``args.vllm_base_url`` (there is no local policy server here — the teacher is a
    relay). The mem0 half is shared verbatim via ``plan_mem0_checks`` so the
    embedder/dims/qdrant logic can never drift from eval's.
    """
    from ..utils.preflight import PlannedCheck, plan_mem0_checks

    checks: list = []

    # --teacher mock is the scripted no-real-model smoke switch: the trajectories are
    # canned, the local smoke tests run it with no OPENAI_* credentials at all, and an
    # answerer failure there is already tolerated (the env falls back to an empty
    # answer). Probing the chat relays would abort runs that work fine today, so mock
    # skips BOTH chat probes. The mem0 probes below still run — smoke-testing real
    # qdrant/embedder wiring against a mock teacher is a legitimate combination.
    teacher_params: dict | None = None
    if args.teacher != "mock":
        # Teacher relay. Anthropic is skipped too: check_chat_endpoint speaks the
        # OpenAI SDK, so probing an Anthropic endpoint with it would report a failure
        # the real run never hits. Better no probe than a probe on the wrong stack.
        if args.teacher in ("openai", "api"):
            teacher_params = {
                # Env fallbacks mirror OpenAITeacherClient.__init__ (teacher_client.py):
                # the chat channel is OPENAI_*, independent of the embedder's EMBEDDING_*.
                "model": args.teacher_model,
                "api_key": args.teacher_api_key or os.environ.get("OPENAI_API_KEY"),
                "base_url": args.teacher_base_url or os.environ.get("OPENAI_BASE_URL"),
                "extra_body": _resolve_teacher_extra_body(args),
            }
            checks.append(PlannedCheck("teacher", "chat", teacher_params))

        # Frozen external answerer — hit once per QA event during the rollout.
        if getattr(args, "external_answerer", False):
            answerer_params = {
                "model": args.answerer_model,
                "api_key": args.answerer_api_key or os.environ.get("OPENAI_API_KEY"),
                "base_url": args.answerer_base_url or os.environ.get("OPENAI_BASE_URL"),
                "extra_body": getattr(args, "answerer_extra_body", None),
            }
            # Same target as the teacher → one probe answers for both.
            if answerer_params != teacher_params:
                checks.append(PlannedCheck("answerer", "chat", answerer_params))

    checks.extend(plan_mem0_checks(mem0_cfg))
    return checks


def _log_resolved_services(args, mem0_cfg) -> None:
    """Echo the RESOLVED service config — the answer to 'which embedder is it
    actually using?' without having to reason about yaml + overrides + env.

    ``mem0_cfg`` is ``Mem0Factory.current_config()``: post-override,
    post-``_inject_embedder_env``. So this prints ground truth, not intent.
    """
    from ..utils.preflight import mask_key

    logger.info("[sft-preflight] resolved service config:")
    if args.teacher == "mock":
        logger.info("    teacher            = (mock, in-process)")
    else:
        logger.info(
            "    teacher            = %s @ %s  (key=%s)",
            args.teacher_model,
            args.teacher_base_url or os.environ.get("OPENAI_BASE_URL") or "(openai default)",
            mask_key(args.teacher_api_key or os.environ.get("OPENAI_API_KEY")),
        )
    if getattr(args, "external_answerer", False):
        logger.info(
            "    answerer           = %s @ %s",
            args.answerer_model,
            args.answerer_base_url or os.environ.get("OPENAI_BASE_URL") or "(openai default)",
        )
    else:
        logger.info("    answerer           = (disabled — teacher self-answers)")

    if not mem0_cfg:
        logger.info("    mem0               = (mock, in-memory)")
        return
    econf = (mem0_cfg.get("embedder") or {}).get("config") or {}
    vs = mem0_cfg.get("vector_store") or {}
    vs_conf = vs.get("config") or {}
    llm_conf = (mem0_cfg.get("llm") or {}).get("config") or {}
    logger.info(
        "    embedder.model     = %s  @ %s  (key=%s)",
        econf.get("model"),
        econf.get("openai_base_url") or "(openai default)",
        mask_key(econf.get("api_key")),
    )
    logger.info(
        "    vector_store       = %s %s / collection=%s / dims=%s",
        vs.get("provider"),
        vs_conf.get("url") or vs_conf.get("path")
        or f"{vs_conf.get('host', 'localhost')}:{vs_conf.get('port', 6333)}",
        vs_conf.get("collection_name"),
        vs_conf.get("embedding_model_dims"),
    )
    logger.info(
        "    mem0 llm.model     = %s  @ %s",
        llm_conf.get("model"),
        llm_conf.get("openai_base_url") or "(openai default)",
    )


def _sft_preflight(args) -> bool:
    """Probe every service the rollout needs, before spending a single episode.

    Without this, a wrong embedder name / dim surfaces as ``error: ...`` strings
    rendered back INTO the trajectories — the rollout keeps going and produces
    garbage SFT rows that still burn the full teacher-API budget. Returns True iff
    every probe passed.
    """
    from ..utils.preflight import execute_checks

    mem0_cfg = Mem0Factory.current_config()
    _log_resolved_services(args, mem0_cfg)

    planned = _plan_sft_checks(args, mem0_cfg)
    if not planned:
        logger.info("[sft-preflight] nothing to probe (all services are in-process)")
        return True
    timeout = float(getattr(args, "preflight_timeout", 20.0))
    logger.info(
        "[sft-preflight] probing %d service(s) (timeout %.0fs each): %s",
        len(planned), timeout, ", ".join(pc.name for pc in planned),
    )
    results = execute_checks(planned, timeout=timeout)
    all_ok = True
    for r in results:
        if r.ok:
            logger.info("[sft-preflight] ok   %-10s %5.1fs  %s", r.name, r.latency_s, r.detail)
        else:
            all_ok = False
            logger.error("[sft-preflight] FAIL %-10s %5.1fs  %s", r.name, r.latency_s, r.detail)
    if all_ok:
        logger.info("[sft-preflight] all %d service checks passed", len(results))
    return all_ok


# ---------------------------------------------------------- external answerer


def _build_answerer(args):
    """Frozen external answerer (mirrors run_eval_teacher._build_answerer).

    ``--no-external-answerer`` returns None → the harness keeps answer_query and
    the teacher self-answers (ablation). ``memory_time_field="updated_at"`` matches
    the agentic-policy eval path (run_eval_teacher).
    """
    if not args.external_answerer:
        return None
    from ..utils.external_answerer import ExternalAnswerer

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
        strict_unknown_fallback=False,
        memory_time_field="updated_at",
    )


# ---------------------------------------------------------- harness (agentic)


def _build_sft_harness(args, answerer):
    """Project the versioned harness spec into the SFT teacher rollout wiring.

    Built with ``mode="eval"`` (NOT ``mode="sft"``) so the SFT teacher rollout is
    byte-identical to run_eval_teacher: passing ``answerer`` makes
    ``include_answer_query=False`` (external-answerer prompts + tool schema), wires
    ``external_answerer`` into the env, and threads the v2_x optional knobs
    (e.g. ``search_limit_mode`` / ``max_searches_per_event``) the ``mode="sft"``
    env branch omits.
    ``mode`` never affects ``spec_hash`` (the digest hashes the canonical
    include_answer_query=True tool set), so the parquet's harness.json still matches
    the eval / RL harness.

    ``mode="eval"`` forces ``qa_sample_size`` to "all". With ``--qa-sampling upfront``
    (the default) QA sampling is instead applied per trajectory in main()
    (``_sample_task_qas``) so the env answers all QAs of the already-sampled task and
    ``task["qa_pairs"]`` stays equal to the answered set (the judge sidecar's
    build_eval_records requires this). ``--qa-sampling env`` restores env-side
    sampling by patching ``env_args`` in ``_run_all``.
    """
    exclude = _parse_exclude_categories(args.exclude_categories)
    runtime_overrides = {
        "max_steps": args.max_steps,
        "max_event_steps": args.max_event_steps,
        "max_consecutive_invalid_actions": args.max_consecutive_invalid,
        "max_consecutive_duplicate_search": args.max_consecutive_duplicate_search,
        "max_event_output_tokens": _resolve_max_event_output_tokens(args),
        "agentic_search_limit": args.agentic_search_limit,
        "agentic_query_search_limit": args.agentic_query_search_limit,
        "agentic_search_max_limit": args.agentic_search_max_limit,
        "strict_agentic_protocol": not args.no_strict_agentic_protocol,
        "memory_id_alias": args.memory_id_alias,
    }
    # HASHLESS-BY-DEFAULT: knobs whose CLI default would otherwise silently
    # override the version's spec and move spec_hash. Unset (None) → the spec
    # value holds, so a manifest-free SFT run stays compatible with RL.
    if getattr(args, "ingestion_chunk_size", None) is not None:
        runtime_overrides["ingestion_chunk_size"] = (
            None if args.ingestion_chunk_size <= 0 else args.ingestion_chunk_size
        )
    if getattr(args, "recent_dialogue", None) is not None:
        runtime_overrides["recent_dialogue_mode"] = args.recent_dialogue
    if getattr(args, "recent_dialogue_k", None) is not None:
        runtime_overrides["recent_dialogue_k"] = args.recent_dialogue_k
    # Newer optional knobs (v2_2+): spec-as-default — only override when the flag
    # was explicitly passed, so the version's spec value holds otherwise.
    if getattr(args, "search_limit_mode", None) is not None:
        runtime_overrides["search_limit_mode"] = args.search_limit_mode
    if getattr(args, "max_searches_per_event", None) is not None:
        runtime_overrides["max_searches_per_event"] = int(args.max_searches_per_event)
    return build_harness(
        args.harness_version,
        mode="eval",
        answerer=answerer,
        fewshot=False,
        reward_overrides={"exclude_categories": exclude},
        runtime_overrides=runtime_overrides,
    )


# ---------------------------------------------------------- QA sampling (up-front)


def _qa_category_int(qa: dict) -> int:
    try:
        return int(qa.get("category"))
    except (TypeError, ValueError):
        return 0


def _sample_task_qas(task: dict, k: int, traj_idx: int, seed: int,
                     exclude_categories: "tuple | list" = ()) -> dict:
    """Return a copy of ``task`` whose ``qa_pairs`` is a reproducible k-sample.

    Used by ``--qa-sampling upfront``: sampling HERE (not env-side) makes the
    trajectory's ``task["qa_pairs"]`` equal EXACTLY the QAs the episode answered.
    build_eval_records (the judge sidecar) aligns ``per_qa_f1`` (len k) to
    ``task["qa_pairs"]`` by index — if the env sampled k=30 out of 199 but task
    still held 199, that check fails (199≠30) and every trajectory is dropped →
    empty sidecar. Sampling up-front keeps the two equal.

    ``exclude_categories`` (from --exclude-categories, default {5}) are dropped
    BEFORE sampling, so the k answered QAs are all scorable — no answer slots
    wasted on adversarial cat=5 (no gold; excluded from reward + judge anyway).
    ``k<=0`` or ``k>=len`` keeps all (post-exclusion) QAs. Different ``traj_idx``
    → a different subset; a fixed ``(seed, conversation_id, traj_idx)`` makes the
    choice reproducible.
    """
    qas = list(task.get("qa_pairs") or [])
    orig_len = len(qas)
    if exclude_categories:
        exc = {int(c) for c in exclude_categories}
        qas = [qa for qa in qas if _qa_category_int(qa) not in exc]
    sampled = False
    if k > 0 and len(qas) > k:
        rng = random.Random(f"{seed}:{task.get('conversation_id', '')}:{traj_idx}")
        qas = rng.sample(qas, k)
        sampled = True
    if not sampled and len(qas) == orig_len:
        return task  # nothing dropped or sampled → original object unchanged
    return {**task, "qa_pairs": qas}


# ---------------------------------------------------------- per-event windowing


# An assistant turn that only carries a rollout abort marker — never a training
# target. run_eval_episode appends this to the record history when the policy call
# permanently fails; its event window is dropped.
_ABORT_MARKERS = ("(policy error:", "(teacher error:")


def window_messages_by_event(messages: list[dict]) -> list[list[dict]]:
    """Split a full episode record history into one window per EVENT round.

    Used by ``--row-shape event``. Each window is ``[system] + [the event's user
    prompt .. up to (excl.) the next user prompt]`` — i.e. exactly the
    ``system + current event`` context the RL MemoryAgent conditions each model
    call on (it trims to the current event round). Windowing here makes each SFT
    row match that inference-time window AND fit the trainer's max_length (a full
    chunk<K episode is hundreds of events / ~100K tokens and would be
    right-truncated to just the opening ingest). Event boundaries are
    role=="user" messages; role:tool feedback stays inside its event (never a
    boundary) — this is why tool outputs MUST be role:tool, not user.

    Windows with no assistant turn, or whose only assistant content is a rollout
    abort marker, are dropped (no usable training target).
    """
    if not messages:
        return []
    system = messages[0] if messages[0].get("role") == "system" else None
    rest = messages[1:] if system is not None else messages
    windows: list[list[dict]] = []
    cur: list[dict] = []
    for m in rest:
        if m.get("role") == "user":
            if cur:
                windows.append(cur)
            cur = [m]
        elif cur:
            cur.append(m)
        # messages before the first user prompt (shouldn't happen post-system) are ignored
    if cur:
        windows.append(cur)

    out: list[list[dict]] = []
    for w in windows:
        assistants = [m for m in w if m.get("role") == "assistant"]
        if not assistants:
            continue
        if all(
            any(mark in str(a.get("content", "")) for mark in _ABORT_MARKERS)
            for a in assistants
        ):
            continue
        row = ([system] if system is not None else []) + w
        out.append(row)
    return out


def _clean_row(msgs: list[dict]) -> list[dict]:
    return [
        {"role": m["role"], "content": str(m["content"]).strip()}
        for m in msgs
        if isinstance(m, dict) and m.get("role") and str(m.get("content", "")).strip()
    ]


# ---------------------------------------------------------- main loop


async def _run_all(args, tasks: list[tuple[dict, int]], built) -> list:
    sem = asyncio.Semaphore(args.concurrency)
    # Episodes are I/O-bound (teacher relay + answerer + embedding/qdrant), each run
    # in a worker thread via asyncio.to_thread. That default thread pool caps at
    # min(32, cpu+4), which would silently throttle --concurrency>32 — so size the
    # loop's default executor to --concurrency here. Threads mostly block on the
    # network, so a wide pool is cheap; the real ceiling is the relay's RPM/TPM.
    import concurrent.futures

    loop = asyncio.get_running_loop()
    loop.set_default_executor(
        concurrent.futures.ThreadPoolExecutor(
            max_workers=max(4, int(args.concurrency)), thread_name_prefix="sftgen"
        )
    )
    # build_harness is the single source for the system prompt, the teacher tool
    # schema and the env wiring.
    tools_schema = built.tools_schema
    sys_prompt = built.agent_args["system_prompt"]
    env_args = dict(built.env_args)
    # mode="eval" forced qa_sample_size to "all". With --qa-sampling upfront that is
    # correct (main() already narrowed task["qa_pairs"], so the env answers exactly
    # the sampled set and build_eval_records aligns). --qa-sampling env hands the
    # sampling back to the env, which then answers a subset of a full task.
    env_args["qa_sample_size"] = (
        10**9 if args.qa_sampling == "upfront" else args.qa_sample_size
    )
    env_factory = lambda: built.env_class.from_dict(env_args)  # noqa: E731
    # -1 => follow --max-steps (matching run_eval): a chunk<K LoCoMo episode has
    # hundreds of events, so a low total-turn cap would force-finish mid-ingest.
    max_turns = args.max_assistant_turns if args.max_assistant_turns > 0 else args.max_steps

    # Two rollout implementations, same Trajectory contract (see --rollout-impl).
    # 'teacher' is the default: it is the legacy stack's validated path (per-turn
    # retry / prose-tool_call fallback / event-window trimming of the API history).
    use_teacher_impl = getattr(args, "rollout_impl", "teacher") == "teacher"
    if use_teacher_impl:
        from .teacher_rollout import run_eval_episode_async

    # Episode-level completion ticker. ``_one`` is a coroutine on the event loop, so
    # ``done_eps`` is only ever touched from one thread — no lock needed. (The
    # per-EVENT progress *inside* each running episode comes from utils.progress,
    # which does lock, because the envs report from the to_thread worker threads.)
    total_eps = len(tasks)
    t_start = time.monotonic()
    done_eps = 0

    def _tick(task: dict, traj_idx: int, traj) -> None:
        nonlocal done_eps
        done_eps += 1
        reward = f"{float(traj.reward):.3f}" if traj is not None else "FAILED"
        logger.info(
            "[episode] %d/%d (%.0f%%) conv=%s traj=%d reward=%s | elapsed %s",
            done_eps, total_eps, 100.0 * done_eps / max(1, total_eps),
            task.get("conversation_id", "?"), traj_idx, reward,
            progress.fmt_duration(time.monotonic() - t_start),
        )

    async def _one(task: dict, traj_idx: int):
        teacher = _make_teacher(args, task=task)
        uid = f"{task.get('conversation_id','')}_{traj_idx}"
        try:
            if use_teacher_impl:
                traj = await run_eval_episode_async(
                    task=task,
                    policy=teacher,
                    env_factory=env_factory,
                    tools_schema=tools_schema,
                    system_prompt=sys_prompt,
                    max_assistant_turns=max_turns,
                    uid=uid,
                    sem=sem,
                    policy_turn_retries=args.teacher_turn_retries,
                    policy_turn_backoff_base=args.teacher_turn_backoff_base,
                    policy_turn_backoff_cap=args.teacher_turn_backoff_cap,
                )
            else:
                traj = await run_teacher_episode_async(
                    task=task,
                    teacher=teacher,
                    env_factory=env_factory,
                    tools_schema=tools_schema,
                    system_prompt=sys_prompt,
                    max_assistant_turns=max_turns,
                    uid=uid,
                    sem=sem,
                    teacher_turn_retries=args.teacher_turn_retries,
                    teacher_turn_backoff_base=args.teacher_turn_backoff_base,
                    teacher_turn_backoff_cap=args.teacher_turn_backoff_cap,
                )
        except Exception as e:  # noqa: BLE001
            print(
                f"[generate_sft_data] task {task.get('conversation_id','?')} traj {traj_idx} "
                f"failed: {type(e).__name__}: {e}",
                file=sys.stderr,
            )
            traj = None
        # Tick on BOTH paths so the counter reflects episodes retired, not episodes
        # that succeeded — otherwise a run with failures looks permanently stuck.
        _tick(task, traj_idx, traj)
        return traj

    return await asyncio.gather(*(_one(t, i) for (t, i) in tasks))


def _traj_meta(traj) -> dict:
    """Terminal-step metadata dict (``per_qa_f1`` / ``extracted_answers`` / ...)."""
    if not getattr(traj, "steps", None):
        return {}
    return (traj.steps[-1].info or {}).get("metadata") or {}


def _print_per_trajectory_reward(trajectories) -> None:
    """One line per rolled-out episode. With --reward-threshold 0.0 every episode
    is kept, so this is the ground truth for choosing a threshold."""
    print("[generate_sft_data] per-trajectory reward:")
    for t in trajectories:
        if t is None:
            print("  - (episode failed / dropped)")
            continue
        md = _traj_meta(t)
        f1s = md.get("per_qa_f1") or []
        avg = sum(f1s) / len(f1s) if f1s else 0.0
        cid = t.metadata.get("task_id", "?") if isinstance(t.metadata, dict) else "?"
        print(
            f"  - conv={cid} uid={t.uid} reward={float(t.reward):.3f} "
            f"n_qa={len(f1s)} avg_f1={avg:.3f}"
        )


def _write_qa_records(trajectories, path: Path, harness_version: str) -> int:
    """Persist per-QA predictions + gold as a sidecar next to the parquet.

    The windowed training parquet ({messages, reward}) carries NO predicted answers
    (the external answerer synthesizes them inside the env) and NO conversation id,
    so it cannot be LLM-judged on its own. This sidecar preserves exactly what
    ``run_eval`` needs — grouped per trajectory so a downstream judge can report a
    per-trajectory J-score (see judge_sft_records.py). Reuses ``build_eval_records``
    so the fields are identical to the eval report path. Persisting predictions is
    not judging; the judge stays a separate script.
    """
    from ..eval.report import build_eval_records

    entries: list[dict] = []
    n_qa = 0
    for t in trajectories:
        if t is None:
            continue
        recs = build_eval_records([t])
        for r in recs:
            r.harness_version = harness_version
        n_qa += len(recs)
        cid = t.metadata.get("task_id", "") if isinstance(t.metadata, dict) else ""
        entries.append({
            "uid": t.uid,
            "conversation_id": cid,
            "reward": float(t.reward),
            "harness_version": harness_version,
            "records": [asdict(r) for r in recs],
        })
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return n_qa


def _filter_and_clean(trajectories, reward_threshold: float,
                      row_shape: str = "event") -> list[dict]:
    """Keep good episodes (episode-level reward >= threshold), then explode each
    into SFT rows. Inlined replacement for ``AgentSFTTrainer.process_trajectories``
    (mirrors agent_sft_trainer.py:78-105 without the ``filter_tool_calls=True``
    kwarg the shipped example tries to pass, which doesn't exist).

    Reward is episode-level (avg external-answerer F1 over the episode's QAs) — it
    filters which EPISODES are worth imitating. ``row_shape`` only decides how a
    kept episode becomes rows:

    * ``event`` (default) — one row per event window (``window_messages_by_event``),
      each carrying the episode reward. Matches the RL/inference per-event
      conditioning and fits the SFT trainer's max_length.
    * ``episode`` — one row per episode, the whole history. At chunk<K this is
      hundreds of events / ~100K tokens and gets right-truncated by the trainer.
    """
    rows: list[dict] = []
    for traj in trajectories:
        if traj is None:
            continue
        if traj.reward < reward_threshold:
            continue
        msgs = traj.steps[-1].chat_completions if traj.steps else []
        chunks = (
            window_messages_by_event(msgs) if row_shape == "event" else [msgs]
        )
        for chunk in chunks:
            clean = _clean_row(chunk)
            if len(clean) < 2:  # need system/user + at least one assistant target
                continue
            rows.append({"messages": clean, "reward": float(traj.reward)})
    return rows


def _summarize(rows: list[dict], episodes_total: int, episodes_kept: int) -> None:
    if not rows:
        print(f"[generate_sft_data] kept 0 rows; {episodes_kept}/{episodes_total} episodes passed reward filter")
        return
    rewards = [r["reward"] for r in rows]
    msg_lens = [len(r["messages"]) for r in rows]
    bins = [0] * 10
    for r in rewards:
        idx = min(9, max(0, int(r * 10)))
        bins[idx] += 1
    print(
        f"[generate_sft_data] {episodes_kept}/{episodes_total} episodes passed reward filter "
        f"→ {len(rows)} event-window rows written"
    )
    print(
        f"  reward: min={min(rewards):.3f} max={max(rewards):.3f} "
        f"mean={sum(rewards)/len(rewards):.3f}"
    )
    print(f"  reward histogram (0.0..1.0 in 10 bins): {bins}")
    print(f"  messages/row (event window): min={min(msg_lens)} max={max(msg_lens)} avg={sum(msg_lens)//len(msg_lens)}")


# ---------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    """The mainline CLI surface, as a parser a wrapper entry point can extend.

    Split out of ``parse_args`` so ``generate_sft_data_api`` can add its
    backend-specific flags to THIS parser instead of duplicating ~180 argument
    definitions that would then drift.
    """
    p = argparse.ArgumentParser(description="Generate SFT trajectories via teacher rollouts.")
    p.add_argument("--dataset", choices=["locomo", "longmemeval"], default="locomo")
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--harness-version", default="v4_3",
                   help="Agentic harness version to build the teacher rollout wiring from "
                        "(uni_mem/harness/versions/). Bakes into the SFT parquet's "
                        "harness.json (version + spec_hash) so the data can be hard-checked "
                        "against the RL config.")
    p.add_argument("--max-event-steps", type=int, default=12,
                   help="Agentic env per-event step cap. <=0 disables event timeout.")
    p.add_argument("--agentic-search-limit", type=int, default=10,
                   help="Agentic ingest/default memory_search result floor and schema default.")
    p.add_argument("--agentic-query-search-limit", type=int, default=20,
                   help="Agentic query memory_search result floor for broad/list recall.")
    p.add_argument("--agentic-search-max-limit", type=int, default=200,
                   help="Agentic memory_search hard cap after applying event-specific floors.")
    p.add_argument("--no-strict-agentic-protocol", action="store_true",
                   help="Disable agentic hard protocol gates for compatibility/debugging.")
    p.add_argument("--search-limit-mode", choices=["floor", "cap_only"], default=None,
                   help="Override the harness version's search_limit_mode. Default None = "
                        "use the spec value (HASHED field — overriding changes spec_hash).")
    p.add_argument("--max-searches-per-event", type=int, default=None,
                   help="Override the harness version's per-event executed-search budget "
                        "(0 = unlimited). Default None = use the spec value.")
    p.add_argument("--recent-dialogue", choices=["off", "window", "tool"], default=None,
                   help=("Recent-dialogue context for chunked ingest: 'off' (none; default), "
                         "'window' (pre-inject the last k same-session turns), or 'tool' "
                         "(expose read_recent_dialogue). NOTE: window/tool change the ingest "
                         "prompt, so they bake into the SFT parquet — must match the eval/RL mode."))
    p.add_argument("--recent-dialogue-k", type=int, default=None,
                   help="Number of preceding same-session turns for --recent-dialogue (window size / tool default).")
    p.add_argument("--memory-id-alias", action=argparse.BooleanOptionalAction, default=True,
                   help="Show memory ids to the teacher as short episode-local aliases "
                        "(m1, m2, ...) + compact result lines instead of full-UUID JSON. "
                        "Changes the policy's observation, so it BAKES INTO the SFT parquet "
                        "— must match the eval/RL mode (CLAUDE.md §4). DEFAULT ON.")
    p.add_argument(
        "--data-source",
        choices=["registry", "json"],
        default="registry",
        help="registry: load via rllm DatasetRegistry (remote). json: parse raw_data JSON.",
    )
    p.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Override raw JSON path (only used with --data-source json).",
    )

    p.add_argument("--num-tasks", type=int, default=2, help="-1 for all tasks in split. "
                   "Default 2 (smoke); raise for the real run.")
    p.add_argument("--trajectories-per-task", type=int, default=4,
                   help="How many rollout episodes per task (each re-ingests the WHOLE "
                        "conversation and samples a fresh --qa-sample-size QA subset). "
                        "Default 4 gives ingest-decision + QA-subset diversity across runs; "
                        "note it re-pays the (chunk<K) ingest cost per episode (≈4x ingest). "
                        "Set 1 to amortize a single ingest over all QAs (use with --qa-sample-size 0).")
    p.add_argument("--qa-sample-size", type=int, default=30,
                   help="QAs answered per episode. With --qa-sampling upfront (default) "
                        "sampled PER TRAJECTORY before the rollout (reproducible via --seed; "
                        "different trajectories of a task get different subsets → coverage). "
                        "Default 30 bounds each episode's length/cost. 0 = ALL QAs (full "
                        "coverage in one pass; pair with --trajectories-per-task 1).")
    p.add_argument("--max-assistant-turns", type=int, default=-1,
                   help="Hard cap on TOTAL teacher turns per episode (ingest + QA SHARE it). "
                        "-1 (default) follows --max-steps so it never trips before a full "
                        "conversation finishes; a chunk<K LoCoMo episode has hundreds of events, "
                        "so a low value would force-finish mid-ingest.")
    p.add_argument("--max-steps", type=int, default=300000,
                   help="Global env step budget (and the --max-assistant-turns=-1 fallback).")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--ingestion-chunk-size", type=int, default=None,
                   help="Within each session, split turns into chunks of this size "
                        "(spec_hash field). Unset = use the harness version's spec "
                        "value, so the parquet stays manifest-compatible with RL. "
                        "0 = single-decision whole-conversation ingestion; >=1 = that many "
                        "turns per ingest event.")

    # --- external answerer (mirrors run_eval_teacher; DEFAULT ON). The teacher only
    # retrieves + finish_event and a frozen answerer synthesizes each answer inside
    # the env's query event; reward = F1(external answer, gold) — the RL objective.
    p.add_argument("--external-answerer", action=argparse.BooleanOptionalAction, default=True,
                   help="Frozen external-answerer path (DEFAULT ON, matches run_eval_teacher). "
                        "--no-external-answerer keeps answer_query and the teacher self-answers.")
    p.add_argument("--answerer-model", default="gpt-4o")
    p.add_argument("--answerer-base-url", default=None,
                   help="OpenAI-compatible relay for the external answerer. Defaults to $OPENAI_BASE_URL.")
    p.add_argument("--answerer-api-key", default=None,
                   help="API key for the external answerer. Defaults to $OPENAI_API_KEY.")
    p.add_argument("--answerer-max-tokens", type=int, default=512)
    p.add_argument("--answerer-max-retries", type=int, default=10)
    p.add_argument("--answerer-timeout", type=float, default=60.0)
    p.add_argument("--answerer-backoff-initial", type=float, default=1.0)
    p.add_argument("--answerer-backoff-max", type=float, default=60.0)

    # --- eval-parity knobs (env behavior; not all hashed, but kept identical to
    # run_eval_teacher so the SFT rollout is byte-for-byte the eval rollout).
    p.add_argument("--max-prompt-length", type=int, default=32768,
                   help="Only used to DERIVE the default --max-event-output-tokens budget "
                        "(the in-MDP context guard). Match your eval value.")
    p.add_argument("--max-event-output-tokens", type=int, default=-1,
                   help="Per-event soft budget on cumulative tool-output tokens. -1 derives "
                        "from --max-prompt-length; 0 disables the gate.")
    p.add_argument("--max-consecutive-invalid", type=int, default=3,
                   help="Force-advance an event after this many CONSECUTIVE invalid actions.")
    p.add_argument("--max-consecutive-duplicate-search", type=int, default=3,
                   help="Force-advance an event after this many CONSECUTIVE duplicate searches.")

    p.add_argument("--teacher", choices=["openai", "anthropic", "api", "mock"], default="openai",
                   help="Teacher backend. 'api' targets a hosted OpenAI-compatible endpoint "
                        "serving a THINKING model (Qwen3-*-Thinking / GLM) — use the "
                        "generate_sft_data_api entry point, which adds the sampling-profile / "
                        "thinking-strip / streaming flags this bare parser has no knobs for.")
    p.add_argument("--teacher-model", default=None)
    p.add_argument("--teacher-api-key", default=None)
    p.add_argument("--teacher-base-url", default=None)
    p.add_argument("--teacher-retries", type=int, default=3,
                   help="Client FAST in-call retry budget (short backoff). A sustained "
                        "outage is handled by --teacher-turn-retries below.")
    p.add_argument("--teacher-turn-retries", type=int, default=5,
                   help="Episode-level retry budget for a TRANSIENT teacher failure "
                        "(connection reset / 429 / 5xx that survived --teacher-retries). "
                        "teacher.chat is a pure read before env.step, so replaying the turn "
                        "is idempotent — lets a long rollout ride out a relay outage instead "
                        "of aborting mid-episode. A PERMANENT 4xx is NOT retried. 0 disables.")
    p.add_argument("--teacher-turn-backoff-base", type=float, default=5.0,
                   help="Base seconds for the episode-level transient-retry backoff "
                        "(wait = min(cap, base * 2**attempt)).")
    p.add_argument("--teacher-turn-backoff-cap", type=float, default=60.0,
                   help="Max seconds per episode-level transient-retry backoff step.")
    p.add_argument("--teacher-temperature", type=float, default=0.2)
    p.add_argument("--teacher-max-tokens", type=int, default=1024)

    p.add_argument(
        "--row-shape",
        choices=["episode", "event"],
        default="event",
        help="How a kept episode becomes parquet rows. 'event' (default) = one row "
             "per event window (system + one event's turns), matching what the RL "
             "agent conditions each model call on and keeping rows inside the "
             "trainer's max_length — a chunk<K episode is hundreds of events and "
             "would otherwise be right-truncated to just the opening ingest. "
             "'episode' = one row per whole episode.",
    )
    p.add_argument(
        "--qa-sampling",
        choices=["env", "upfront"],
        default="upfront",
        help="Where --qa-sample-size is applied. 'upfront' (default) = sample per "
             "(task, traj_idx) before the rollout, so task['qa_pairs'] equals exactly "
             "the QAs answered — required for a non-empty judge sidecar when the "
             "sample is smaller than the QA total (build_eval_records aligns "
             "per_qa_f1 by index). 'env' = the env samples per episode.",
    )
    p.add_argument(
        "--exclude-categories",
        default="5",
        help="Comma-separated LoCoMo categories excluded BOTH from the reward used "
             "for filtering AND from --qa-sampling upfront (default 5 = adversarial: "
             "no gold, not judged), so every answered QA is scorable. Empty keeps all.",
    )

    p.add_argument(
        "--rollout-impl",
        choices=["native", "teacher"],
        default="teacher",
        help="Which teacher-rollout implementation drives the episode. "
             "'teacher' (default) = sft/teacher_rollout.run_eval_episode_async, the "
             "legacy stack's validated path: per-turn retry on transient outages, "
             "<tool_call> prose fallback parsing, and event-window trimming of the "
             "API history. 'native' = sft/rollout.run_teacher_episode_async. Both "
             "return the same Trajectory shape (last Step.chat_completions + reward), "
             "so the downstream reward filter / parquet writer is unchanged.",
    )

    p.add_argument("--reward-threshold", type=float, default=0.4)

    p.add_argument(
        "--use-mock-mem0",
        action="store_true",
        help="Use in-memory MockMemory; no Qdrant / mem0ai needed (smoke).",
    )
    p.add_argument(
        "--mem0-config-yaml",
        type=Path,
        default=None,
        help="YAML config dict passed to Mem0Factory.configure(). Required for real Mem0.",
    )
    # The shared mem0 sweep knobs (--embedder-model / --embedder-dims /
    # --collection-name / --memllm-* / --mem0-override), same spelling as run_eval and
    # run_mem0_baseline. WITHOUT these, the yaml's embedder is unoverridable here while
    # every other entry point overrides it — and the embedder is not in spec_hash, so
    # nothing downstream would catch the mismatch.
    # NOTE: when --embedder-model is given without --collection-name, the auto-derive
    # in overrides_from_args picks 'rl4memory_baseline__<model>', which carries no dim.
    # qdrant pins vector dims per collection, so pass --collection-name explicitly.
    add_mem0_override_args(p)

    p.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/sft/sft_data.parquet"),
        help="Output parquet path.",
    )
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--dump-records", action=argparse.BooleanOptionalAction, default=True,
                   help="Also write <output_stem>.qa_records.json (per-trajectory predictions "
                        "+ gold + evidence, via build_eval_records) next to the parquet. Needed "
                        "for the separate LLM-judge script — the windowed parquet has no "
                        "predictions/ids. DEFAULT ON.")
    p.add_argument("--dump-trajectories", action="store_true",
                   help="Also dump the FULL per-trajectory chat histories under "
                        "<output_stem>_trajectories/ (by_conv/<task_id>.json). Feeds the "
                        "markdown visualizer (visualize_trajectory_md.py). Off by default.")

    p.add_argument("--skip-preflight", action="store_true",
                   help="Skip the startup service probes (teacher / answerer / embedder "
                        "+ dims / qdrant). Same spelling as run_eval's flag. The resolved "
                        "service config is still printed.")
    p.add_argument("--preflight-timeout", type=float, default=20.0,
                   help="Per-probe timeout for the startup preflight, in seconds.")
    p.add_argument("--progress-interval", type=float, default=60.0,
                   help="Seconds between [progress] heartbeat lines during the rollout "
                        "(one summary line + one line per running episode). 0 disables. "
                        "Per-episode completion lines are always printed.")

    return p


def finalize_args(args: argparse.Namespace) -> argparse.Namespace:
    """Post-parse defaulting shared by every entry point built on ``build_parser``.

    The 'api' backend has no default model: which thinking model a relay serves is
    a deployment fact, and silently filling in an OpenAI name would send a request
    that fails far from its cause. It is left None; the api entry point rejects it.
    """
    if args.teacher_model is None and args.teacher != "api":
        args.teacher_model = (
            DEFAULT_OPENAI_MODEL if args.teacher == "openai" else DEFAULT_ANTHROPIC_MODEL
        )
    return args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return finalize_args(build_parser().parse_args(argv))


def _write_teacher_provenance(args, path: Path) -> None:
    """Record WHICH teacher produced this parquet, next to the harness manifest.

    ``harness.json`` pins the prompts/tools/env (``spec_hash``), but the teacher is
    not part of the harness spec — so two parquets with an identical ``spec_hash``
    can come from completely different teachers. Since swapping the teacher is the
    single biggest lever on SFT data quality, the identity is worth persisting.
    Purely informational: nothing validates against it, and it does NOT affect
    ``spec_hash``.
    """
    info = {
        "teacher": args.teacher,
        "teacher_model": args.teacher_model,
        "teacher_base_url": args.teacher_base_url,
        "teacher_temperature": args.teacher_temperature,
        "teacher_max_tokens": args.teacher_max_tokens,
        "answerer_model": getattr(args, "answerer_model", None),
        "external_answerer": bool(getattr(args, "external_answerer", False)),
        "harness_version": args.harness_version,
    }
    extra = getattr(args, "teacher_provenance", None)
    if isinstance(extra, dict):
        info.update(extra)
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


def run(args: argparse.Namespace) -> int:
    """Generate the SFT data for an already-parsed ``args``.

    Split from ``main`` so a wrapper entry point can parse an extended CLI, wire
    ``args.teacher_factory``, and then reuse this body verbatim instead of forking it.
    """
    # Same helper the six eval entry points use: installs a root handler AND mutes
    # httpx/mem0/qdrant per-request INFO. Without the muting, httpx alone logs one
    # line per HTTP call — teacher, answerer, every embedding, every qdrant read —
    # which buries the preflight report and progress heartbeat this entry point
    # exists to print.
    configure_eval_logging()

    # Mem0 first — must be configured before any env.reset() spins up a run_id.
    _configure_mem0(args)

    # Probe every service the rollout needs BEFORE spending episodes on it. A dead or
    # misnamed embedder otherwise surfaces as ``error: ...`` tool outputs rendered back
    # into the trajectories: the rollout keeps running and writes garbage SFT rows,
    # having burned the entire teacher-API budget.
    if getattr(args, "skip_preflight", False):
        _log_resolved_services(args, Mem0Factory.current_config())
        logger.warning("[sft-preflight] skipped (--skip-preflight)")
    elif not _sft_preflight(args):
        logger.error(
            "[sft-preflight] aborting before rollout — fix the failing service(s) above, "
            "or pass --skip-preflight to proceed anyway"
        )
        return 1

    # Frozen external answerer (None with --no-external-answerer) + versioned harness
    # wiring, built with mode="eval" so the SFT rollout == the run_eval_teacher rollout.
    answerer = _build_answerer(args)
    built = _build_sft_harness(args, answerer)

    # Load tasks.
    if args.data_source == "registry":
        rows = _load_from_registry(args.dataset, args.split)
    else:
        rows = _load_from_json(args.dataset, args.data_path)

    if args.num_tasks > 0 and args.num_tasks < len(rows):
        rng = random.Random(args.seed)
        rng.shuffle(rows)
        rows = rows[: args.num_tasks]

    # Build the (task, traj_idx) work list. With --qa-sampling upfront the QA
    # subset is fixed here (see _sample_task_qas) so each episode's
    # task["qa_pairs"] == the QAs it answered; 'env' leaves it to the env.
    if args.qa_sampling == "upfront":
        sample_exclude = _parse_exclude_categories(args.exclude_categories)
        work: list[tuple[dict, int]] = [
            (_sample_task_qas(task, args.qa_sample_size, traj_idx, args.seed, sample_exclude),
             traj_idx)
            for traj_idx in range(args.trajectories_per_task)
            for task in rows
        ]
    else:
        work = [
            (task, traj_idx) for traj_idx in range(args.trajectories_per_task) for task in rows
        ]
    print(
        f"[generate_sft_data] dataset={args.dataset}/{args.split} source={args.data_source} "
        f"tasks={len(rows)} trajectories={len(work)} teacher={args.teacher} "
        f"rollout_impl={args.rollout_impl} row_shape={args.row_shape} "
        f"qa_sampling={args.qa_sampling} mock_mem0={args.use_mock_mem0}"
    )

    # Arm the shared progress tracker. The envs already report task_started /
    # task_progress / task_done (agentic_memory_env.py, memory_env.py); the tracker is
    # a disabled-by-default singleton, so until now those calls were no-ops here and
    # only run_eval saw progress. ``enable`` counts EPISODES (len(work)), matching the
    # ticker in _run_all.
    prog_stop = None
    if args.progress_interval > 0:
        progress.enable(len(work))
        prog_stop = progress.start_heartbeat(args.progress_interval, logger)
    try:
        trajectories = asyncio.run(_run_all(args, work, built))
    finally:
        if prog_stop is not None:
            prog_stop()
        progress.reset()
    by_status = Counter("ok" if t is not None else "failed" for t in trajectories)
    print(f"[generate_sft_data] rollout status: {dict(by_status)}")

    # Per-episode reward (with --reward-threshold 0.0, every episode is kept).
    _print_per_trajectory_reward(trajectories)

    episodes_kept = sum(
        1 for t in trajectories if t is not None and t.reward >= args.reward_threshold
    )
    rows_out = _filter_and_clean(trajectories, args.reward_threshold, args.row_shape)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if rows_out:
        import pandas as pd  # lazy

        pd.DataFrame(rows_out).to_parquet(args.output, index=False)
        print(f"[generate_sft_data] wrote {len(rows_out)} rows → {args.output}")
    else:
        # Still emit an empty file marker so downstream knows the run completed.
        args.output.write_bytes(b"")
        print(f"[generate_sft_data] no rows passed reward_threshold={args.reward_threshold}; wrote empty file")

    # A3 manifest: stamp the parquet dir with the harness version + spec_hash so
    # the data can be hard-checked against the RL config (Phase B transfers this
    # into the SFT checkpoint). Written even on an empty parquet — the binding is
    # to the harness, not the row count.
    manifest_path = harness_manifest.write_manifest(args.output.parent, built.manifest())
    print(f"[generate_sft_data] wrote harness manifest → {manifest_path}")

    # Teacher identity next to the harness stamp — same spec_hash, different teacher
    # is otherwise indistinguishable after the fact (see _write_teacher_provenance).
    teacher_path = args.output.parent / "teacher.json"
    _write_teacher_provenance(args, teacher_path)
    print(f"[generate_sft_data] wrote teacher provenance → {teacher_path}")

    # Sidecar predictions for the separate LLM-judge script (records.json is the
    # judge's input, NOT the parquet — see _write_qa_records). Filtered to the SAME
    # episodes kept in the parquet so the judge scores what training actually uses.
    if args.dump_records:
        kept_trajs = [
            t for t in trajectories
            if t is not None and t.reward >= args.reward_threshold
        ]
        records_path = args.output.parent / (args.output.stem + ".qa_records.json")
        n_qa = _write_qa_records(kept_trajs, records_path, args.harness_version)
        print(f"[generate_sft_data] wrote {n_qa} QA records ({len(kept_trajs)} trajectories) → {records_path}")

    # Full per-trajectory chat histories for the markdown visualizer. ALL trajectories
    # (not just reward-passing ones) so you can inspect why a low-reward one failed.
    if args.dump_trajectories:
        from ..eval.trajectory_dump import dump_trajectories

        traj_dir = args.output.parent / (args.output.stem + "_trajectories")
        dump_trajectories([t for t in trajectories if t is not None], traj_dir)
        print(f"[generate_sft_data] dumped full trajectories → {traj_dir}")

    _summarize(rows_out, episodes_total=len(work), episodes_kept=episodes_kept)

    # Final cleanup of the factory in case caller imports this main and reuses the process.
    Mem0Factory.reset_all() if hasattr(Mem0Factory, "reset_all") else None
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
