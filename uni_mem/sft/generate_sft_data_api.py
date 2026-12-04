"""Generate SFT data with a hosted THINKING teacher over an API (Qwen3 / GLM).

Same pipeline as ``generate_sft_data`` — same harness, env, external answerer,
reward filter and parquet — with the teacher swapped for a relay-served thinking
model. Every mainline flag applies verbatim.

Two independent paths, selected by ``--eval-teacher`` (DEFAULT 1)
=================================================================

**Path A — ``--eval-teacher 1`` (default): appraise the teacher, then stop.**
Runs the rollout and writes ONLY the judge sidecar
(``<output_stem>.qa_records.json``), then returns. No parquet is written.
Answer the question "is this teacher worth distilling?" — run
``judge_sft_records.py`` on the sidecar for a per-trajectory J-score — before
paying for a full generation run.

The sidecar is produced by the SAME ``_write_qa_records`` /
``build_eval_records`` the generation path uses, so the two files are
field-identical and one judge script reads both. (This overlaps with
``run_eval_teacher``, which measures the same thing but emits run_eval's flat
``records.json`` + report; emitting the sidecar shape instead is what lets
``judge_sft_records`` score train-split teacher data per trajectory.)

**Path B — ``--eval-teacher 0``: generate.** Delegates to
``generate_sft_data.run()`` unchanged: parquet + sidecar + harness.json +
teacher.json + summary.

The paths never run in the same invocation, so their outputs cannot clobber each
other and the cost of each is exactly one rollout pass. Point them at different
``--output`` directories.

Temperature is a per-path knob, not a mode: ``--eval-teacher-temperature``
defaults to the profile's sampling temperature. Note the Qwen3-Thinking model
card explicitly warns against greedy decoding (temperature 0) — it degrades into
endless repetition — so a deterministic appraisal is available (pass ``0``) but
is NOT the default.

Explicit endpoints
------------------
The teacher's and the answerer's base_url/api_key must all be passed explicitly.
The underlying clients fall back to ``$OPENAI_BASE_URL`` / ``$OPENAI_API_KEY``,
and with two different endpoints in play that fallback is a silent-corruption
hazard: an answerer that lands on the teacher's endpoint asks for a model it does
not serve, which does not crash the run — it just zeroes the reward that the
filter and every downstream J-score depend on. So a missing endpoint is a startup
error, not a runtime surprise.

Adding a model family
---------------------
``--teacher-profile`` selects an entry in
``api_teacher_client.API_TEACHER_PROFILES``. Supporting GLM (or the next model)
is a profile entry — sampling defaults, trace delimiters, extra_body, transport,
streaming — not a code change here.
"""
from __future__ import annotations

import argparse
import asyncio
import random
import sys
from collections import Counter

from . import generate_sft_data as gsd
from .api_teacher_client import (
    API_TEACHER_PROFILES,
    DEFAULT_PROFILE,
    ApiTeacherClient,
    TeacherStats,
    profile_with_overrides,
    resolve_profile,
)


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = gsd.build_parser()
    p.description = (
        "Generate SFT trajectories with a hosted thinking teacher (Qwen3 / GLM), "
        "or appraise that teacher first with --eval-teacher 1."
    )

    g = p.add_argument_group("teacher appraisal vs generation")
    g.add_argument("--eval-teacher", type=int, choices=[0, 1], default=1,
                   help="1 (DEFAULT) = APPRAISAL path: run the rollout, write only "
                        "<output_stem>.qa_records.json, and return WITHOUT writing a "
                        "parquet. Feed that file to judge_sft_records.py to decide whether "
                        "this teacher is worth distilling. 0 = GENERATION path: the full "
                        "generate_sft_data run (parquet + sidecar + manifests). The two "
                        "paths never run together — use separate --output dirs.")
    g.add_argument("--eval-teacher-temperature", type=float, default=None,
                   help="Sampling temperature for the appraisal path only. Default = the "
                        "profile's temperature (0.6 for qwen3-thinking). Pass 0 for a "
                        "deterministic appraisal, but note the Qwen3-Thinking model card "
                        "warns greedy decoding degrades into endless repetition.")

    t = p.add_argument_group("api teacher (hosted thinking model)")
    t.add_argument("--teacher-profile", choices=sorted(API_TEACHER_PROFILES), default=DEFAULT_PROFILE,
                   help="Model-family defaults: sampling params, thinking-trace handling, "
                        "tool-call transport and streaming. Every knob below overrides it. "
                        f"Default {DEFAULT_PROFILE}.")
    t.add_argument("--teacher-stream", choices=["auto", "on", "off"], default="auto",
                   help="Streaming. 'auto' (default) takes the profile's value and, when that "
                        "is off, arms a one-way fallback: a 400 saying the endpoint needs "
                        "streaming flips this client to streaming and retries. Thinking-only "
                        "deployments reject non-streaming outright, and streaming also avoids "
                        "gateway timeouts on multi-minute generations.")
    t.add_argument("--teacher-top-p", type=float, default=None, help="Override the profile's top_p.")
    t.add_argument("--teacher-top-k", type=int, default=None,
                   help="Override top_k (a vendor extension, sent via extra_body).")
    t.add_argument("--teacher-min-p", type=float, default=None,
                   help="Override min_p (vendor extension, sent via extra_body).")
    t.add_argument("--teacher-presence-penalty", type=float, default=None,
                   help="presence_penalty; the Qwen3-2507 card suggests 0-2 to curb repetition "
                        "in very long generations. Unset = not sent.")
    t.add_argument("--teacher-enable-thinking", action=argparse.BooleanOptionalAction, default=None,
                   help="Set chat_template_kwargs.enable_thinking. Meaningful for models whose "
                        "template gates thinking (GLM); the Qwen3-*-Thinking-2507 checkpoints "
                        "always think and ignore it. Unset = profile value.")
    t.add_argument("--teacher-strip-thinking", action=argparse.BooleanOptionalAction, default=None,
                   help="Strip <think> traces out of assistant content (DEFAULT ON for thinking "
                        "profiles). This is what keeps reasoning out of the SFT target — turn it "
                        "off only to inspect raw teacher output, never for a real data run.")
    t.add_argument("--teacher-tool-transport", choices=["native", "prose"], default=None,
                   help="'native' (profile default) sends tool_choice=auto and expects structured "
                        "tool_calls back. 'prose' omits tool_choice and parses <tool_call> text "
                        "out of the content instead — the escape hatch for an endpoint that does "
                        "no server-side tool parsing.")
    t.add_argument("--teacher-timeout", type=float, default=600.0,
                   help="Per-request timeout (s). A thinking turn generates thousands of tokens, "
                        "so the SDK's 60s default would abort healthy generations.")
    t.add_argument("--teacher-truncate-escalate", action=argparse.BooleanOptionalAction, default=True,
                   help="When a turn hits max_tokens mid-thought and yields no tool call, retry "
                        "it once at double the budget. DEFAULT ON.")
    t.add_argument("--teacher-truncate-escalate-cap", type=int, default=32768,
                   help="Ceiling for the escalated retry's max_tokens.")

    # `None` here means "let the profile decide"; the inherited 1024 default would
    # truncate virtually every thinking turn.
    p.set_defaults(teacher="api", teacher_max_tokens=None, teacher_temperature=None)
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return gsd.finalize_args(build_parser().parse_args(argv))


# ---------------------------------------------------------------- guards


def _require_explicit_endpoints(args) -> None:
    """Every endpoint must be named on the command line. No env fallback.

    Two DIFFERENT endpoints are in play (the thinking teacher and the frozen
    answerer) but the clients share one pair of fallback env vars. Whichever one
    those point at, the other silently inherits it. For the answerer that failure
    is invisible where it matters: the run completes, the reward is zero, and the
    reward filter plus every downstream J-score are quietly meaningless.

    So this is a startup error listing EVERYTHING missing at once, rather than a
    sequence of one-at-a-time failures discovered across successive launches.
    """
    missing: list[str] = []
    if not args.teacher_model:
        missing.append("--teacher-model        (e.g. qwen3-235b-a22b-thinking-2507)")
    if not args.teacher_base_url:
        missing.append("--teacher-base-url     (the relay serving the thinking model)")
    if not args.teacher_api_key:
        missing.append("--teacher-api-key")
    if getattr(args, "external_answerer", False):
        if not args.answerer_base_url:
            missing.append("--answerer-base-url    (the relay serving --answerer-model)")
        if not args.answerer_api_key:
            missing.append("--answerer-api-key")
    if not missing:
        return
    raise SystemExit(
        "[generate_sft_data_api] missing required endpoint arguments:\n"
        + "\n".join(f"    {m}" for m in missing)
        + "\n  These are REQUIRED rather than defaulted from $OPENAI_BASE_URL / $OPENAI_API_KEY.\n"
          "  The teacher and the answerer are different endpoints sharing one pair of fallback\n"
          "  env vars, so an implicit default sends one of them to the wrong host. For the\n"
          "  answerer that does not crash — it just zeroes the reward for the whole run.\n"
          "  (Pass --no-external-answerer for the self-answer ablation, which needs no answerer.)"
    )


# ---------------------------------------------------------------- teacher wiring


def _resolve_profile(args, *, temperature=None):
    """Fold the CLI overrides into the chosen profile. Unset flags keep profile values.

    ``temperature`` is passed explicitly by each path (the appraisal path has its
    own knob) rather than read off args, so the two paths cannot accidentally
    share one value.
    """
    prof = resolve_profile(args.teacher_profile)

    extra = dict(prof.extra_body)
    if args.teacher_top_k is not None:
        extra["top_k"] = args.teacher_top_k
    if args.teacher_min_p is not None:
        extra["min_p"] = args.teacher_min_p
    if args.teacher_presence_penalty is not None:
        extra["presence_penalty"] = args.teacher_presence_penalty
    if args.teacher_enable_thinking is not None:
        ctk = dict(extra.get("chat_template_kwargs") or {})
        ctk["enable_thinking"] = bool(args.teacher_enable_thinking)
        extra["chat_template_kwargs"] = ctk

    strip_mode = None
    if args.teacher_strip_thinking is not None:
        strip_mode = "think_tag" if args.teacher_strip_thinking else "none"

    return profile_with_overrides(
        prof,
        temperature=temperature,
        top_p=args.teacher_top_p,
        max_tokens=args.teacher_max_tokens,
        extra_body=extra,
        strip_mode=strip_mode,
        tool_transport=args.teacher_tool_transport,
    )


def _install_teacher(args, prof, stats: TeacherStats) -> None:
    """Wire ``args.teacher_factory`` (the hook ``_make_teacher`` checks first).

    ``generate_sft_data`` builds a FRESH teacher per episode and runs episodes in
    worker threads; they share one ``stats`` object so the end-of-run self-check
    sees the whole run.
    """

    def teacher_factory(a, _task=None):
        return ApiTeacherClient(
            model=a.teacher_model,
            base_url=a.teacher_base_url,
            api_key=a.teacher_api_key,
            profile=prof,
            stream=a.teacher_stream,
            max_retries=a.teacher_retries,
            timeout=a.teacher_timeout,
            truncate_escalate=a.teacher_truncate_escalate,
            truncate_escalate_cap=a.teacher_truncate_escalate_cap,
            stats=stats,
        )

    args.teacher_factory = teacher_factory
    # Mirror the resolved values onto the mainline fields so teacher.json records
    # what was actually sent rather than the unresolved None.
    args.teacher_temperature = prof.temperature
    args.teacher_max_tokens = prof.max_tokens
    args.teacher_provenance = {
        "teacher_profile": prof.name,
        "top_p": prof.top_p,
        "extra_body": prof.extra_body,
        "strip_mode": prof.strip_mode,
        "tool_transport": prof.tool_transport,
        "stream": args.teacher_stream,
        "endpoint_hint": prof.endpoint_hint,
    }


def _describe(args, prof, path: str) -> None:
    print(f"[generate_sft_data_api] PATH = {path}")
    print(
        f"[generate_sft_data_api] teacher: model={args.teacher_model} "
        f"base_url={args.teacher_base_url} profile={prof.name} "
        f"temp={prof.temperature} top_p={prof.top_p} max_tokens={prof.max_tokens} "
        f"stream={args.teacher_stream} strip={prof.strip_mode} "
        f"transport={prof.tool_transport} extra={prof.extra_body}"
    )
    if prof.strip_mode == "think_tag" and prof.temperature == 0.0:
        print(
            "[generate_sft_data_api] WARNING: temperature 0 on a thinking model. The Qwen3 "
            "model card warns greedy decoding degrades into endless repetition; watch "
            "truncated_no_action / escalation_failed in the run summary."
        )


# ---------------------------------------------------------------- path A: appraisal


def run_eval_teacher(args) -> int:
    """Rollout at ``--eval-teacher-temperature``, write the judge sidecar, return.

    Deliberately NOT built on ``generate_sft_data.run()``: that function's job is
    to produce training data (reward filtering, row windowing, parquet, harness
    manifest), none of which applies to appraising a teacher. It reuses the same
    building blocks instead, so the two paths share their setup semantics without
    one having to no-op its way through the other's steps.

    Every rolled-out episode is recorded — unlike the generation path there is no
    reward filter, because the point is to MEASURE the teacher, and dropping its
    weak episodes before judging would flatter the score.
    """
    # Mem0 first — must be configured before any env.reset() spins up a run_id.
    gsd._configure_mem0(args)

    answerer = gsd._build_answerer(args)
    built = gsd._build_sft_harness(args, answerer)

    if args.data_source == "registry":
        rows = gsd._load_from_registry(args.dataset, args.split)
    else:
        rows = gsd._load_from_json(args.dataset, args.data_path)

    if args.num_tasks > 0 and args.num_tasks < len(rows):
        rng = random.Random(args.seed)
        rng.shuffle(rows)
        rows = rows[: args.num_tasks]

    # Same up-front QA sampling as the generation path: it keeps
    # task["qa_pairs"] equal to exactly the QAs answered, which build_eval_records
    # requires (it aligns per_qa_f1 to qa_pairs by index and drops the trajectory
    # otherwise — a mismatch here would silently produce an EMPTY sidecar).
    if args.qa_sampling == "upfront":
        from ..eval.legacy_runner import _parse_exclude_categories

        sample_exclude = _parse_exclude_categories(args.exclude_categories)
        work = [
            (gsd._sample_task_qas(task, args.qa_sample_size, traj_idx, args.seed, sample_exclude),
             traj_idx)
            for traj_idx in range(args.trajectories_per_task)
            for task in rows
        ]
    else:
        work = [
            (task, traj_idx)
            for traj_idx in range(args.trajectories_per_task)
            for task in rows
        ]

    print(
        f"[eval-teacher] dataset={args.dataset}/{args.split} source={args.data_source} "
        f"tasks={len(rows)} trajectories={len(work)} harness={args.harness_version} "
        f"qa_sampling={args.qa_sampling} mock_mem0={args.use_mock_mem0}"
    )

    trajectories = asyncio.run(gsd._run_all(args, work, built))
    by_status = Counter("ok" if t is not None else "failed" for t in trajectories)
    print(f"[eval-teacher] rollout status: {dict(by_status)}")

    gsd._print_per_trajectory_reward(trajectories)

    kept = [t for t in trajectories if t is not None]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records_path = args.output.parent / (args.output.stem + ".qa_records.json")
    n_qa = gsd._write_qa_records(kept, records_path, args.harness_version)
    print(
        f"[eval-teacher] wrote {n_qa} QA records ({len(kept)} trajectories) → {records_path}"
    )

    teacher_path = args.output.parent / "teacher.json"
    gsd._write_teacher_provenance(args, teacher_path)
    print(f"[eval-teacher] wrote teacher provenance → {teacher_path}")

    if args.dump_trajectories:
        from ..eval.trajectory_dump import dump_trajectories

        traj_dir = args.output.parent / (args.output.stem + "_trajectories")
        dump_trajectories(kept, traj_dir)
        print(f"[eval-teacher] dumped full trajectories → {traj_dir}")

    print(
        "[eval-teacher] NO parquet written (appraisal path). Next:\n"
        f"    python -m uni_mem.sft.judge_sft_records --records {records_path}\n"
        "  Then re-run with --eval-teacher 0 and a fresh --output to generate training data."
    )
    return 0


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _require_explicit_endpoints(args)

    stats = TeacherStats()
    appraise = bool(args.eval_teacher)

    # Each path resolves its OWN temperature; the appraisal knob never leaks into
    # generation and vice versa.
    prof = _resolve_profile(
        args,
        temperature=args.eval_teacher_temperature if appraise else args.teacher_temperature,
    )
    _install_teacher(args, prof, stats)
    _describe(args, prof, "APPRAISAL (--eval-teacher 1)" if appraise else "GENERATION (--eval-teacher 0)")

    try:
        return run_eval_teacher(args) if appraise else gsd.run(args)
    finally:
        # Printed even on failure — when a run dies, "did the relay separate the
        # reasoning / return structured tool calls?" is the first question.
        print(stats.format_report())


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
