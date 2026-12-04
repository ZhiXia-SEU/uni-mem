"""Tests for the pluggable-transport eval entry (``eval/run_eval_api.py``) and
the ``extra_body`` pass-through it depends on.

What these pin, and why each one earns its place:

* **extra_body is opt-in and per-endpoint.** Left unset, all three clients must
  emit requests BYTE-IDENTICAL to before the field existed (regression guard for
  every current run). Set, it must reach ``chat.completions.create``. This is not
  cosmetic: a relay-served Qwen3-30B-A3B REJECTS a non-streaming call without
  ``{"enable_thinking": false}``, while an OpenAI model 400s on that same field —
  so a global default is impossible and a dropped value is a broken run.
* **The judge failure mode is silent.** ``JudgeClient`` swallows call errors into
  ``is_correct=False``, so a mis-wired judge yields J-score 0.0 with a
  normal-looking report. Hence a test that the field actually reaches the client.
* **Name-collision.** ``ApiTeacherClient`` owns a public ``self.extra_body``;
  the base class stores ``self._extra_body``. Same name would silently clobber.
* **Both transports must see identical env knobs**, or a cross-arm comparison
  measures the harness instead of the model.

Pure Python: no rllm / vllm / tokenizer / GPU / network.
"""
from __future__ import annotations

import sys
import types

import pytest

from uni_mem.eval import run_eval_api as A
from uni_mem.eval import legacy_runner as legacy


# ------------------------------------------------------------------ fake SDK


def test_build_answerer_preserves_selected_prompt():
    args = A.parse_args([
        "--policy-transport", "openai_chat",
        "--policy-base-url", "http://policy/v1", "--policy-model", "p", "--policy-api-key", "k",
        "--answerer-model", "a", "--answerer-api-key", "ak",
        "--answerer-prompt", "longmemeval",
    ])
    answerer = A.build_answerer(args, memory_time_field="created_at")
    assert answerer.answerer_prompt == "longmemeval"


class _FakeCompletions:
    """Captures the kwargs of the last create() call and returns a usable reply."""

    def __init__(self, owner):
        self._owner = owner

    def create(self, **kwargs):
        self._owner.calls.append(kwargs)

        class _Msg:
            content = '{"reasoning": "ok", "label": "CORRECT"}'
            tool_calls = None

        class _Choice:
            message = _Msg()
            finish_reason = "stop"

        class _Resp:
            choices = [_Choice()]

        return _Resp()


class _FakeClient:
    """Stand-in for an ``openai.OpenAI`` instance — records create() kwargs."""

    instances: list["_FakeClient"] = []

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.calls: list[dict] = []
        self.chat = type("_Chat", (), {"completions": _FakeCompletions(self)})()
        _FakeClient.instances.append(self)


@pytest.fixture
def fake_openai(monkeypatch):
    """Inject a fake ``openai`` module into ``sys.modules``.

    The SDK isn't installed in the local env (CLAUDE.md §4) and every client here
    imports it lazily, so a module-level fake takes effect on each construct /
    call. Same approach as ``tests/test_external_answerer.py``.
    """
    mod = types.ModuleType("openai")

    class APIError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    class APITimeoutError(Exception):
        pass

    mod.APIError = APIError
    mod.APIConnectionError = APIConnectionError
    mod.APITimeoutError = APITimeoutError
    mod.OpenAI = _FakeClient

    _FakeClient.instances.clear()
    monkeypatch.setitem(sys.modules, "openai", mod)
    return _FakeClient


# --------------------------------------------------- extra_body: ExternalAnswerer


def _answerer(**kw):
    from uni_mem.utils.external_answerer import ExternalAnswerer

    return ExternalAnswerer(model="m", api_key="k", base_url="http://x/v1", **kw)


def test_answerer_omits_extra_body_by_default(fake_openai):
    """No extra_body → the kwarg is ABSENT, not None (byte-identical to before)."""
    _answerer().synthesize("q?", [])
    assert "extra_body" not in fake_openai.instances[-1].calls[-1]


def test_answerer_forwards_extra_body(fake_openai):
    _answerer(extra_body={"enable_thinking": False}).synthesize("q?", [])
    assert fake_openai.instances[-1].calls[-1]["extra_body"] == {"enable_thinking": False}


def test_answerer_extra_body_is_copied_not_aliased(fake_openai):
    """Mutating the caller's dict afterwards must not change what we send."""
    eb = {"enable_thinking": False}
    ans = _answerer(extra_body=eb)
    eb["enable_thinking"] = True
    eb["injected"] = 1
    ans.synthesize("q?", [])
    assert fake_openai.instances[-1].calls[-1]["extra_body"] == {"enable_thinking": False}


def test_answerer_empty_content_logs_response_shape_only(fake_openai, monkeypatch, caplog):
    """An empty successful completion gets diagnostics without changing retries/errors."""
    import logging

    from uni_mem.utils.external_answerer import ExternalAnswererError

    def _empty_create(self, **kwargs):
        self._owner.calls.append(kwargs)

        class _Msg:
            content = None
            reasoning_content = "trace"
            tool_calls = None

        class _Choice:
            message = _Msg()
            finish_reason = "stop"

        class _Usage:
            prompt_tokens = 11
            completion_tokens = 7
            total_tokens = 18

        class _Resp:
            id = "resp-test"
            model = "m-served"
            choices = [_Choice()]
            usage = _Usage()

        return _Resp()

    monkeypatch.setattr(_FakeCompletions, "create", _empty_create)
    answerer = _answerer(max_retries=1, max_tokens=512)

    with caplog.at_level(logging.WARNING, logger="uni_mem.utils.external_answerer"):
        with pytest.raises(ExternalAnswererError, match="external answerer failed after 1 attempts"):
            answerer.synthesize("private question", [{"memory": "private memory"}])

    diagnostic = "\n".join(caplog.messages)
    assert "answerer returned empty content" in diagnostic
    assert "response_id='resp-test'" in diagnostic
    assert "finish_reason='stop'" in diagnostic
    assert "content_len=0" in diagnostic
    assert "reasoning_content_len=5" in diagnostic
    assert "usage={'prompt_tokens': 11, 'completion_tokens': 7, 'total_tokens': 18}" in diagnostic
    assert "max_tokens=512" in diagnostic
    assert "private question" not in diagnostic
    assert "private memory" not in diagnostic


def test_answerer_transient_empty_content_is_silent_when_retry_succeeds(
    fake_openai, monkeypatch, caplog,
):
    """A recovered transient response must not add noise to a healthy run."""
    import logging

    calls = 0

    def _empty_then_ok(self, **kwargs):
        nonlocal calls
        self._owner.calls.append(kwargs)
        calls += 1

        class _Msg:
            content = None if calls == 1 else "ANSWER: ok"
            reasoning_content = "trace" if calls == 1 else None
            tool_calls = None

        class _Choice:
            message = _Msg()
            finish_reason = "stop"

        class _Resp:
            choices = [_Choice()]

        return _Resp()

    monkeypatch.setattr(_FakeCompletions, "create", _empty_then_ok)
    answerer = _answerer(max_retries=2, backoff_initial=0, backoff_max=0)

    with caplog.at_level(logging.WARNING, logger="uni_mem.utils.external_answerer"):
        assert answerer.synthesize("q?", []) == "ok"

    assert calls == 2
    assert not caplog.records


def test_answerer_survives_pickle_with_extra_body():
    """The answerer is cloudpickled into Ray actors; extra_body must ride along."""
    import pickle

    restored = pickle.loads(pickle.dumps(_answerer(extra_body={"enable_thinking": False})))
    assert restored._extra_body == {"enable_thinking": False}


# ------------------------------------------------- extra_body: OpenAITeacherClient


def test_teacher_client_omits_extra_body_by_default(fake_openai):
    from uni_mem.sft.teacher_client import OpenAITeacherClient

    OpenAITeacherClient(model="m", api_key="k").chat([{"role": "user", "content": "x"}], [])
    assert "extra_body" not in fake_openai.instances[-1].calls[-1]


def test_teacher_client_forwards_extra_body(fake_openai):
    from uni_mem.sft.teacher_client import OpenAITeacherClient

    OpenAITeacherClient(
        model="m", api_key="k", extra_body={"enable_thinking": False},
    ).chat([{"role": "user", "content": "x"}], [])
    assert fake_openai.instances[-1].calls[-1]["extra_body"] == {"enable_thinking": False}


def test_build_teacher_openai_forwards_extra_body(fake_openai):
    from uni_mem.sft.teacher_client import build_teacher

    build_teacher(
        kind="openai", model="m", api_key="k", extra_body={"enable_thinking": False},
    ).chat([{"role": "user", "content": "x"}], [])
    assert fake_openai.instances[-1].calls[-1]["extra_body"] == {"enable_thinking": False}


def test_build_teacher_anthropic_rejects_extra_body():
    """Anthropic has no equivalent field — fail loudly instead of dropping it."""
    from uni_mem.sft.teacher_client import build_teacher

    with pytest.raises(ValueError, match="OpenAI-protocol escape hatch"):
        build_teacher(kind="anthropic", model="m", extra_body={"enable_thinking": False})


def test_api_teacher_profile_and_base_extra_body_merge(fake_openai):
    """``ApiTeacherClient.extra_body`` (public) and the base ``_extra_body``
    (private) must MERGE, not clobber — they are deliberately named differently."""
    from uni_mem.sft.api_teacher_client import ApiTeacherClient, resolve_profile

    client = ApiTeacherClient(
        model="m", api_key="k", profile=resolve_profile("qwen3-thinking"),
        stream=False, extra_body={"top_k": 20},
    )
    client._extra_body = {"enable_thinking": False}  # what build_teacher would set
    sent = client._build_kwargs([{"role": "user", "content": "x"}], [])
    assert sent["extra_body"] == {"enable_thinking": False, "top_k": 20}


def test_api_teacher_profile_wins_on_key_collision(fake_openai):
    from uni_mem.sft.api_teacher_client import ApiTeacherClient, resolve_profile

    client = ApiTeacherClient(
        model="m", api_key="k", profile=resolve_profile("plain"),
        stream=False, extra_body={"shared": "profile"},
    )
    client._extra_body = {"shared": "base", "base_only": 1}
    sent = client._build_kwargs([{"role": "user", "content": "x"}], [])
    assert sent["extra_body"] == {"shared": "profile", "base_only": 1}


# --------------------------------------------------------- extra_body: JudgeClient


def test_judge_client_forwards_extra_body(fake_openai):
    """A judge that can't call its endpoint scores every record WRONG silently,
    so this field reaching the client is load-bearing for J-score validity."""
    import asyncio

    from uni_mem.eval.llm_judge import JudgeClient

    judge = JudgeClient(
        model="qwen3-30b-a3b", base_url="http://x/v1", api_key="k",
        extra_body={"enable_thinking": False},
    )
    verdict = asyncio.run(judge.judge(question="q", reference=["a"], pred="a", evidence=""))
    assert verdict["is_correct"] is True
    assert fake_openai.instances[-1].calls[-1]["extra_body"] == {"enable_thinking": False}


def test_judge_client_omits_extra_body_by_default(fake_openai):
    import asyncio

    from uni_mem.eval.llm_judge import JudgeClient

    judge = JudgeClient(model="gpt-4o-2024-11-20", base_url="http://x/v1", api_key="k")
    asyncio.run(judge.judge(question="q", reference=["a"], pred="a", evidence=""))
    assert "extra_body" not in fake_openai.instances[-1].calls[-1]


# ------------------------------------------------------------------- CLI guards


def test_extra_body_parsed_into_dict():
    args = A.parse_args(["--policy-extra-body", '{"enable_thinking": false}'])
    assert args.policy_extra_body == {"enable_thinking": False}
    assert args.answerer_extra_body is None and args.judge_extra_body is None


@pytest.mark.parametrize("raw", ["{nope}", "not json", '{"a": '])
def test_bad_extra_body_json_exits(raw):
    with pytest.raises(SystemExit, match="not valid JSON"):
        A.parse_args(["--answerer-extra-body", raw])


@pytest.mark.parametrize("raw", ["[1, 2]", '"str"', "42"])
def test_non_object_extra_body_exits(raw):
    with pytest.raises(SystemExit, match="must be a JSON OBJECT"):
        A.parse_args(["--judge-extra-body", raw])


def test_chat_transport_requires_all_endpoints_listed_at_once():
    """One error naming EVERY gap — not one relaunch per missing flag."""
    with pytest.raises(SystemExit) as exc:
        A.require_explicit_endpoints(A.parse_args(["--policy-transport", "openai_chat"]))
    msg = str(exc.value)
    for flag in ("--policy-base-url", "--policy-model", "--policy-api-key",
                 "--answerer-base-url", "--answerer-api-key",
                 "--judge-base-url", "--judge-api-key"):
        assert flag in msg, f"{flag} not reported"


def test_vllm_transport_requires_tokenizer():
    with pytest.raises(SystemExit, match="--tokenizer-path"):
        A.require_explicit_endpoints(A.parse_args([]))


def test_allow_env_fallback_waives_answerer_and_judge_only():
    """The escape hatch covers answerer/judge; the policy endpoint stays required."""
    args = A.parse_args([
        "--policy-transport", "openai_chat", "--allow-env-fallback",
        "--policy-base-url", "http://x/v1", "--policy-model", "m", "--policy-api-key", "k",
    ])
    A.require_explicit_endpoints(args)  # must not raise

    with pytest.raises(SystemExit, match="--policy-model"):
        A.require_explicit_endpoints(A.parse_args([
            "--policy-transport", "openai_chat", "--allow-env-fallback",
            "--policy-base-url", "http://x/v1", "--policy-api-key", "k",
        ]))


def test_explicit_endpoints_satisfied_passes():
    A.require_explicit_endpoints(A.parse_args([
        "--policy-transport", "openai_chat",
        "--policy-base-url", "http://x/v1", "--policy-model", "m", "--policy-api-key", "k",
        "--answerer-base-url", "http://y/v1", "--answerer-api-key", "k",
        "--judge-base-url", "http://y/v1", "--judge-api-key", "k",
    ]))


# ------------------------------------------------------- shared env knobs (the axis)

_MATRIX_ARGV = [
    "--harness-version", "v4_3", "--max-event-steps", "24",
    "--agentic-search-limit", "10", "--agentic-query-search-limit", "20",
    "--search-limit-mode", "cap_only", "--max-searches-per-event", "8",
    "--recent-dialogue", "window", "--recent-dialogue-k", "10",
    "--ingestion-chunk-size", "2", "--max-prompt-length", "128000",
]


def test_runtime_overrides_identical_across_transports():
    """The comparison is only meaningful if every env knob is byte-equal, so the
    two transports MUST read from this one function."""
    vllm = A.runtime_overrides_from_args(
        A.parse_args(_MATRIX_ARGV + ["--tokenizer-path", "/tok"])
    )
    chat = A.runtime_overrides_from_args(
        A.parse_args(_MATRIX_ARGV + [
            "--policy-transport", "openai_chat",
            "--policy-base-url", "http://x/v1", "--policy-model", "m", "--policy-api-key", "k",
        ])
    )
    assert vllm == chat


def test_runtime_overrides_match_run_eval_engine_block():
    """Same knobs the untouched ``run_eval`` engine builds, so an arm run through
    either entry sees the same env. Compared against the legacy parser's args."""
    ours = A.runtime_overrides_from_args(A.parse_args(_MATRIX_ARGV))
    ref_args = legacy.parse_args(_MATRIX_ARGV)
    expected = {
        "max_steps": ref_args.max_steps,
        "ingestion_chunk_size": ref_args.ingestion_chunk_size,
        "max_event_steps": ref_args.max_event_steps,
        "max_consecutive_invalid_actions": ref_args.max_consecutive_invalid,
        "max_consecutive_duplicate_search": ref_args.max_consecutive_duplicate_search,
        "max_event_output_tokens": legacy._resolve_max_event_output_tokens(ref_args),
        "agentic_search_limit": ref_args.agentic_search_limit,
        "agentic_query_search_limit": ref_args.agentic_query_search_limit,
        "agentic_search_max_limit": ref_args.agentic_search_max_limit,
        "strict_agentic_protocol": not ref_args.no_strict_agentic_protocol,
        "recent_dialogue_mode": ref_args.recent_dialogue,
        "recent_dialogue_k": ref_args.recent_dialogue_k,
        "memory_id_alias": ref_args.memory_id_alias,
        "search_limit_mode": ref_args.search_limit_mode,
        "max_searches_per_event": int(ref_args.max_searches_per_event),
    }
    assert ours == expected


def test_optional_v2_knobs_absent_when_not_passed():
    """Unset → the key must NOT appear, so the harness spec default survives
    (threading a baseline default there would clobber the version's value)."""
    ro = A.runtime_overrides_from_args(A.parse_args([]))
    assert "search_limit_mode" not in ro
    assert "max_searches_per_event" not in ro


# --------------------------------------------------------------------- preflight


def _plan(args):
    from uni_mem.utils.preflight import plan_run_eval_checks

    return plan_run_eval_checks(args, None)


def test_preflight_probes_chat_for_chat_transport():
    """GET /models would only prove the RELAY is up, not that it serves this
    model — so the chat path must probe the real call shape, extra_body included."""
    args = A.parse_args([
        "--policy-transport", "openai_chat", "--policy-model", "qwen3-30b-a3b",
        "--policy-base-url", "http://x/v1", "--policy-api-key", "k",
        "--policy-extra-body", '{"enable_thinking": false}',
        "--judge", "none", "--no-external-answerer",
    ])
    checks = _plan(args)
    policy = next(c for c in checks if c.name == "policy-chat")
    assert policy.kind == "chat"
    assert policy.params["extra_body"] == {"enable_thinking": False}
    assert policy.params["model"] == "qwen3-30b-a3b"


def test_preflight_keeps_http_probe_for_vllm_transport():
    args = A.parse_args(["--judge", "none", "--no-external-answerer"])
    checks = _plan(args)
    assert [(c.name, c.kind) for c in checks] == [("policy-vllm", "http")]


def test_preflight_unchanged_for_legacy_run_eval_args():
    """``run_eval`` args carry no --policy-transport; the getattr default must
    keep its plan byte-identical (no regression on the untouched entry)."""
    checks = _plan(legacy.parse_args(["--judge", "none"]))
    assert ("policy-vllm", "http") == (checks[0].name, checks[0].kind)


def test_preflight_answerer_probe_carries_extra_body():
    args = A.parse_args([
        "--judge", "none",
        "--answerer-extra-body", '{"enable_thinking": false}',
    ])
    answerer = next(c for c in _plan(args) if c.name == "answerer")
    assert answerer.params["extra_body"] == {"enable_thinking": False}


def test_preflight_dedupes_judge_when_identical_to_answerer():
    """exp2 shape: answerer and judge are the same endpoint+field → one probe."""
    argv = [
        "--answerer-model", "qwen3-30b-a3b", "--judge-model", "qwen3-30b-a3b",
        "--answerer-base-url", "http://x/v1", "--judge-base-url", "http://x/v1",
        "--answerer-api-key", "k", "--judge-api-key", "k",
        "--answerer-extra-body", '{"enable_thinking": false}',
        "--judge-extra-body", '{"enable_thinking": false}',
    ]
    names = [c.name for c in _plan(A.parse_args(argv))]
    assert "answerer" in names and "judge" not in names


def test_preflight_separates_judge_when_only_extra_body_differs():
    """extra_body participates in the dedupe key: same URL+model but a different
    vendor field is a DIFFERENT request that must be probed on its own."""
    argv = [
        "--answerer-model", "m", "--judge-model", "m",
        "--answerer-base-url", "http://x/v1", "--judge-base-url", "http://x/v1",
        "--answerer-api-key", "k", "--judge-api-key", "k",
        "--answerer-extra-body", '{"enable_thinking": false}',
    ]
    names = [c.name for c in _plan(A.parse_args(argv))]
    assert "answerer" in names and "judge" in names


def test_check_chat_endpoint_sends_extra_body(fake_openai):
    """The probe must use the SAME request shape as production traffic, or it
    fails while the run works (or passes while the run fails)."""
    from uni_mem.utils.preflight import check_chat_endpoint

    res = check_chat_endpoint(
        "policy-chat", model="m", api_key="k", base_url="http://x/v1",
        extra_body={"enable_thinking": False},
    )
    assert res.ok
    assert fake_openai.instances[-1].calls[-1]["extra_body"] == {"enable_thinking": False}


def test_check_chat_endpoint_omits_extra_body_when_none(fake_openai):
    from uni_mem.utils.preflight import check_chat_endpoint

    assert check_chat_endpoint("judge", model="m", api_key="k", base_url="http://x/v1").ok
    assert "extra_body" not in fake_openai.instances[-1].calls[-1]


# ------------------------------------------------------ chat rollout -> records


class _StubAnswerer:
    def __init__(self, answer="coffee"):
        self.answer = answer
        self.calls = []

    def synthesize(self, question, memories, reference_date=""):
        self.calls.append((question, list(memories), reference_date))
        return self.answer


def test_chat_rollout_produces_eval_records(monkeypatch):
    """End-to-end on the chat branch: scripted policy -> env -> reward metadata ->
    ``build_eval_records``, the same report path the vLLM branch feeds."""
    import asyncio
    import json

    from uni_mem.eval.report import build_eval_records
    from uni_mem.harness import build_harness
    from uni_mem.sft.format_convert import NormalizedToolCall
    from uni_mem.sft.teacher_client import MockTeacherClient, TeacherResponse
    from uni_mem.tools.mem0_factory import Mem0Factory

    Mem0Factory.use_mock(True)
    try:
        answerer = _StubAnswerer()
        built = build_harness("v4_3", mode="eval", answerer=answerer)
        env_args = dict(built.env_args)
        env_args.update({"max_steps": 40, "qa_sample_size": 10**9,
                         "external_answerer": answerer})
        built = built.__class__(
            version=built.version, agent_args=built.agent_args, env_args=env_args,
            tools_schema=built.tools_schema, env_class=built.env_class,
            _hash_fields=built._hash_fields, _bake_params=built._bake_params,
        )

        def _tc(name, args_):
            return TeacherResponse(content=None, tool_calls=[
                NormalizedToolCall(name=name, arguments=args_, id=name)])

        task = {
            "conversation_id": "api_eval_test",
            "conversation": [
                {"role": "system", "content": "[Session 1, 2024-01-01]"},
                {"role": "user", "content": "I love coffee in the morning."},
                {"role": "assistant", "content": "Noted!"},
            ],
            "qa_pairs": [{"question": "What does the user love?",
                          "answer": ["coffee"], "category": "1"}],
            "data_source": "locomo",
            "ground_truth": ["coffee"],
        }
        policy = MockTeacherClient(script=[
            _tc("memory_search", {"query": "coffee"}),
            _tc("create_memory", {"content": "user loves coffee"}),
            _tc("finish_event", {}),
            _tc("memory_search", {"query": "coffee"}),
            _tc("finish_event", {}),
        ])
        args = A.parse_args([
            "--policy-transport", "openai_chat",
            "--policy-base-url", "http://x/v1", "--policy-model", "m", "--policy-api-key", "k",
            "--parallel", "1", "--max-steps", "40",
        ])
        trajs = [t for t in asyncio.run(A.run_chat_rollout(args, [task], policy, built))
                 if t is not None]
        assert len(trajs) == 1
        records = build_eval_records(trajs)
        assert len(records) == 1
        assert records[0].conversation_id == "api_eval_test"
        assert records[0].f1 == pytest.approx(1.0)
        assert len(answerer.calls) == 1
    finally:
        Mem0Factory.reset_all()


def test_chat_rollout_survives_one_failing_task():
    """One bad conversation must not lose an otherwise-complete batch (matches the
    vLLM branch's raise_on_error=False)."""
    import asyncio

    from uni_mem.tools.mem0_factory import Mem0Factory

    Mem0Factory.use_mock(True)
    try:
        class _Boom:
            def chat(self, messages, tools):
                raise RuntimeError("boom")

        class _BuiltStub:
            tools_schema: list = []
            agent_args = {"system_prompt": "S"}

            @staticmethod
            def env_class():
                raise RuntimeError("env build failed")

        built = _BuiltStub()
        built.env_class = lambda: (_ for _ in ()).throw(RuntimeError("env build failed"))
        built.env_class.from_dict = lambda _a: (_ for _ in ()).throw(RuntimeError("boom"))
        built.env_args = {}

        args = A.parse_args([
            "--policy-transport", "openai_chat",
            "--policy-base-url", "http://x/v1", "--policy-model", "m", "--policy-api-key", "k",
            "--parallel", "1",
        ])
        out = asyncio.run(A.run_chat_rollout(args, [{"conversation_id": "bad"}], _Boom(), built))
        assert out == [None]  # swallowed, not raised
    finally:
        Mem0Factory.reset_all()


def test_exc_chain_summary_surfaces_underlying_cause():
    """``ExternalAnswererError: failed after 10 attempts`` hides WHAT failed; the
    summary must expose the chained cause with its status code."""
    try:
        try:
            err = ValueError("relay said no")
            err.status_code = 400
            raise err
        except ValueError as inner:
            raise RuntimeError("answerer failed after 10 attempts") from inner
    except RuntimeError as outer:
        summary = A._exc_chain_summary(outer)
    assert "answerer failed after 10 attempts" in summary
    assert "relay said no" in summary
    assert "status=400" in summary
