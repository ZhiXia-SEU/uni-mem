"""API thinking-teacher client: trace containment + streaming reassembly.

The student trained on this data is a NON-thinking instruct model, so a leaked
``<think>`` block is a silent data-quality bug — a weird SFT target, not a crash.
And unlike the non-streaming path, a stream has no ``message`` object at all:
tool calls arrive as fragments that must be reassembled by index, and getting
that wrong loses actions rather than raising.

Pinned here:

1. ``strip_thinking`` handles the paired form, the ORPHAN-CLOSING form that
   Qwen3-2507 actually emits (its template pre-fills ``<think>``), and the
   truncated-mid-trace form.
2. A separated ``reasoning_content`` field is never merged into ``content`` —
   in BOTH transports.
3. Streaming reassembly: ``delta.tool_calls`` fragments joined by index,
   arguments concatenated before parsing, and the result identical to what the
   non-streaming path produces for the same logical response.
4. A 400 that means "this model needs streaming" flips the client and retries.
5. Stripping happens BEFORE ``<tool_call>`` prose is parsed, so drafts written
   inside the trace can't be executed as real actions.
6. A turn truncated mid-thought is retried once at a bigger budget.

No SDK, no network: a scripted fake stands in for the endpoint.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from uni_mem.sft.api_teacher_client import (
    API_TEACHER_PROFILES,
    ApiTeacherClient,
    TeacherStats,
    profile_with_overrides,
    resolve_profile,
    strip_thinking,
)
from uni_mem.sft.teacher_rollout import normalized_tool_calls, record_assistant_message

TOOL_CALL = '<tool_call>{"name":"create_memory","arguments":{"content":"likes coffee"}}</tool_call>'


# ---------------------------------------------------------------- strip_thinking


def test_strip_paired_think_block():
    r = strip_thinking(f"<think>let me consider</think>\n{TOOL_CALL}")
    assert r.text == TOOL_CALL
    assert r.stripped and not r.unterminated


def test_strip_orphan_closing_tag_is_the_qwen3_2507_shape():
    """Qwen3-2507-Thinking's chat template emits the OPENING tag itself, so the
    model's own output starts mid-trace and carries only ``</think>``. A paired-tag
    regex alone would silently pass the whole trace through."""
    raw = "user wants coffee noted, I should write a memory\n</think>\n\n" + TOOL_CALL
    r = strip_thinking(raw)
    assert r.text == TOOL_CALL
    assert r.stripped
    assert "I should write a memory" not in r.text


def test_strip_unterminated_think_is_flagged_and_dropped():
    """Budget ran out mid-trace: nothing after the opening tag is usable."""
    r = strip_thinking("ok\n<think>I am still reasoning and never finish")
    assert r.text == "ok"
    assert r.unterminated


def test_strip_noop_when_no_thinking():
    r = strip_thinking(TOOL_CALL)
    assert r.text == TOOL_CALL
    assert not r.stripped and not r.unterminated


def test_strip_mode_none_is_passthrough():
    raw = f"<think>keep me</think>{TOOL_CALL}"
    assert strip_thinking(raw, mode="none").text == raw


def test_strip_handles_empty_and_none():
    assert strip_thinking(None).text == ""
    assert strip_thinking("").text == ""


def test_strip_rejects_unknown_mode():
    with pytest.raises(ValueError):
        strip_thinking("x", mode="bogus")


# ---------------------------------------------------------------- profiles


def test_every_profile_is_self_consistent():
    for name, prof in API_TEACHER_PROFILES.items():
        assert prof.name == name
        assert prof.strip_mode in ("none", "think_tag")
        assert prof.tool_transport in ("native", "prose")
        assert prof.max_tokens > 0


def test_thinking_profiles_strip_and_stream():
    """Thinking-only deployments reject non-streaming, so these must default to it."""
    for name in ("qwen3-thinking", "glm-thinking"):
        prof = API_TEACHER_PROFILES[name]
        assert prof.strip_mode == "think_tag"
        assert prof.stream is True
        assert prof.endpoint_hint


def test_thinking_profiles_do_not_default_to_greedy():
    """The Qwen3 card warns temperature 0 degrades into endless repetition."""
    for name in ("qwen3-thinking", "glm-thinking"):
        assert API_TEACHER_PROFILES[name].temperature > 0.0


def test_qwen_thinking_max_tokens_is_not_the_relay_default():
    """1024 (the mainline default) truncates virtually every thinking turn."""
    assert API_TEACHER_PROFILES["qwen3-thinking"].max_tokens >= 4096


def test_profile_overrides_ignore_none():
    prof = resolve_profile("qwen3-thinking")
    assert profile_with_overrides(prof, temperature=None, top_p=None) == prof
    changed = profile_with_overrides(prof, temperature=0.1)
    assert changed.temperature == 0.1 and changed.top_p == prof.top_p


def test_resolve_unknown_profile_raises():
    with pytest.raises(ValueError):
        resolve_profile("no-such-family")


# ---------------------------------------------------------------- fakes


def _client(monkeypatch, responses, **over):
    """An ApiTeacherClient whose endpoint is a scripted fake.

    Bypasses __init__'s OpenAI SDK construction so the test needs no `openai`
    install and no network; `sent` records each request kwargs dict. Each scripted
    entry is either a response object (non-streaming), a list of chunks
    (streaming), or an Exception to raise.
    """
    sent: list[dict] = []
    seq = list(responses)

    c = ApiTeacherClient.__new__(ApiTeacherClient)
    prof = resolve_profile(over.pop("profile_name", "qwen3-thinking"))
    c.model = "qwen3-235b-a22b-thinking-2507"
    c.max_retries = 0
    c.temperature = prof.temperature
    c.max_tokens = over.pop("max_tokens", prof.max_tokens)
    c.profile = prof
    c.top_p = prof.top_p
    c.extra_body = dict(prof.extra_body)
    c.strip_mode = over.pop("strip_mode", prof.strip_mode)
    c.tool_transport = over.pop("tool_transport", prof.tool_transport)
    c.stream = over.pop("stream", False)
    c._allow_stream_fallback = over.pop("allow_stream_fallback", False)
    c.truncate_escalate = over.pop("truncate_escalate", True)
    c.truncate_escalate_cap = over.pop("truncate_escalate_cap", 32768)
    c.stats = TeacherStats()

    def _create(kwargs):
        sent.append(kwargs)
        nxt = seq.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    monkeypatch.setattr(c, "_create", _create)
    return c, sent


def _resp(content=None, tool_calls=None, finish_reason="stop", reasoning=None):
    """A non-streaming response object."""
    msg = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    if reasoning is not None:
        msg.reasoning_content = reasoning
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)])


def _chunk(content=None, reasoning=None, tool_frags=None, finish_reason=None):
    """One streaming chunk. ``tool_frags`` = [(index, id, name, arguments_piece)]."""
    delta = SimpleNamespace(content=content, tool_calls=None)
    if reasoning is not None:
        delta.reasoning_content = reasoning
    if tool_frags:
        delta.tool_calls = [
            SimpleNamespace(
                index=i, id=tid,
                function=SimpleNamespace(name=name, arguments=argpiece),
            )
            for (i, tid, name, argpiece) in tool_frags
        ]
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)])


# ---------------------------------------------------------------- non-streaming


def test_reasoning_field_is_never_merged_into_content(monkeypatch):
    c, _ = _client(monkeypatch, [_resp(content=TOOL_CALL, reasoning="long private trace")])
    out = c.chat([{"role": "user", "content": "hi"}], [])
    assert out.content == TOOL_CALL
    assert "private trace" not in (out.content or "")
    assert c.stats.snapshot()["reasoning_field"] == 1


def test_inline_thinking_is_stripped_when_the_relay_does_not_separate_it(monkeypatch):
    c, _ = _client(monkeypatch, [_resp(content=f"secret trace\n</think>\n{TOOL_CALL}")])
    out = c.chat([], [])
    assert out.content == TOOL_CALL
    assert c.stats.snapshot()["think_stripped"] == 1


def test_stripped_content_still_yields_the_tool_call_downstream(monkeypatch):
    """With the real rollout helpers: what lands in the parquet is the call alone."""
    c, _ = _client(monkeypatch, [_resp(content=f"reasoning\n</think>\n{TOOL_CALL}")])
    out = c.chat([], [])
    calls = normalized_tool_calls(out)
    assert [t.name for t in calls] == ["create_memory"]
    recorded = record_assistant_message(out, calls)
    assert "<think>" not in recorded["content"]
    assert "reasoning" not in recorded["content"]
    assert "create_memory" in recorded["content"]


def test_tool_call_drafted_inside_the_trace_is_not_executed(monkeypatch):
    """Thinking models draft candidate calls mid-trace. Stripping BEFORE parsing
    means only the post-trace call becomes an action."""
    raw = (
        '<tool_call>{"name":"delete_memory","arguments":{"memory_id":"m1"}}</tool_call>\n'
        "on reflection, no\n</think>\n" + TOOL_CALL
    )
    c, _ = _client(monkeypatch, [_resp(content=raw)])
    out = c.chat([], [])
    assert [t.name for t in normalized_tool_calls(out)] == ["create_memory"]


def test_native_transport_sends_tool_choice(monkeypatch):
    c, sent = _client(monkeypatch, [_resp(content=TOOL_CALL)])
    c.chat([], [{"type": "function", "function": {"name": "create_memory"}}])
    assert sent[0]["tool_choice"] == "auto" and sent[0]["tools"]


def test_prose_transport_keeps_tools_but_drops_tool_choice(monkeypatch):
    c, sent = _client(monkeypatch, [_resp(content=TOOL_CALL)], tool_transport="prose")
    c.chat([], [{"type": "function", "function": {"name": "create_memory"}}])
    assert "tool_choice" not in sent[0] and sent[0]["tools"]


def test_vendor_sampling_extras_go_through_extra_body(monkeypatch):
    """top_k / min_p are vendor extensions — at the top level they'd be rejected."""
    c, sent = _client(monkeypatch, [_resp(content=TOOL_CALL)])
    c.chat([], [])
    assert sent[0]["top_p"] == API_TEACHER_PROFILES["qwen3-thinking"].top_p
    assert sent[0]["extra_body"]["top_k"] == 20
    assert "top_k" not in sent[0]


def test_non_streaming_request_omits_the_stream_flag(monkeypatch):
    c, sent = _client(monkeypatch, [_resp(content=TOOL_CALL)])
    c.chat([], [])
    assert "stream" not in sent[0]


# ---------------------------------------------------------------- streaming


def test_stream_reassembles_tool_call_split_across_chunks(monkeypatch):
    """Arguments arrive as arbitrary string slices and are only valid JSON once
    concatenated — parsing a fragment would lose the whole action."""
    chunks = [
        _chunk(reasoning="thinking about coffee"),
        _chunk(reasoning=" some more"),
        _chunk(tool_frags=[(0, "call_abc", "create_memory", '{"content":')]),
        _chunk(tool_frags=[(0, None, None, '"likes cof')]),
        _chunk(tool_frags=[(0, None, None, 'fee"}')]),
        _chunk(finish_reason="tool_calls"),
    ]
    c, sent = _client(monkeypatch, [chunks], stream=True)
    out = c.chat([], [])

    assert sent[0]["stream"] is True
    assert len(out.tool_calls) == 1
    call = out.tool_calls[0]
    assert call.name == "create_memory"
    assert call.arguments == {"content": "likes coffee"}
    assert call.id == "call_abc"
    assert out.finish_reason == "tool_calls"
    # The trace arrived as reasoning deltas: counted, never accumulated.
    assert not out.content
    assert c.stats.snapshot()["reasoning_field"] == 1
    assert c.stats.snapshot()["streamed"] == 1


def test_stream_reassembles_two_parallel_tool_calls_by_index(monkeypatch):
    """Interleaved fragments must be routed by index, not by arrival order."""
    chunks = [
        _chunk(tool_frags=[(0, "a", "memory_search", '{"query":')]),
        _chunk(tool_frags=[(1, "b", "memory_get", '{"memory_id":')]),
        _chunk(tool_frags=[(0, None, None, '"coffee"}')]),
        _chunk(tool_frags=[(1, None, None, '"m1"}')]),
        _chunk(finish_reason="tool_calls"),
    ]
    c, _ = _client(monkeypatch, [chunks], stream=True)
    out = c.chat([], [])
    assert [t.name for t in out.tool_calls] == ["memory_search", "memory_get"]
    assert out.tool_calls[0].arguments == {"query": "coffee"}
    assert out.tool_calls[1].arguments == {"memory_id": "m1"}


def test_stream_strips_inline_thinking_from_content_deltas(monkeypatch):
    """A relay that streams the trace as `content` instead of `reasoning_content`."""
    chunks = [
        _chunk(content="I should write "),
        _chunk(content="a memory\n</think>\n"),
        _chunk(content=TOOL_CALL),
        _chunk(finish_reason="stop"),
    ]
    c, _ = _client(monkeypatch, [chunks], stream=True)
    out = c.chat([], [])
    assert out.content == TOOL_CALL
    assert "I should write" not in (out.content or "")


def test_stream_and_non_stream_agree_on_the_same_logical_response(monkeypatch):
    """The transport must not change the TeacherResponse — everything downstream
    (record history, env stepping, parquet) reads only this object."""
    ns_client, _ = _client(
        monkeypatch,
        [_resp(content=None,
               tool_calls=[SimpleNamespace(
                   id="call_1",
                   function=SimpleNamespace(name="create_memory",
                                            arguments='{"content":"likes coffee"}'))],
               finish_reason="tool_calls",
               reasoning="trace")],
    )
    ns = ns_client.chat([], [])

    st_client, _ = _client(
        monkeypatch,
        [[
            _chunk(reasoning="trace"),
            _chunk(tool_frags=[(0, "call_1", "create_memory", '{"content":"likes coffee"}')]),
            _chunk(finish_reason="tool_calls"),
        ]],
        stream=True,
    )
    st = st_client.chat([], [])

    assert ns.content == st.content
    assert ns.finish_reason == st.finish_reason
    assert [(t.name, t.arguments, t.id) for t in ns.tool_calls] == \
           [(t.name, t.arguments, t.id) for t in st.tool_calls]


def test_stream_cut_mid_arguments_preserves_the_raw_string(monkeypatch):
    """Invalid JSON must stay debuggable rather than vanish."""
    chunks = [
        _chunk(tool_frags=[(0, "a", "create_memory", '{"content":"unf')]),
        _chunk(finish_reason="length"),
    ]
    c, _ = _client(monkeypatch, [chunks], stream=True)
    out = c.chat([], [])
    assert out.tool_calls[0].arguments["_raw_arguments_string"] == '{"content":"unf'


def test_stream_closes_the_response(monkeypatch):
    closed = {"n": 0}

    class _Stream(list):
        def close(self):
            closed["n"] += 1

    c, _ = _client(monkeypatch, [_Stream([_chunk(content=TOOL_CALL, finish_reason="stop")])],
                   stream=True)
    c.chat([], [])
    assert closed["n"] == 1


# ---------------------------------------------------------------- stream fallback


class _BadRequest(Exception):
    status_code = 400


def test_non_streaming_rejection_flips_the_client_to_streaming(monkeypatch):
    """A thinking-only deployment refuses non-streaming. The fix is mechanical, so
    it must not cost an expensive episode."""
    err = _BadRequest("parameter.enable_thinking must be set to false for non-streaming calls")
    chunks = [_chunk(content=TOOL_CALL, finish_reason="stop")]
    c, sent = _client(monkeypatch, [err, chunks], stream=False, allow_stream_fallback=True)

    out = c.chat([], [])
    assert out.content == TOOL_CALL
    assert "stream" not in sent[0]        # first attempt was non-streaming
    assert sent[1]["stream"] is True      # retry streamed
    assert c.stream is True               # sticky for the rest of the episode
    assert c.stats.snapshot()["stream_fallback"] == 1
    assert "auto-switched to streaming" in c.stats.format_report()


def test_unrelated_400_is_not_swallowed(monkeypatch):
    """Only the needs-streaming error is actionable; everything else must surface."""
    c, _ = _client(monkeypatch, [_BadRequest("context length exceeded")],
                   stream=False, allow_stream_fallback=True)
    with pytest.raises(_BadRequest):
        c.chat([], [])


def test_explicit_stream_off_disables_the_probe(monkeypatch):
    """An explicit user choice is honored, not second-guessed."""
    err = _BadRequest("enable_thinking must be false for non-streaming")
    c, _ = _client(monkeypatch, [err], stream=False, allow_stream_fallback=False)
    with pytest.raises(_BadRequest):
        c.chat([], [])


@pytest.mark.parametrize(
    "profile_name,stream_arg,want_stream,want_probe",
    [
        # 'auto' takes the profile's value; the probe is only armed when we start
        # non-streaming (there is nothing to fall back TO otherwise).
        ("qwen3-thinking", "auto", True, False),
        ("plain", "auto", False, True),
        # An explicit choice is honored and disables the probe entirely.
        ("plain", True, True, False),
        ("qwen3-thinking", False, False, False),
    ],
)
def test_stream_resolution_and_fallback_arming(monkeypatch, profile_name, stream_arg,
                                               want_stream, want_probe):
    """Drives the REAL constructor with the SDK stubbed out, so this can't drift
    from the resolution logic the way a re-implementation in the test would."""
    from uni_mem.sft import teacher_client as tc

    def _noop_init(self, model=None, api_key=None, base_url=None, max_retries=3,
                   temperature=0.2, max_tokens=1024, timeout=60.0):
        self.model, self.max_retries = model, max_retries
        self.temperature, self.max_tokens = temperature, max_tokens

    monkeypatch.setattr(tc.OpenAITeacherClient, "__init__", _noop_init)

    c = ApiTeacherClient(
        model="m", profile=resolve_profile(profile_name), stream=stream_arg
    )
    assert c.stream is want_stream
    assert c._allow_stream_fallback is want_probe


# ---------------------------------------------------------------- truncation


def test_truncated_turn_is_retried_at_double_budget(monkeypatch):
    c, sent = _client(
        monkeypatch,
        [_resp(content="thinking forever", finish_reason="length"),
         _resp(content=TOOL_CALL, finish_reason="stop")],
        max_tokens=1024,
    )
    out = c.chat([], [])
    assert out.content == TOOL_CALL
    assert [s["max_tokens"] for s in sent] == [1024, 2048]
    s = c.stats.snapshot()
    assert s["truncated_no_action"] == 1 and s["escalation_recovered"] == 1


def test_truncation_with_a_tool_call_is_not_escalated(monkeypatch):
    """finish_reason='length' AFTER a usable action is harmless — don't pay twice."""
    c, sent = _client(monkeypatch, [_resp(content=TOOL_CALL, finish_reason="length")])
    c.chat([], [])
    assert len(sent) == 1
    assert c.stats.snapshot().get("truncated_no_action", 0) == 0


def test_escalation_can_be_disabled(monkeypatch):
    c, sent = _client(monkeypatch, [_resp(content="thinking", finish_reason="length")],
                      truncate_escalate=False)
    c.chat([], [])
    assert len(sent) == 1 and c.stats.snapshot()["truncated_no_action"] == 1


def test_escalation_respects_the_cap(monkeypatch):
    c, sent = _client(monkeypatch, [_resp(content="thinking", finish_reason="length")],
                      max_tokens=8192, truncate_escalate_cap=8192)
    c.chat([], [])
    assert len(sent) == 1  # already at the cap → no pointless retry


# ---------------------------------------------------------------- stats report


def test_report_warns_when_no_reasoning_field_was_ever_seen():
    s = TeacherStats()
    s.bump("calls", 5)
    s.bump("native_tool_calls", 5)
    assert "WARNING" in s.format_report()


def test_report_warns_when_every_tool_call_was_prose():
    s = TeacherStats()
    s.bump("calls", 3)
    s.bump("reasoning_field", 3)
    s.bump("prose_tool_calls", 3)
    assert "PROSE" in s.format_report()


def test_report_is_clean_on_a_healthy_run():
    s = TeacherStats()
    s.bump("calls", 4)
    s.bump("reasoning_field", 4)
    s.bump("native_tool_calls", 4)
    assert "WARNING" not in s.format_report()


# ---------------------------------------------------------------- end to end


def test_thinking_never_reaches_the_sft_rows(monkeypatch):
    """The one that matters: a REAL rollout over MockMem0, driven by a client whose
    endpoint returns thinking-laced responses in both shapes, all the way to the
    rows ``_filter_and_clean`` writes. Everything in between is production code —
    the harness, the env, the dual histories, the per-event windowing.
    """
    import json as _json

    from uni_mem.harness import build_harness
    from uni_mem.sft.generate_sft_data import _filter_and_clean
    from uni_mem.sft.teacher_rollout import run_eval_episode
    from uni_mem.tools.mem0_factory import Mem0Factory

    def call(name, **args):
        return "<tool_call>" + _json.dumps({"name": name, "arguments": args}) + "</tool_call>"

    # Both leak shapes interleaved: orphan-closing inline trace (relay does not
    # separate) and a separated reasoning field (relay does).
    script = [
        _resp(content=f"SECRET_TRACE deciding\n</think>\n{call('memory_search', query='coffee')}"),
        _resp(content=call("create_memory", content="user loves coffee"),
              reasoning="SECRET_TRACE this belongs in memory"),
        _resp(content=f"<think>SECRET_TRACE done</think>\n{call('finish_event')}"),
        _resp(content=f"SECRET_TRACE now recall\n</think>\n{call('memory_search', query='coffee')}"),
        _resp(content=call("finish_event"), reasoning="SECRET_TRACE wrapping up"),
    ]

    class _StubAnswerer:
        def synthesize(self, question, memories, reference_date=""):
            return "coffee"

    client, _ = _client(monkeypatch, script)

    Mem0Factory.use_mock(True)
    try:
        built = build_harness("v4_3", mode="eval", answerer=_StubAnswerer())
        env_args = dict(built.env_args)
        env_args["max_steps"] = 20
        env_args["qa_sample_size"] = 10**9
        traj = run_eval_episode(
            {
                "conversation_id": "think_leak_test",
                "conversation": [
                    {"role": "system", "content": "[Session 1, 2024-01-01]"},
                    {"role": "user", "content": "I love coffee in the morning."},
                    {"role": "assistant", "content": "Noted!"},
                ],
                "qa_pairs": [
                    {"question": "What does the user love?", "answer": ["coffee"], "category": "1"}
                ],
                "data_source": "locomo",
                "ground_truth": ["coffee"],
            },
            client,
            built.env_class.from_dict(env_args),
            tools_schema=built.tools_schema,
            system_prompt=built.agent_args["system_prompt"],
            max_assistant_turns=50,
            policy_turn_retries=0,
        )
    finally:
        Mem0Factory.reset_all()

    rows = _filter_and_clean([traj], reward_threshold=0.0, row_shape="event")
    assert rows, "the rollout produced no SFT rows"

    assistants = [m["content"] for r in rows for m in r["messages"] if m["role"] == "assistant"]
    assert assistants
    for content in assistants:
        assert "SECRET_TRACE" not in content
        assert "<think>" not in content and "</think>" not in content
    joined = "\n".join(assistants)
    assert "create_memory" in joined and "finish_event" in joined
