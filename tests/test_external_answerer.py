"""Tests for ExternalAnswerer: temperature=0 guard, success path, retry/backoff,
terminal failure.

We don't depend on the openai SDK being installed — instead we inject a fake
``openai`` module into ``sys.modules`` before each test. ExternalAnswerer
lazy-imports ``OpenAI`` and the exception types, so the fake takes effect on
every construct/synthesize call.
"""
from __future__ import annotations

import sys
import types

import pytest


def _make_fake_openai():
    """Build (but don't install) a fresh fake ``openai`` module with stable
    exception classes. Tests reuse the SAME module instance for both raising
    and matching, so ``except APIError`` etc. resolve to the same classes."""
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
    # OpenAI factory is filled in by the per-test setup below.
    mod.OpenAI = None
    return mod


def _install(monkeypatch, mod, client):
    """Wire the module's OpenAI() factory to return ``client`` and install."""
    mod.OpenAI = lambda **kw: client  # noqa: E731
    monkeypatch.setitem(sys.modules, "openai", mod)
    return mod


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content, finish_reason=None):
        self.message = _FakeMessage(content)
        self.finish_reason = finish_reason


class _FakeCompletion:
    def __init__(self, content, finish_reason=None):
        self.choices = [_FakeChoice(content, finish_reason)]


class _ScriptedClient:
    """Returns scripted results / raises scripted exceptions per call."""

    def __init__(self, script):
        self._script = list(script)
        self.call_count = 0
        self.last_kwargs: dict | None = None

        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.call_count += 1
                outer.last_kwargs = kwargs
                if not outer._script:
                    raise RuntimeError("scripted client exhausted")
                next_item = outer._script.pop(0)
                if isinstance(next_item, BaseException):
                    raise next_item
                if isinstance(next_item, _FakeCompletion):
                    return next_item
                return _FakeCompletion(next_item)

        class _Chat:
            def __init__(self):
                self.completions = _Completions()

        self.chat = _Chat()


# -------------------------------------------------------------- temperature guard


def test_temperature_zero_required(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient(["ok"]))
    from uni_mem.utils.external_answerer import ExternalAnswerer

    with pytest.raises(ValueError, match="temperature=0"):
        ExternalAnswerer(model="m", temperature=0.5, api_key="k", base_url="u")


def test_max_retries_must_be_positive(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient(["ok"]))
    from uni_mem.utils.external_answerer import ExternalAnswerer

    with pytest.raises(ValueError, match="max_retries"):
        ExternalAnswerer(model="m", api_key="k", base_url="u", max_retries=0)


# -------------------------------------------------------------- success path


def test_synthesize_returns_stripped_content(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient(["  the answer  "])
    _install(monkeypatch, mod, client)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(model="m", api_key="k", base_url="u")
    out = ans.synthesize("what?", [{"id": "a", "memory": "fact"}])
    assert out == "the answer"
    assert client.call_count == 1


def test_synthesize_with_no_memories_still_calls_api(monkeypatch):
    """If the agent never searched, the answerer is still invoked. The mem0-
    aligned prompt tells it to commit to a best-effort answer; with the
    strict_unknown_fallback flag it may reply 'unknown'. Either way the env
    does not short-circuit on empty memories — the answerer call happens."""
    mod = _make_fake_openai()
    client = _ScriptedClient(["unknown"])
    _install(monkeypatch, mod, client)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(model="m", api_key="k", base_url="u")
    out = ans.synthesize("what?", [])
    assert out == "unknown"
    assert client.call_count == 1


# -------------------------------------------------------------- retry behavior


def test_retries_on_transient_then_succeeds(monkeypatch):
    """Two transient failures, then success. time.sleep is mocked."""
    mod = _make_fake_openai()
    client = _ScriptedClient(
        [
            mod.APIConnectionError("boom 1"),
            mod.APITimeoutError("boom 2"),
            "finally ok",
        ]
    )
    _install(monkeypatch, mod, client)

    sleeps: list[float] = []
    monkeypatch.setattr(
        "uni_mem.utils.external_answerer.time.sleep", lambda s: sleeps.append(s)
    )

    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u", max_retries=5,
        backoff_initial=1.0, backoff_max=30.0,
    )
    out = ans.synthesize("q", [])
    assert out == "finally ok"
    assert client.call_count == 3
    assert sleeps == [1.0, 2.0]


def test_empty_response_triggers_retry(monkeypatch):
    """Empty content is treated as a retriable ValueError."""
    mod = _make_fake_openai()
    client = _ScriptedClient(["", "good"])
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("uni_mem.utils.external_answerer.time.sleep", lambda s: None)

    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(model="m", api_key="k", base_url="u", max_retries=3)
    out = ans.synthesize("q", [])
    assert out == "good"
    assert client.call_count == 2


def test_terminal_failure_raises_with_chained_cause(monkeypatch):
    mod = _make_fake_openai()
    boom = mod.APIError("permanent")
    client = _ScriptedClient([boom, boom, boom])
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("uni_mem.utils.external_answerer.time.sleep", lambda s: None)

    from uni_mem.utils.external_answerer import ExternalAnswerer, ExternalAnswererError

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u", max_retries=3, backoff_initial=0.1
    )
    with pytest.raises(ExternalAnswererError) as exc_info:
        ans.synthesize("q", [])
    assert "3 attempts" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, mod.APIError)
    assert client.call_count == 3


def test_backoff_is_capped_by_backoff_max(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([mod.APIConnectionError("x")] * 4 + ["ok"])
    _install(monkeypatch, mod, client)

    sleeps: list[float] = []
    monkeypatch.setattr(
        "uni_mem.utils.external_answerer.time.sleep", lambda s: sleeps.append(s)
    )

    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u", max_retries=5,
        backoff_initial=2.0, backoff_max=5.0,
    )
    out = ans.synthesize("q", [])
    assert out == "ok"
    # 4 failed attempts → sleeps after attempts 0..3:
    #   2 * 2**0 = 2 → 2.0
    #   2 * 2**1 = 4 → 4.0
    #   2 * 2**2 = 8 → capped 5.0
    #   2 * 2**3 = 16 → capped 5.0
    assert sleeps == [2.0, 4.0, 5.0, 5.0]


# -------------------------------------------------------------- content filter


_CF_BODY_MSG = (
    "Error code: 400 - {'error': {'message': \"The response was filtered due to "
    "the prompt triggering Azure OpenAI's content management policy.\", "
    "'type': 'upstream_error', 'param': 'prompt', 'code': 'content_filter'}}"
)


def _cf_error(mod, with_code_attr=True):
    """Azure-style content_filter 400 as surfaced through the relay. The real
    openai SDK parses the error body and exposes ``.code``; ``with_code_attr=
    False`` simulates a relay that mangles the body so only the message-string
    detection path remains."""
    err = mod.APIError(_CF_BODY_MSG)
    if with_code_attr:
        err.code = "content_filter"
    return err


def test_content_filter_retries_then_succeeds(monkeypatch):
    """Filter trips twice (relay-routing flakiness), third attempt passes —
    the real answer is used, no fallback."""
    mod = _make_fake_openai()
    client = _ScriptedClient([_cf_error(mod), _cf_error(mod), "ANSWER: real"])
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("uni_mem.utils.external_answerer.time.sleep", lambda s: None)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u",
        max_retries=10, content_filter_max_retries=3,
    )
    assert ans.synthesize("q", []) == "real"
    assert client.call_count == 3


def test_content_filter_exhausts_budget_then_falls_back(monkeypatch):
    """After content_filter_max_retries filtered attempts, return the fallback
    instead of burning the remaining max_retries / raising."""
    mod = _make_fake_openai()
    client = _ScriptedClient([_cf_error(mod)] * 3)
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("uni_mem.utils.external_answerer.time.sleep", lambda s: None)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u",
        max_retries=10, content_filter_max_retries=3,
    )
    assert ans.synthesize("q", []) == "unknown"
    assert client.call_count == 3  # stops at the budget, not max_retries


def test_content_filter_detected_via_message_string_only(monkeypatch):
    """Relay mangles the parsed body → no ``.code`` attribute; the stringified
    message still embeds ``content_filter`` and must be detected."""
    mod = _make_fake_openai()
    client = _ScriptedClient([_cf_error(mod, with_code_attr=False)] * 2)
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("uni_mem.utils.external_answerer.time.sleep", lambda s: None)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u",
        max_retries=10, content_filter_max_retries=2,
    )
    assert ans.synthesize("q", []) == "unknown"
    assert client.call_count == 2


def test_content_filter_finish_reason_counts_as_filtered(monkeypatch):
    """HTTP 200 with empty content + finish_reason=content_filter is the
    completion-side filter — same fallback path as the 400."""
    mod = _make_fake_openai()
    filtered = _FakeCompletion("", finish_reason="content_filter")
    client = _ScriptedClient([filtered, filtered])
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("uni_mem.utils.external_answerer.time.sleep", lambda s: None)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u",
        max_retries=10, content_filter_max_retries=2,
    )
    assert ans.synthesize("q", []) == "unknown"
    assert client.call_count == 2


def test_content_filter_fallback_disabled_raises(monkeypatch):
    """content_filter_fallback=None restores the original fail-loud behavior."""
    mod = _make_fake_openai()
    client = _ScriptedClient([_cf_error(mod)] * 3)
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("uni_mem.utils.external_answerer.time.sleep", lambda s: None)
    from uni_mem.utils.external_answerer import ExternalAnswerer, ExternalAnswererError

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u",
        max_retries=3, content_filter_fallback=None,
    )
    with pytest.raises(ExternalAnswererError) as exc_info:
        ans.synthesize("q", [])
    assert isinstance(exc_info.value.__cause__, mod.APIError)
    assert client.call_count == 3


def test_content_filter_budget_independent_of_max_retries(monkeypatch):
    """The filter budget is DECOUPLED from max_retries: a small answerer
    max_retries must not truncate the filter re-roll budget."""
    mod = _make_fake_openai()
    client = _ScriptedClient([_cf_error(mod)] * 5)
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("uni_mem.utils.external_answerer.time.sleep", lambda s: None)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u",
        max_retries=2, content_filter_max_retries=5,
    )
    assert ans.synthesize("q", []) == "unknown"
    assert client.call_count == 5


def test_terminal_infra_error_still_raises_despite_earlier_filter_hits(monkeypatch):
    """The carve-out is only for the filter itself: if the run dies on
    timeouts (infra), earlier filter hits must not soften the fail-loud raise
    or eat into the infra retry budget."""
    mod = _make_fake_openai()
    client = _ScriptedClient(
        [
            _cf_error(mod),
            mod.APITimeoutError("t1"),
            mod.APITimeoutError("t2"),
            mod.APITimeoutError("t3"),
        ]
    )
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("uni_mem.utils.external_answerer.time.sleep", lambda s: None)
    from uni_mem.utils.external_answerer import ExternalAnswerer, ExternalAnswererError

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u",
        max_retries=3, content_filter_max_retries=3,
    )
    with pytest.raises(ExternalAnswererError) as exc_info:
        ans.synthesize("q", [])
    assert isinstance(exc_info.value.__cause__, mod.APITimeoutError)
    assert client.call_count == 4  # 1 filtered (free) + 3 infra (budget)


def test_content_filter_retries_use_flat_backoff(monkeypatch):
    """Filter re-rolls are spaced by the flat content_filter_backoff, NOT the
    exponential infra schedule — waiting longer doesn't change routing luck."""
    mod = _make_fake_openai()
    client = _ScriptedClient([_cf_error(mod)] * 3 + ["ANSWER: ok"])
    _install(monkeypatch, mod, client)
    sleeps: list[float] = []
    monkeypatch.setattr(
        "uni_mem.utils.external_answerer.time.sleep", lambda s: sleeps.append(s)
    )
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u",
        max_retries=10, backoff_initial=4.0, backoff_max=60.0,
        content_filter_max_retries=5, content_filter_backoff=0.5,
    )
    assert ans.synthesize("q", []) == "ok"
    assert sleeps == [0.5, 0.5, 0.5]


def test_infra_backoff_not_inflated_by_filter_hits(monkeypatch):
    """Mixed errors: the exponential schedule is indexed by INFRA failures
    only, so a filter re-roll doesn't skip infra backoff steps."""
    mod = _make_fake_openai()
    client = _ScriptedClient(
        [
            _cf_error(mod),
            mod.APIConnectionError("c1"),
            mod.APIConnectionError("c2"),
            "ANSWER: ok",
        ]
    )
    _install(monkeypatch, mod, client)
    sleeps: list[float] = []
    monkeypatch.setattr(
        "uni_mem.utils.external_answerer.time.sleep", lambda s: sleeps.append(s)
    )
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u",
        max_retries=5, backoff_initial=2.0, backoff_max=60.0,
        content_filter_max_retries=5, content_filter_backoff=0.1,
    )
    assert ans.synthesize("q", []) == "ok"
    assert sleeps == [0.1, 2.0, 4.0]  # flat cf, then exp indexed 0,1


def test_content_filter_default_budget_is_deep():
    """Defaults document intent: 8 re-rolls at flat 3s (bumped from 3×/1s after
    real relay routing needed more attempts to pass)."""
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(model="m", api_key="k", base_url="u")
    assert ans.content_filter_max_retries == 8
    assert ans.content_filter_backoff == 3.0


def test_content_filter_backoff_must_be_non_negative(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient(["ok"]))
    from uni_mem.utils.external_answerer import ExternalAnswerer

    with pytest.raises(ValueError, match="content_filter_backoff"):
        ExternalAnswerer(
            model="m", api_key="k", base_url="u", content_filter_backoff=-1.0
        )


def test_content_filter_custom_fallback_string(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([_cf_error(mod)])
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("uni_mem.utils.external_answerer.time.sleep", lambda s: None)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u",
        max_retries=5, content_filter_max_retries=1,
        content_filter_fallback="no answer",
    )
    assert ans.synthesize("q", []) == "no answer"
    assert client.call_count == 1


def test_content_filter_max_retries_must_be_positive(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient(["ok"]))
    from uni_mem.utils.external_answerer import ExternalAnswerer

    with pytest.raises(ValueError, match="content_filter_max_retries"):
        ExternalAnswerer(
            model="m", api_key="k", base_url="u", content_filter_max_retries=0
        )


def test_plain_empty_content_does_not_count_as_filtered(monkeypatch):
    """Empty content WITHOUT finish_reason=content_filter stays on the plain
    retriable path — with fallback budget 1 it must NOT short-circuit to the
    fallback, but keep retrying to the real answer."""
    mod = _make_fake_openai()
    client = _ScriptedClient(["", "good"])
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("uni_mem.utils.external_answerer.time.sleep", lambda s: None)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u",
        max_retries=5, content_filter_max_retries=1,
    )
    assert ans.synthesize("q", []) == "good"
    assert client.call_count == 2


def test_fullcontext_answerer_mirrors_content_filter_fallback(monkeypatch):
    """FullContextAnswerer shares the same carve-out (imported helpers)."""
    mod = _make_fake_openai()
    client = _ScriptedClient([_cf_error(mod)] * 2)
    _install(monkeypatch, mod, client)
    monkeypatch.setattr(
        "uni_mem.utils.fullcontext_answerer.time.sleep", lambda s: None
    )
    from uni_mem.utils.fullcontext_answerer import FullContextAnswerer

    ans = FullContextAnswerer(
        model="m", api_key="k", base_url="u",
        max_retries=5, content_filter_max_retries=2,
    )
    assert ans.synthesize("q", "full conversation text") == "unknown"
    assert client.call_count == 2


# -------------------------------------------------------------- prompt shaping


def test_user_prompt_renders_memories_chronologically(monkeypatch):
    """mem0-aligned format: oldest → newest, ``(<date>) <text>`` per line, no ids.

    Reference renders dates with ``%A, %B %d, %Y`` and sorts purely by the raw
    ``created_at`` string — memories without ``created_at`` (empty key) sort
    smallest and therefore land at the *top* of the list (kept as
    ``(unknown date) ...``). The reference does NOT read metadata; we match.
    """
    mod = _make_fake_openai()
    client = _ScriptedClient(["ANSWER: ok"])
    _install(monkeypatch, mod, client)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(model="some-model", api_key="k", base_url="u")
    ans.synthesize(
        "what is alpha?",
        [
            {"id": "id-late", "memory": "later fact", "created_at": "2023-08-22T00:00:00Z"},
            {"id": "id-early", "memory": "earliest fact", "created_at": "2023-05-08T00:00:00Z"},
            {"id": "id-mid", "memory": "middle fact", "created_at": "2023-08-15T00:00:00Z"},
        ],
    )

    kwargs = client.last_kwargs
    user_msg = kwargs["messages"][-1]["content"]
    assert "what is alpha?" in user_msg
    # No bracketed ids in the new format.
    assert "[id-early]" not in user_msg
    assert "[id-late]" not in user_msg
    # Chronological order: earliest → middle → latest.
    early_idx = user_msg.find("earliest fact")
    mid_idx = user_msg.find("middle fact")
    late_idx = user_msg.find("later fact")
    assert 0 < early_idx < mid_idx < late_idx
    # Human dates show up in parentheses, with weekday prefix.
    assert "(Monday, May 08, 2023)" in user_msg
    assert "(Tuesday, August 15, 2023)" in user_msg
    assert "(Tuesday, August 22, 2023)" in user_msg
    # The prompt ends with the ANSWER: sentinel.
    assert user_msg.rstrip().endswith("ANSWER:")


def test_user_prompt_undated_memories_go_first(monkeypatch):
    """Reference uses ``x.get("created_at", "")`` as the sort key — empty
    string is lexicographically smallest, so undated memories sort *before*
    dated ones. We match this behavior bit-for-bit.
    """
    mod = _make_fake_openai()
    client = _ScriptedClient(["ANSWER: ok"])
    _install(monkeypatch, mod, client)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(model="m", api_key="k", base_url="u")
    ans.synthesize(
        "q",
        [
            {"id": "d1", "memory": "dated fact", "created_at": "2023-08-22T00:00:00Z"},
            {"id": "u1", "memory": "no-date fact"},
        ],
    )
    user_msg = client.last_kwargs["messages"][-1]["content"]
    dated_idx = user_msg.find("dated fact")
    undated_idx = user_msg.find("no-date fact")
    assert undated_idx < dated_idx
    assert "(unknown date)" in user_msg


def test_user_prompt_can_sort_and_render_by_updated_at(monkeypatch):
    """Agentic answerer mode renders the model-facing update time.

    The baseline default remains created_at; this opt-in path uses updated_at
    and falls back to created_at for older memories that lack updated_at.
    """
    mod = _make_fake_openai()
    client = _ScriptedClient(["ANSWER: ok"])
    _install(monkeypatch, mod, client)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(
        model="m",
        api_key="k",
        base_url="u",
        memory_time_field="updated_at",
    )
    ans.synthesize(
        "q",
        [
            {
                "id": "m-originally-early",
                "memory": "updated later",
                "created_at": "2023-05-08T00:00:00Z",
                "updated_at": "2023-08-22T00:00:00Z",
            },
            {
                "id": "m-originally-late",
                "memory": "updated earlier",
                "created_at": "2023-08-22T00:00:00Z",
                "updated_at": "2023-05-08T00:00:00Z",
            },
            {
                "id": "legacy",
                "memory": "legacy fallback",
                "created_at": "2023-06-01T00:00:00Z",
            },
        ],
    )
    user_msg = client.last_kwargs["messages"][-1]["content"]
    early_idx = user_msg.find("updated earlier")
    legacy_idx = user_msg.find("legacy fallback")
    late_idx = user_msg.find("updated later")
    assert 0 < early_idx < legacy_idx < late_idx
    assert "(Monday, May 08, 2023) updated earlier" in user_msg
    assert "(Thursday, June 01, 2023) legacy fallback" in user_msg
    assert "(Tuesday, August 22, 2023) updated later" in user_msg


def test_invalid_memory_time_field_rejected(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient(["ok"]))
    from uni_mem.utils.external_answerer import ExternalAnswerer

    with pytest.raises(ValueError, match="memory_time_field"):
        ExternalAnswerer(
            model="m",
            api_key="k",
            base_url="u",
            memory_time_field="effective_at",
        )


def test_user_prompt_handles_empty_memories(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient(["ANSWER: ok"])
    _install(monkeypatch, mod, client)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(model="m", api_key="k", base_url="u")
    ans.synthesize("q", [])
    user_msg = client.last_kwargs["messages"][-1]["content"]
    assert "(No relevant memories found)" in user_msg
    assert user_msg.rstrip().endswith("ANSWER:")


# -------------------------------------------------------------- ANSWER: extraction


def test_synthesize_strips_to_answer_sentinel(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([
        "Step 1 noted memory X.\nStep 2 verified entity.\nANSWER: 42 dogs",
    ])
    _install(monkeypatch, mod, client)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(model="m", api_key="k", base_url="u")
    out = ans.synthesize("how many?", [])
    assert out == "42 dogs"


def test_synthesize_returns_raw_when_no_answer_marker(monkeypatch):
    """Defensive: model that ignores the marker still gets its content surfaced."""
    mod = _make_fake_openai()
    client = _ScriptedClient(["just the answer"])
    _install(monkeypatch, mod, client)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(model="m", api_key="k", base_url="u")
    out = ans.synthesize("q", [])
    assert out == "just the answer"


# -------------------------------------------------------------- mem0-aligned prompt shape


def test_reference_date_injected_into_system_prompt(monkeypatch):
    """Reference date flows into the TEMPORAL GROUNDING step of the system prompt."""
    mod = _make_fake_openai()
    client = _ScriptedClient(["ok"])
    _install(monkeypatch, mod, client)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(model="m", api_key="k", base_url="u")
    ans.synthesize("q", [{"id": "a", "memory": "m"}], reference_date="22 October, 2023")
    sys_msg = client.last_kwargs["messages"][0]["content"]
    assert "22 October, 2023" in sys_msg
    # Strict-fallback is off by default → no "unknown" exception clause.
    assert "output the single word: unknown" not in sys_msg


def test_strict_unknown_fallback_appends_exception_clause(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient(["ok"])
    _install(monkeypatch, mod, client)
    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(
        model="m", api_key="k", base_url="u", strict_unknown_fallback=True
    )
    ans.synthesize("q", [], reference_date="1 May, 2023")
    sys_msg = client.last_kwargs["messages"][0]["content"]
    assert "output: ANSWER: unknown" in sys_msg


# -------------------------------------------------------------- shared-memory prompt selection


@pytest.mark.parametrize("time_field", ["created_at", "updated_at"])
@pytest.mark.parametrize("strict_fallback", [False, True])
@pytest.mark.parametrize("empty_memories", [False, True])
@pytest.mark.parametrize("prompt_name", [
    "mem_r2", "our_pro_v1", "our_pro_v2", "our_pro_v3",
    "our_pro_v11", "our_pro_v12", "our_pro_v13", "our_pro_v14",
])
def test_selected_prompt_changes_only_system_prompt(
    monkeypatch, time_field, strict_fallback, empty_memories, prompt_name,
):
    """The opt-in prompt must preserve retrieval rendering and request settings."""
    from uni_mem.prompts.answerer import (
        ANSWERER_STRICT_FALLBACK_CLAUSE,
        get_answerer_prompt,
    )
    from uni_mem.utils.external_answerer import ExternalAnswerer

    raw = "The timestamp places the event in May.\nANSWER: May 2023"
    client = _ScriptedClient([raw, raw])
    _install(monkeypatch, _make_fake_openai(), client)
    memories = [] if empty_memories else [
        {"id": "a", "memory": "Alice visited Bob in May 2023.",
         "created_at": "2023-05-08", "updated_at": "2023-05-10"},
        {"id": "b", "memory": "Bob planned the visit.", "created_at": "2023-05-09"},
    ]
    requests = []
    for name in ("default", prompt_name):
        answerer = ExternalAnswerer(
            model="gpt-4o-2024-11-20", api_key="k", base_url="http://test.invalid/v1",
            answerer_prompt=name, memory_time_field=time_field,
            strict_unknown_fallback=strict_fallback,
        )
        assert answerer.synthesize(
            "When did Alice visit Bob?", memories, reference_date="10 May, 2023",
        ) == "May 2023"
        requests.append(dict(client.last_kwargs))

    old_messages = requests[0].pop("messages")
    new_messages = requests[1].pop("messages")
    assert requests[0] == requests[1]
    assert requests[1]["max_tokens"] == 512
    assert requests[1]["temperature"] == 0.0
    assert len(old_messages) == len(new_messages) == 2
    assert old_messages[1] == new_messages[1]
    assert old_messages[0] != new_messages[0]
    assert new_messages[0] == {
        "role": "system",
        "content": get_answerer_prompt(prompt_name).format(
            reference_date="10 May, 2023",
            strict_fallback=ANSWERER_STRICT_FALLBACK_CLAUSE if strict_fallback else "",
        ),
    }


# -------------------------------------------------------------- ray-pickle safety


def test_external_answerer_is_picklable(monkeypatch):
    """Regression: rllm ships env_args (incl. this object) into Ray actors via
    cloudpickle. The OpenAI SDK's httpx pool holds a threading.RLock, so we
    must defer client construction and drop it from pickle state."""
    import pickle

    mod = _make_fake_openai()
    client = _ScriptedClient(["pong"])
    _install(monkeypatch, mod, client)

    from uni_mem.utils.external_answerer import ExternalAnswerer

    ans = ExternalAnswerer(model="m", api_key="k", base_url="u", max_retries=2)
    # __init__ must not eagerly build the client.
    assert ans._client is None

    blob = pickle.dumps(ans)
    restored = pickle.loads(blob)

    assert restored.model == "m"
    assert restored.max_retries == 2
    assert restored._client is None  # client is rebuilt lazily per worker

    # And first synthesize() on the restored object should rebuild a client
    # via the (still installed) fake openai module.
    out = restored.synthesize("q", [])
    assert out == "pong"
    assert restored._client is client
