"""Tests for RewardJudge: temperature=0 guard, binary parse, cache hit, retry,
terminal fail-loud, Ray-picklability.

Like test_external_answerer, we inject a fake ``openai`` module into
``sys.modules`` before each test — RewardJudge lazy-imports ``OpenAI`` and the
exception types, so the fake takes effect on every construct/judge call.
"""
from __future__ import annotations

import pickle
import sys
import types

import pytest

from uni_mem.utils.reward_judge import RewardJudge, RewardJudgeError


def _make_fake_openai():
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
    mod.OpenAI = None
    return mod


def _install(monkeypatch, mod, client):
    mod.OpenAI = lambda **kw: client  # noqa: E731
    monkeypatch.setitem(sys.modules, "openai", mod)
    return mod


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeCompletion:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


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
                nxt = outer._script.pop(0)
                if isinstance(nxt, BaseException):
                    raise nxt
                return _FakeCompletion(nxt)

        class _Chat:
            def __init__(self):
                self.completions = _Completions()

        self.chat = _Chat()


_CORRECT = '{"reasoning": "matches", "label": "CORRECT"}'
_WRONG = '{"reasoning": "different topic", "label": "WRONG"}'


# -------------------------------------------------------------- temperature guard


def test_temperature_zero_required(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient([_CORRECT]))
    with pytest.raises(ValueError, match="temperature=0"):
        RewardJudge(model="m", temperature=0.1, api_key="k", base_url="u")


def test_max_retries_floor(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient([_CORRECT]))
    with pytest.raises(ValueError, match="max_retries"):
        RewardJudge(model="m", api_key="k", base_url="u", max_retries=0)


def test_bad_mode_rejected(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient([_CORRECT]))
    with pytest.raises(ValueError, match="mode"):
        RewardJudge(model="m", api_key="k", base_url="u", mode="weird")


def test_mem0_base_mode_uses_screenshot_template_without_evidence(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([_CORRECT])
    _install(monkeypatch, mod, client)
    j = RewardJudge(model="m", api_key="k", base_url="u", mode="mem0_base")
    assert j.judge(
        question="What gift did Alice receive?",
        reference=["a blue bracelet"],
        pred="Alice received a blue bracelet.",
        evidence="SECRET_GOLD_EVIDENCE",
    ) is True
    prompt = client.last_kwargs["messages"][0]["content"]
    assert prompt.startswith("Your task is to label an answer")
    assert "Question: What gift did Alice receive?" in prompt
    assert "Gold answer: a blue bracelet" in prompt
    assert "Generated answer: Alice received a blue bracelet." in prompt
    assert "SECRET_GOLD_EVIDENCE" not in prompt
    assert "Evidence" not in prompt


# -------------------------------------------------------------- binary verdict parse


def test_correct_verdict_true(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([_CORRECT])
    _install(monkeypatch, mod, client)
    j = RewardJudge(model="m", api_key="k", base_url="u")
    out = j.judge(question="q", reference=["gold"], pred="gold-ish", evidence="ev")
    assert out is True
    assert client.call_count == 1
    # T=0 actually sent to the endpoint.
    assert client.last_kwargs["temperature"] == 0.0


def test_wrong_verdict_false(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient([_WRONG]))
    j = RewardJudge(model="m", api_key="k", base_url="u")
    assert j.judge(question="q", reference=["gold"], pred="nope") is False


def test_label_parsed_from_prose_wrapped_json(monkeypatch):
    # _extract_label's regex fallback handles a label embedded in prose.
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient(['Sure! "label": "CORRECT" ok']))
    j = RewardJudge(model="m", api_key="k", base_url="u")
    assert j.judge(question="q", reference=["g"], pred="p") is True


# -------------------------------------------------------------- cache


def test_cache_hit_skips_second_call(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([_CORRECT])  # only ONE scripted response
    _install(monkeypatch, mod, client)
    j = RewardJudge(model="m", api_key="k", base_url="u")
    kw = dict(question="q", reference=["gold"], pred="gold-ish", evidence="ev")
    first = j.judge(**kw)
    second = j.judge(**kw)  # identical triple → served from cache, no 2nd call
    assert first is second is True
    assert client.call_count == 1


def test_cache_distinguishes_pred(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([_CORRECT, _WRONG])
    _install(monkeypatch, mod, client)
    j = RewardJudge(model="m", api_key="k", base_url="u")
    a = j.judge(question="q", reference=["gold"], pred="alpha", evidence="ev")
    b = j.judge(question="q", reference=["gold"], pred="beta", evidence="ev")
    assert a is True and b is False
    assert client.call_count == 2  # different pred → distinct key → 2 calls


# -------------------------------------------------------------- retry / fail-loud


def test_retries_then_succeeds(monkeypatch):
    mod = _make_fake_openai()
    err = mod.APITimeoutError("transient")
    client = _ScriptedClient([err, _CORRECT])
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    j = RewardJudge(model="m", api_key="k", base_url="u", max_retries=3)
    assert j.judge(question="q", reference=["g"], pred="p") is True
    assert client.call_count == 2


def test_unparseable_verdict_retried_then_raises(monkeypatch):
    # HTTP 200 with no extractable label → ValueError inside the loop → retried,
    # then RewardJudgeError after exhaustion (fail-LOUD, never silent WRONG).
    mod = _make_fake_openai()
    client = _ScriptedClient(["no verdict here", "still nothing"])
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    j = RewardJudge(model="m", api_key="k", base_url="u", max_retries=2)
    with pytest.raises(RewardJudgeError):
        j.judge(question="q", reference=["g"], pred="p")
    assert client.call_count == 2


def test_terminal_failure_raises_loud(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([mod.APIError("down"), mod.APIError("still down")])
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    j = RewardJudge(model="m", api_key="k", base_url="u", max_retries=2)
    with pytest.raises(RewardJudgeError):
        j.judge(question="q", reference=["g"], pred="p")


# -------------------------------------------------------------- picklability


def test_getstate_drops_client_and_cache(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([_CORRECT])
    _install(monkeypatch, mod, client)
    j = RewardJudge(model="m", api_key="k", base_url="u")
    j.judge(question="q", reference=["g"], pred="p")  # warm the cache + client
    assert j._client is not None and len(j._cache) == 1
    # Round-trip through pickle (Ray cloudpickle into a TaskRunner actor).
    clone = pickle.loads(pickle.dumps(j))
    assert clone._client is None  # live client dropped
    assert clone._cache == {}     # cache reset cold per worker
    assert clone.model == "m" and clone.temperature == 0.0
