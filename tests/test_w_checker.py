"""Tests for WChecker + WProbe (Phase D strict-W承重墙).

WChecker mirrors RewardJudge's shape (T=0 guard, binary parse, cache, retry,
terminal fail-loud, Ray-picklability) — but with a POLICY-INDEPENDENT cache key
(no pred) and a stricter fidelity prompt. WProbe is the injectable "find the
candidate memory" strategy (scheme A high-k search / B full get_all → checker).

Like test_reward_judge, a fake ``openai`` module is injected into sys.modules so
the lazy ``OpenAI`` import resolves to a scripted client.
"""
from __future__ import annotations

import pickle
import sys
import types

import pytest

from uni_mem.utils.w_checker import WChecker, WCheckerError, WProbe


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


_CORRECT = '{"reasoning": "fact value present", "label": "CORRECT"}'
_WRONG = '{"reasoning": "topical only", "label": "WRONG"}'


# -------------------------------------------------------------- construction guards


def test_temperature_zero_required(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient([_CORRECT]))
    with pytest.raises(ValueError, match="temperature=0"):
        WChecker(model="m", temperature=0.2, api_key="k", base_url="u")


def test_max_retries_floor(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient([_CORRECT]))
    with pytest.raises(ValueError, match="max_retries"):
        WChecker(model="m", api_key="k", base_url="u", max_retries=0)


def test_bad_mode_rejected(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient([_CORRECT]))
    with pytest.raises(ValueError, match="mode"):
        WChecker(model="m", api_key="k", base_url="u", mode="weird")


# -------------------------------------------------------------- binary verdict parse


def test_correct_verdict_true(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([_CORRECT])
    _install(monkeypatch, mod, client)
    c = WChecker(model="m", api_key="k", base_url="u")
    out = c.check(question="Dog name?", reference=["Max"], memory="adopted Max", evidence="ev")
    assert out is True
    assert client.call_count == 1
    assert client.last_kwargs["temperature"] == 0.0


def test_wrong_verdict_false(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient([_WRONG]))
    c = WChecker(model="m", api_key="k", base_url="u")
    assert c.check(question="Dog name?", reference=["Max"], memory="has a pet") is False


def test_label_parsed_from_prose(monkeypatch):
    mod = _make_fake_openai()
    _install(monkeypatch, mod, _ScriptedClient(['Sure! "label": "CORRECT" done']))
    c = WChecker(model="m", api_key="k", base_url="u")
    assert c.check(question="q", reference=["g"], memory="m") is True


# -------------------------------------------------------------- cache (policy-independent)


def test_cache_hit_skips_second_call(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([_CORRECT])  # only ONE scripted response
    _install(monkeypatch, mod, client)
    c = WChecker(model="m", api_key="k", base_url="u")
    kw = dict(question="q", reference=["Max"], memory="adopted Max", evidence="ev")
    assert c.check(**kw) is True
    assert c.check(**kw) is True  # identical triple → cache, no 2nd call
    assert client.call_count == 1


def test_cache_independent_of_pred_distinguishes_memory(monkeypatch):
    # The W cache key omits any pred and keys on the MEMORY text — different memory
    # → distinct key → a fresh call (proves it's keyed on the memory, not pred).
    mod = _make_fake_openai()
    client = _ScriptedClient([_CORRECT, _WRONG])
    _install(monkeypatch, mod, client)
    c = WChecker(model="m", api_key="k", base_url="u")
    a = c.check(question="q", reference=["Max"], memory="adopted Max", evidence="ev")
    b = c.check(question="q", reference=["Max"], memory="has a pet", evidence="ev")
    assert a is True and b is False
    assert client.call_count == 2


# -------------------------------------------------------------- retry / fail-loud


def test_retries_then_succeeds(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([mod.APITimeoutError("transient"), _CORRECT])
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    c = WChecker(model="m", api_key="k", base_url="u", max_retries=3)
    assert c.check(question="q", reference=["g"], memory="m") is True
    assert client.call_count == 2


def test_unparseable_verdict_retried_then_raises(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient(["no verdict", "still none"])
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    c = WChecker(model="m", api_key="k", base_url="u", max_retries=2)
    with pytest.raises(WCheckerError):
        c.check(question="q", reference=["g"], memory="m")
    assert client.call_count == 2


def test_terminal_failure_raises_loud(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([mod.APIError("down"), mod.APIError("still down")])
    _install(monkeypatch, mod, client)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    c = WChecker(model="m", api_key="k", base_url="u", max_retries=2)
    with pytest.raises(WCheckerError):
        c.check(question="q", reference=["g"], memory="m")


# -------------------------------------------------------------- picklability


def test_getstate_drops_client_and_cache(monkeypatch):
    mod = _make_fake_openai()
    client = _ScriptedClient([_CORRECT])
    _install(monkeypatch, mod, client)
    c = WChecker(model="m", api_key="k", base_url="u")
    c.check(question="q", reference=["g"], memory="m")  # warm client + cache
    assert c._client is not None and len(c._cache) == 1
    clone = pickle.loads(pickle.dumps(c))
    assert clone._client is None
    assert clone._cache == {}
    assert clone.model == "m" and clone.temperature == 0.0


# ============================================================== WProbe


class _RecordingChecker:
    """Stand-in for WChecker: verdict from a {memory-substring: True} rule, and
    records each memory text it judged so probe tests can assert call shape."""

    def __init__(self, faithful_if: str = "Max"):
        self.faithful_if = faithful_if
        self.seen: list[str] = []

    def check(self, *, question, reference, memory, evidence="", category=None) -> bool:
        self.seen.append(str(memory))
        return self.faithful_if.lower() in str(memory).lower()


class _FakeStore:
    """Minimal mem0-shaped store for probe tests: records search/get_all calls."""

    def __init__(self, memories: list[dict]):
        self._memories = memories
        self.search_calls: list[dict] = []
        self.get_all_calls: list[dict] = []

    def search(self, query, filters=None, top_k=5, **kw):
        self.search_calls.append({"query": query, "top_k": top_k, "filters": filters})
        return {"results": list(self._memories)[:top_k]}

    def get_all(self, filters=None, top_k=50, **kw):
        self.get_all_calls.append({"top_k": top_k, "filters": filters})
        return {"results": list(self._memories)[:top_k]}


def test_probe_bad_scheme_rejected():
    with pytest.raises(ValueError, match="scheme"):
        WProbe(checker=_RecordingChecker(), scheme="Z")


def test_probe_scheme_a_uses_search_and_finds_faithful():
    store = _FakeStore([
        {"id": "1", "memory": "has a pet"},
        {"id": "2", "memory": "adopted a dog named Max"},
    ])
    probe = WProbe(checker=_RecordingChecker("Max"), scheme="A", search_k=50)
    w = probe.probe(mem=store, run_id="r", question="Dog name?", reference=["Max"])
    assert w == 1.0
    # scheme A searched (not get_all), with the high search_k and gold-derived query.
    assert store.search_calls and not store.get_all_calls
    assert store.search_calls[0]["top_k"] == 50
    assert "Max" in store.search_calls[0]["query"]


def test_probe_scheme_a_miss_when_no_faithful_memory():
    store = _FakeStore([{"id": "1", "memory": "has a pet"}])
    probe = WProbe(checker=_RecordingChecker("Max"), scheme="A")
    w = probe.probe(mem=store, run_id="r", question="Dog name?", reference=["Max"])
    assert w == 0.0


def test_probe_scheme_b_uses_get_all():
    store = _FakeStore([
        {"id": "1", "memory": "has a pet"},
        {"id": "2", "memory": "adopted a dog named Max"},
    ])
    probe = WProbe(checker=_RecordingChecker("Max"), scheme="B")
    w = probe.probe(mem=store, run_id="r", question="Dog name?", reference=["Max"])
    assert w == 1.0
    assert store.get_all_calls and not store.search_calls


def test_probe_short_circuits_on_first_hit():
    # Faithful memory is FIRST; the checker should not be asked about later ones.
    store = _FakeStore([
        {"id": "1", "memory": "adopted a dog named Max"},
        {"id": "2", "memory": "another memory"},
    ])
    checker = _RecordingChecker("Max")
    WProbe(checker=checker, scheme="B").probe(
        mem=store, run_id="r", question="q", reference=["Max"]
    )
    assert checker.seen == ["adopted a dog named Max"]  # stopped after first hit


def test_probe_max_candidates_caps_checks():
    store = _FakeStore([{"id": str(i), "memory": f"m{i}"} for i in range(10)])
    checker = _RecordingChecker("never")  # nothing is faithful
    probe = WProbe(checker=checker, scheme="B", max_candidates=3)
    w = probe.probe(mem=store, run_id="r", question="q", reference=["x"])
    assert w == 0.0
    assert len(checker.seen) == 3  # capped


def test_probe_skips_empty_memory_text():
    store = _FakeStore([{"id": "1", "memory": ""}, {"id": "2", "memory": "Max here"}])
    checker = _RecordingChecker("Max")
    probe = WProbe(checker=checker, scheme="B")
    assert probe.probe(mem=store, run_id="r", question="q", reference=["Max"]) == 1.0
    assert checker.seen == ["Max here"]  # empty one skipped, not judged
