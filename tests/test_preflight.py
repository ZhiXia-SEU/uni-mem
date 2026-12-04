"""Tests for the startup connectivity preflight (rl4memory/utils/preflight.py).

Planning is pure (no network): assert on WHICH checks get planned per args /
mem0 config. Probes are tested against fake ``openai`` / ``httpx`` modules
injected into sys.modules (same pattern as test_external_answerer) — the
preflight lazy-imports both inside the probe functions.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from uni_mem.utils.preflight import (
    CheckResult,
    PlannedCheck,
    check_chat_endpoint,
    check_embedding_endpoint,
    check_http_get,
    execute_checks,
    plan_run_eval_checks,
)


# ------------------------------------------------------------------ fixtures


def _args(**over):
    base = dict(
        vllm_base_url="http://localhost:8000/v1",
        external_answerer=True,
        mem0_aligned_pass=False,
        answerer_model="answerer-m",
        answerer_api_key="ak",
        answerer_base_url="http://relay:8300/v1",
        judge="gpt-4o",
        judge_model="judge-m",
        judge_api_key="jk",
        judge_base_url="http://relay:8300/v1",
        preflight_timeout=5.0,
    )
    base.update(over)
    return SimpleNamespace(**base)


def _real_mem0_cfg(**vs_over):
    vs_conf = {
        "collection_name": "c",
        "host": "qhost",
        "port": 7333,
        "embedding_model_dims": 1024,
    }
    vs_conf.update(vs_over)
    return {
        "llm": {"provider": "openai", "config": {"model": "gpt-4.1-mini"}},
        "embedder": {
            "provider": "openai",
            "config": {
                "model": "qwen3-embedding",
                "api_key": "ek",
                "openai_base_url": "http://embed:8001/v1",
            },
        },
        "vector_store": {"provider": "qdrant", "config": vs_conf},
    }


def _by_name(checks):
    return {c.name: c for c in checks}


def _install_fake_openai(monkeypatch, *, chat=None, embed_dims=None, embed_exc=None):
    """Fake openai module: OpenAI() returns a client whose chat/embeddings
    either succeed or raise the scripted exception."""
    mod = types.ModuleType("openai")
    seen = {"client_kwargs": None, "chat_kwargs": None, "embed_kwargs": None}

    class _Client:
        def __init__(self, **kwargs):
            seen["client_kwargs"] = kwargs
            outer = self

            class _Completions:
                def create(self, **kw):
                    seen["chat_kwargs"] = kw
                    if isinstance(chat, BaseException):
                        raise chat
                    return SimpleNamespace()

            class _Embeddings:
                def create(self, **kw):
                    seen["embed_kwargs"] = kw
                    if isinstance(embed_exc, BaseException):
                        raise embed_exc
                    vec = [0.0] * (embed_dims or 8)
                    return SimpleNamespace(data=[SimpleNamespace(embedding=vec)])

            outer.chat = SimpleNamespace(completions=_Completions())
            outer.embeddings = _Embeddings()

    mod.OpenAI = _Client
    monkeypatch.setitem(sys.modules, "openai", mod)
    return seen


def _install_fake_httpx(monkeypatch, *, status_code=200, exc=None, json_body=None):
    mod = types.ModuleType("httpx")
    seen = {"url": None, "kwargs": None}

    def get(url, **kwargs):
        seen["url"] = url
        seen["kwargs"] = kwargs
        if isinstance(exc, BaseException):
            raise exc
        resp = SimpleNamespace(status_code=status_code)
        if json_body is not None:
            # Only attach .json when the test supplies a body: the probe must
            # stay safe against a 200 that isn't JSON, and omitting the attribute
            # here is what exercises that path.
            resp.json = lambda: json_body
        return resp

    mod.get = get
    monkeypatch.setitem(sys.modules, "httpx", mod)
    return seen


def _collection_body(size):
    """The shape qdrant's GET /collections/{name} returns for mem0's layout:
    an UNNAMED dense vector plus a named sparse 'bm25' slot."""
    return {
        "result": {
            "status": "green",
            "config": {
                "params": {
                    "vectors": {"size": size, "distance": "Cosine"},
                    "sparse_vectors": {"bm25": {"modifier": "idf"}},
                }
            },
        },
        "status": "ok",
    }


# ------------------------------------------------------------------ planning


def test_plan_full_real_backend():
    checks = plan_run_eval_checks(_args(), _real_mem0_cfg())
    names = [c.name for c in checks]
    # judge deduped away: same (model?) no — model differs, so judge stays.
    assert names == ["policy-vllm", "answerer", "judge", "embedder", "qdrant"]

    by = _by_name(checks)
    assert by["policy-vllm"].params["url"] == "http://localhost:8000/v1/models"
    assert by["answerer"].params == {
        "model": "answerer-m", "api_key": "ak", "base_url": "http://relay:8300/v1",
        "extra_body": None,
    }
    assert by["embedder"].params == {
        "model": "qwen3-embedding", "api_key": "ek",
        "base_url": "http://embed:8001/v1", "expect_dims": 1024,
    }
    assert by["qdrant"].params == {
        "base_url": "http://qhost:7333", "collection": "c", "expect_dims": 1024,
    }


def test_plan_mock_mem0_skips_embedder_and_qdrant():
    checks = plan_run_eval_checks(_args(), None)
    names = [c.name for c in checks]
    assert "embedder" not in names
    assert "qdrant" not in names
    assert "policy-vllm" in names


def test_plan_judge_none_skips_judge():
    checks = plan_run_eval_checks(_args(judge="none"), None)
    assert "judge" not in [c.name for c in checks]


def test_plan_self_answer_mode_skips_answerer():
    checks = plan_run_eval_checks(
        _args(external_answerer=False, mem0_aligned_pass=False), None
    )
    assert "answerer" not in [c.name for c in checks]


def test_plan_mem0_aligned_pass_needs_answerer_even_in_self_answer_mode():
    checks = plan_run_eval_checks(
        _args(external_answerer=False, mem0_aligned_pass=True), None
    )
    assert "answerer" in [c.name for c in checks]


def test_plan_dedupes_judge_when_same_target_as_answerer():
    a = _args(
        judge_model="answerer-m", judge_api_key="ak",
        judge_base_url="http://relay:8300/v1",
    )
    checks = plan_run_eval_checks(a, None)
    names = [c.name for c in checks]
    assert "answerer" in names
    assert "judge" not in names


def test_plan_env_fallbacks_mirror_answerer_resolution(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://env-relay/v1")
    a = _args(
        answerer_api_key=None, answerer_base_url=None,
        judge_api_key=None, judge_base_url=None,
    )
    by = _by_name(plan_run_eval_checks(a, None))
    assert by["answerer"].params["api_key"] == "env-key"
    assert by["answerer"].params["base_url"] == "http://env-relay/v1"
    assert by["judge"].params["api_key"] == "env-key"


def test_plan_file_backed_qdrant_skips_http_probe():
    cfg = _real_mem0_cfg(path="/tmp/qdrant_local")
    names = [c.name for c in plan_run_eval_checks(_args(), cfg)]
    assert "qdrant" not in names
    assert "embedder" in names  # embedder probe unaffected


def test_plan_vllm_url_trailing_slash_normalized():
    checks = plan_run_eval_checks(_args(vllm_base_url="http://h:8000/v1/"), None)
    assert _by_name(checks)["policy-vllm"].params["url"] == "http://h:8000/v1/models"


# ------------------------------------------------------------------ probes


def test_check_http_get_ok(monkeypatch):
    seen = _install_fake_httpx(monkeypatch, status_code=200)
    r = check_http_get("q", url="http://qhost:6333/collections", timeout=3.0)
    assert r.ok
    assert seen["url"] == "http://qhost:6333/collections"
    assert seen["kwargs"]["timeout"] == 3.0


def test_check_http_get_http_error_status(monkeypatch):
    _install_fake_httpx(monkeypatch, status_code=502)
    r = check_http_get("q", url="http://qhost:6333/collections")
    assert not r.ok
    assert "502" in r.detail


def test_check_http_get_connection_failure_mentions_url_and_proxy(monkeypatch):
    _install_fake_httpx(monkeypatch, exc=ConnectionError("refused"))
    monkeypatch.setenv("http_proxy", "http://corp-proxy:3128")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    r = check_http_get("q", url="http://qhost:6333/collections")
    assert not r.ok
    assert "ConnectionError" in r.detail
    assert "http://qhost:6333/collections" in r.detail
    assert "no_proxy" in r.detail  # proxy hijack hint


def test_check_http_get_no_proxy_hint_without_proxy_env(monkeypatch):
    _install_fake_httpx(monkeypatch, exc=ConnectionError("refused"))
    for k in ("http_proxy", "https_proxy", "all_proxy",
              "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(k, raising=False)
    r = check_http_get("q", url="http://qhost:6333/collections")
    assert not r.ok
    assert "no_proxy" not in r.detail


def test_check_chat_ok_sends_one_token_ping(monkeypatch):
    seen = _install_fake_openai(monkeypatch)
    r = check_chat_endpoint(
        "answerer", model="m", api_key="k", base_url="http://relay/v1", timeout=3.0
    )
    assert r.ok
    assert seen["client_kwargs"]["max_retries"] == 0
    assert seen["client_kwargs"]["timeout"] == 3.0
    assert seen["chat_kwargs"]["max_tokens"] == 1
    assert seen["chat_kwargs"]["model"] == "m"


def test_check_chat_missing_key_fails_without_network(monkeypatch):
    seen = _install_fake_openai(monkeypatch)
    r = check_chat_endpoint("answerer", model="m", api_key=None, base_url="http://x/v1")
    assert not r.ok
    assert "api key unset" in r.detail
    assert seen["client_kwargs"] is None  # never touched the client


def test_check_chat_failure_masks_key(monkeypatch):
    _install_fake_openai(monkeypatch, chat=ConnectionError("refused"))
    r = check_chat_endpoint(
        "answerer", model="m", api_key="sk-secret-123456", base_url="http://x/v1"
    )
    assert not r.ok
    assert "sk-secret-123456" not in r.detail
    assert "sk-sec" in r.detail  # masked prefix retained for identification


def test_check_embedding_ok_reports_dims(monkeypatch):
    _install_fake_openai(monkeypatch, embed_dims=1024)
    r = check_embedding_endpoint(
        "embedder", model="e", api_key="k", base_url="http://embed/v1", expect_dims=1024
    )
    assert r.ok
    assert "dims=1024" in r.detail


def test_check_embedding_dim_mismatch_fails(monkeypatch):
    _install_fake_openai(monkeypatch, embed_dims=1536)
    r = check_embedding_endpoint(
        "embedder", model="e", api_key="k", base_url="http://embed/v1", expect_dims=1024
    )
    assert not r.ok
    assert "1536" in r.detail and "1024" in r.detail


def test_check_embedding_no_expected_dims_passes(monkeypatch):
    _install_fake_openai(monkeypatch, embed_dims=1536)
    r = check_embedding_endpoint(
        "embedder", model="e", api_key="k", base_url="http://embed/v1", expect_dims=None
    )
    assert r.ok


# ------------------------------------------------------------------ execution


def test_execute_checks_runs_all_and_aggregates(monkeypatch):
    _install_fake_httpx(monkeypatch, status_code=200)
    _install_fake_openai(monkeypatch, chat=ConnectionError("dead relay"))
    planned = [
        PlannedCheck("policy-vllm", "http", {"url": "http://h:8000/v1/models"}),
        PlannedCheck("answerer", "chat", {
            "model": "m", "api_key": "k", "base_url": "http://x/v1",
        }),
    ]
    results = {r.name: r for r in execute_checks(planned, timeout=2.0)}
    assert results["policy-vllm"].ok
    assert not results["answerer"].ok


def test_execute_checks_unknown_kind_reports_not_raises():
    (r,) = execute_checks([PlannedCheck("bogus", "nope", {})])
    assert not r.ok
    assert "nope" in r.detail


def test_execute_checks_empty_plan():
    assert execute_checks([]) == []


# ------------------------------------------------------------------ wiring


def test_run_eval_parse_args_has_preflight_flags():
    from uni_mem.eval.legacy_runner import parse_args

    args = parse_args(["--use-mock-mem0"])
    assert args.skip_preflight is False
    assert args.preflight_timeout == 20.0
    args = parse_args(["--use-mock-mem0", "--skip-preflight", "--preflight-timeout", "5"])
    assert args.skip_preflight is True
    assert args.preflight_timeout == 5.0


def test_run_eval_preflight_reads_factory_config(monkeypatch):
    """run_eval_preflight plans from Mem0Factory.current_config(): mock mode →
    no embedder/qdrant probes; the two relay probes + vllm run and pass."""
    import logging

    from uni_mem.tools.mem0_factory import Mem0Factory
    from uni_mem.utils.preflight import run_eval_preflight

    _install_fake_httpx(monkeypatch, status_code=200)
    _install_fake_openai(monkeypatch)

    saved_cfg, saved_mock = Mem0Factory._config, Mem0Factory._use_mock
    try:
        Mem0Factory.use_mock(True)
        assert Mem0Factory.current_config() is None
        ok = run_eval_preflight(_args(), logger=logging.getLogger("t"))
        assert ok
    finally:
        Mem0Factory._config, Mem0Factory._use_mock = saved_cfg, saved_mock


def test_mem0_factory_current_config_returns_copy():
    from uni_mem.tools.mem0_factory import Mem0Factory

    saved_cfg, saved_mock = Mem0Factory._config, Mem0Factory._use_mock
    try:
        Mem0Factory._use_mock = False
        Mem0Factory.configure({"embedder": {"provider": "openai"}})
        cfg = Mem0Factory.current_config()
        assert cfg == {"embedder": {"provider": "openai"}}
        cfg["embedder"]["provider"] = "mutated"
        assert Mem0Factory.current_config() == {"embedder": {"provider": "openai"}}
    finally:
        Mem0Factory._config, Mem0Factory._use_mock = saved_cfg, saved_mock


# ------------------------------------------ qdrant collection probe (dims pinning)
#
# This probe closes the half of the dim footgun the embedder probe cannot see.
# The embedder probe compares the ENDPOINT's output dims against the configured
# embedding_model_dims; this one compares the configured dims against the dims the
# target collection was actually BUILT at. mem0's Qdrant.create_col short-circuits
# on an existing collection without ever comparing VectorParams.size, and its
# insert() has no try/except — so before this check, a self-consistent config
# aimed at a stale collection passed startup and died on the first memory write.


def test_qdrant_collection_probe_hits_the_named_collection(monkeypatch):
    from uni_mem.utils.preflight import check_qdrant_collection

    seen = _install_fake_httpx(monkeypatch, json_body=_collection_body(1024))
    r = check_qdrant_collection(
        "qdrant", base_url="http://qhost:7333", collection="c", expect_dims=1024,
    )
    assert seen["url"] == "http://qhost:7333/collections/c"
    assert r.ok
    assert "dims=1024" in r.detail


def test_qdrant_collection_probe_fails_on_stale_dims(monkeypatch):
    from uni_mem.utils.preflight import check_qdrant_collection

    _install_fake_httpx(monkeypatch, json_body=_collection_body(1024))
    r = check_qdrant_collection(
        "qdrant", base_url="http://qhost:7333", collection="c", expect_dims=2560,
    )
    assert not r.ok
    assert "dims=1024" in r.detail and "dims=2560" in r.detail
    # The message must name the way out, not just the symptom.
    assert "--collection-name" in r.detail
    assert "rl4mem_d2560_" in r.detail


def test_missing_collection_is_a_pass_not_a_failure(monkeypatch):
    """A fresh --collection-name is the NORMAL first-run path: mem0 creates the
    collection on first use. Failing here would block every new sweep arm."""
    from uni_mem.utils.preflight import check_qdrant_collection

    _install_fake_httpx(monkeypatch, status_code=404)
    r = check_qdrant_collection(
        "qdrant", base_url="http://qhost:7333", collection="brand-new", expect_dims=2560,
    )
    assert r.ok
    assert "not created yet" in r.detail
    assert "dims=2560" in r.detail


def test_qdrant_down_still_fails(monkeypatch):
    """The 404-is-fine rule must not swallow a genuinely unreachable qdrant."""
    from uni_mem.utils.preflight import check_qdrant_collection

    _install_fake_httpx(monkeypatch, exc=RuntimeError("connection refused"))
    r = check_qdrant_collection("qdrant", base_url="http://qhost:7333", collection="c")
    assert not r.ok
    assert "connection refused" in r.detail
    assert "http://qhost:7333/collections/c" in r.detail


def test_qdrant_server_error_fails(monkeypatch):
    from uni_mem.utils.preflight import check_qdrant_collection

    _install_fake_httpx(monkeypatch, status_code=500)
    r = check_qdrant_collection("qdrant", base_url="http://qhost:7333", collection="c")
    assert not r.ok
    assert "HTTP 500" in r.detail


@pytest.mark.parametrize(
    "body",
    [
        None,                                                    # 200 that isn't JSON
        {"result": {"config": {"params": {}}}},                  # no vectors key
        {"result": {"config": {"params": {"vectors": {          # named vectors, disagreeing
            "a": {"size": 1024}, "b": {"size": 2560}}}}}},
    ],
)
def test_unreadable_dims_passes_rather_than_false_failing(monkeypatch, body):
    """A preflight that false-fails on an unrecognised payload is worse than one
    that misses: it blocks runs that would have worked."""
    from uni_mem.utils.preflight import check_qdrant_collection

    _install_fake_httpx(monkeypatch, json_body=body)
    r = check_qdrant_collection(
        "qdrant", base_url="http://qhost:7333", collection="c", expect_dims=2560,
    )
    assert r.ok


def test_named_dense_vector_layout_is_understood(monkeypatch):
    """mem0 creates the dense vector unnamed, but tolerate the named layout."""
    from uni_mem.utils.preflight import check_qdrant_collection

    _install_fake_httpx(monkeypatch, json_body={
        "result": {"config": {"params": {"vectors": {"dense": {"size": 2560}}}}}
    })
    ok = check_qdrant_collection(
        "qdrant", base_url="http://qhost:7333", collection="c", expect_dims=2560)
    bad = check_qdrant_collection(
        "qdrant", base_url="http://qhost:7333", collection="c", expect_dims=1024)
    assert ok.ok and not bad.ok


def test_no_collection_name_falls_back_to_bare_liveness(monkeypatch):
    """Rather than guessing at mem0's default name, degrade to the old probe."""
    from uni_mem.utils.preflight import check_qdrant_collection

    seen = _install_fake_httpx(monkeypatch, status_code=200)
    r = check_qdrant_collection("qdrant", base_url="http://qhost:7333", collection=None)
    assert seen["url"] == "http://qhost:7333/collections"
    assert r.ok


def test_no_expect_dims_only_checks_existence(monkeypatch):
    from uni_mem.utils.preflight import check_qdrant_collection

    _install_fake_httpx(monkeypatch, json_body=_collection_body(1024))
    r = check_qdrant_collection("qdrant", base_url="http://qhost:7333", collection="c")
    assert r.ok
    assert "exists" in r.detail


def test_execute_checks_dispatches_the_new_kind(monkeypatch):
    """The runner table must know the kind, or execute_checks reports
    'unknown check kind' — a failure that looks like a dead service."""
    from uni_mem.utils.preflight import PlannedCheck, execute_checks

    _install_fake_httpx(monkeypatch, json_body=_collection_body(2560))
    results = execute_checks([PlannedCheck("qdrant", "qdrant_collection", {
        "base_url": "http://qhost:7333", "collection": "c", "expect_dims": 2560,
    })], timeout=1.0)
    assert len(results) == 1 and results[0].ok
