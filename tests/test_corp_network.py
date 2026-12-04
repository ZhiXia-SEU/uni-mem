"""Tests for rl4memory/_corp_network.py — opt-in corp-network bootstrap.

We don't depend on real openai/anthropic/requests/httpx being installed; tests
inject fake modules into ``sys.modules`` before invoking ``_corp_network._apply``.
This mirrors the pattern in ``tests/test_external_answerer.py``.

Each test sets RL4MEMORY_CORP_NETWORK explicitly via monkeypatch and forces the
patches to (re-)apply by mutating sys.modules + clearing the
``_rl4memory_corp_patched`` flag on the fake modules.
"""
from __future__ import annotations

import ssl
import sys
import types


import uni_mem._corp_network as corp


# ----------------------------------------------------------- helpers


def _fake_openai_module() -> types.ModuleType:
    """Construct a fake openai module with OpenAI / AsyncOpenAI base classes.

    Each call returns a fresh module so per-test patch state is isolated.
    """
    mod = types.ModuleType("openai")

    class OpenAI:
        def __init__(self, **kwargs):
            # Capture the kwargs the (patched) constructor passes through —
            # tests assert on these.
            self.captured_kwargs = kwargs

    class AsyncOpenAI:
        def __init__(self, **kwargs):
            self.captured_kwargs = kwargs

    mod.OpenAI = OpenAI
    mod.AsyncOpenAI = AsyncOpenAI
    return mod


def _fake_anthropic_module() -> types.ModuleType:
    mod = types.ModuleType("anthropic")

    class Anthropic:
        def __init__(self, **kwargs):
            self.captured_kwargs = kwargs

    class AsyncAnthropic:
        def __init__(self, **kwargs):
            self.captured_kwargs = kwargs

    mod.Anthropic = Anthropic
    mod.AsyncAnthropic = AsyncAnthropic
    return mod


def _fake_httpx_module() -> types.ModuleType:
    """Fake httpx supporting Client / AsyncClient / Timeout / HTTPTransport.

    Each fake captures ctor kwargs so tests can assert on verify/proxy/mounts.
    """
    mod = types.ModuleType("httpx")

    class _Captured:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Client(_Captured):
        pass

    class AsyncClient(_Captured):
        pass

    class HTTPTransport(_Captured):
        pass

    class AsyncHTTPTransport(_Captured):
        pass

    class Timeout:
        def __init__(self, *a, **kw):
            self.args = a
            self.kwargs = kw

    mod.Client = Client
    mod.AsyncClient = AsyncClient
    mod.HTTPTransport = HTTPTransport
    mod.AsyncHTTPTransport = AsyncHTTPTransport
    mod.Timeout = Timeout
    return mod


# ----------------------------------------------------------- tests


def test_disabled_is_noop(monkeypatch):
    """When RL4MEMORY_CORP_NETWORK is unset, _apply() returns False and skips work."""
    monkeypatch.delenv("RL4MEMORY_CORP_NETWORK", raising=False)
    saved_default_ctx = ssl._create_default_https_context
    try:
        result = corp._apply()
        assert result is False
        assert corp.is_active() is False
        # ssl default context untouched
        assert ssl._create_default_https_context is saved_default_ctx
    finally:
        ssl._create_default_https_context = saved_default_ctx


def test_is_active_truthy_values(monkeypatch):
    for v in ["1", "true", "TRUE", "yes", "on"]:
        monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", v)
        assert corp.is_active() is True
    for v in ["", "0", "false", "no", "off"]:
        monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", v)
        assert corp.is_active() is False


def test_enabled_replaces_ssl_default(monkeypatch):
    monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", "1")
    saved_default_ctx = ssl._create_default_https_context
    try:
        corp._patch_ssl()
        assert ssl._create_default_https_context is ssl._create_unverified_context
    finally:
        ssl._create_default_https_context = saved_default_ctx


def test_build_httpx_client_uses_proxy_and_no_verify(monkeypatch):
    monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", "1")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test:8080")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    fake_httpx = _fake_httpx_module()
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    sync_client = corp.build_httpx_client(async_=False)
    assert isinstance(sync_client, fake_httpx.Client)
    assert sync_client.kwargs["verify"] is False
    # No `proxy=` at Client level any more — proxy lives on the catch-all mount.
    assert "proxy" not in sync_client.kwargs
    mounts = sync_client.kwargs["mounts"]
    assert "all://" in mounts
    catchall = mounts["all://"]
    assert isinstance(catchall, fake_httpx.HTTPTransport)
    assert catchall.kwargs["proxy"] == "http://proxy.test:8080"
    assert catchall.kwargs["verify"] is False

    async_client = corp.build_httpx_client(async_=True)
    assert isinstance(async_client, fake_httpx.AsyncClient)
    assert async_client.kwargs["verify"] is False
    assert isinstance(async_client.kwargs["mounts"]["all://"], fake_httpx.AsyncHTTPTransport)


def test_build_httpx_client_honors_no_proxy(monkeypatch):
    """NO_PROXY entries get direct transports; only catch-all carries the proxy."""
    monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", "1")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test:8080")
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,*.internal")
    fake_httpx = _fake_httpx_module()
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    client = corp.build_httpx_client(async_=False)
    mounts = client.kwargs["mounts"]
    for host in ("localhost", "127.0.0.1", "*.internal"):
        key = f"all://{host}"
        assert key in mounts, f"missing bypass mount for {host!r}; got {list(mounts)}"
        bypass = mounts[key]
        assert isinstance(bypass, fake_httpx.HTTPTransport)
        assert bypass.kwargs["verify"] is False
        # bypass transport must not carry a proxy
        assert "proxy" not in bypass.kwargs or bypass.kwargs["proxy"] is None
    # catch-all keeps the proxy
    assert mounts["all://"].kwargs["proxy"] == "http://proxy.test:8080"


def test_build_httpx_client_no_proxy_set(monkeypatch):
    """When HTTP(S)_PROXY are unset, single direct Client — no mounts, no proxy kwarg."""
    monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", "1")
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    monkeypatch.delenv("https_proxy", raising=False)
    fake_httpx = _fake_httpx_module()
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    client = corp.build_httpx_client(async_=False)
    assert client.kwargs["verify"] is False
    assert "proxy" not in client.kwargs
    assert "mounts" not in client.kwargs


def test_openai_patched_injects_http_client(monkeypatch):
    monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", "1")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test:8080")

    fake_openai = _fake_openai_module()
    fake_httpx = _fake_httpx_module()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    corp._patch_openai()

    # Now constructing an OpenAI client without http_client should auto-inject one.
    client = fake_openai.OpenAI(api_key="sk-test")
    assert "http_client" in client.captured_kwargs
    assert isinstance(client.captured_kwargs["http_client"], fake_httpx.Client)
    assert client.captured_kwargs["http_client"].kwargs["verify"] is False

    async_client = fake_openai.AsyncOpenAI(api_key="sk-test")
    assert isinstance(async_client.captured_kwargs["http_client"], fake_httpx.AsyncClient)


def test_openai_patched_user_can_override_http_client(monkeypatch):
    """Caller-supplied http_client wins over the auto-injected default."""
    monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", "1")
    fake_openai = _fake_openai_module()
    fake_httpx = _fake_httpx_module()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    corp._patch_openai()

    user_client = object()
    instance = fake_openai.OpenAI(api_key="sk-test", http_client=user_client)
    assert instance.captured_kwargs["http_client"] is user_client


def test_patch_idempotent(monkeypatch):
    """Calling _patch_openai twice doesn't double-wrap (no nested subclasses)."""
    monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", "1")
    fake_openai = _fake_openai_module()
    fake_httpx = _fake_httpx_module()
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    corp._patch_openai()
    first_class = fake_openai.OpenAI
    corp._patch_openai()
    assert fake_openai.OpenAI is first_class  # unchanged second time


def test_anthropic_patched_when_installed(monkeypatch):
    monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", "1")
    fake_anthropic = _fake_anthropic_module()
    fake_httpx = _fake_httpx_module()
    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic)
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    corp._patch_anthropic()

    instance = fake_anthropic.Anthropic(api_key="sk-ant-test")
    assert "http_client" in instance.captured_kwargs
    assert isinstance(instance.captured_kwargs["http_client"], fake_httpx.Client)


def test_patch_skipped_when_sdk_missing(monkeypatch):
    """_patch_openai / _patch_anthropic are silent no-ops when the SDK isn't installed."""
    monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", "1")
    # Force ImportError on `import openai` / `import anthropic`.
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setitem(sys.modules, "anthropic", None)

    # Should not raise.
    corp._patch_openai()
    corp._patch_anthropic()


def test_apply_disabled_short_circuits(monkeypatch):
    """When the flag is off, _apply() doesn't even import optional SDKs."""
    monkeypatch.delenv("RL4MEMORY_CORP_NETWORK", raising=False)
    # Inject fakes that would explode if accessed (raise on attr lookup).
    booby_trap = types.ModuleType("openai")

    def boom(*a, **kw):
        raise AssertionError("openai should not be touched when corp-network is OFF")

    booby_trap.OpenAI = boom
    booby_trap.AsyncOpenAI = boom
    monkeypatch.setitem(sys.modules, "openai", booby_trap)

    # _apply should return False immediately, without invoking _patch_openai.
    assert corp._apply() is False
