"""Optional corp-network bootstrap: proxy + SSL bypass + httpx injection.

Activated when ``RL4MEMORY_CORP_NETWORK=1`` is set in the environment (read AFTER
``_dotenv`` populated ``os.environ`` from ``.env``). Disabled by default — local
macOS / CI / external A800 see no behavior change.

When active, the module:

1. Replaces ``ssl._create_default_https_context`` with an unverified context
   (catches ``urllib.request`` / ``http.client`` and any stdlib-based callers).
2. Monkey-patches ``requests.Session.merge_environment_settings`` to force
   ``verify=False`` on every Session, then silences urllib3's insecure-request
   warning. Skipped if ``requests`` isn't installed.
3. Subclasses ``openai.OpenAI`` / ``openai.AsyncOpenAI`` (and
   ``anthropic.Anthropic``) so the constructor receives a default
   ``http_client=httpx.Client(verify=False, proxy=...)``. Subclassing keeps
   ``isinstance`` checks intact and lets explicit user-supplied ``http_client``
   win via ``setdefault``. Skipped per-SDK if not installed.

Proxy URL is read from ``HTTPS_PROXY`` (preferred) or ``HTTP_PROXY``.
``NO_PROXY`` is parsed and materialized into httpx ``mounts`` so per-host
bypass works without relying on ``trust_env`` (which is effectively disabled
once an explicit ``proxy=`` is passed at the Client level). ``localhost`` /
``127.0.0.1`` and patterns like ``*.internal`` therefore route directly even
though the catch-all transport goes through the corp proxy.

Each step is import-tolerant: if a third-party SDK isn't installed, that step
is skipped silently — the package as a whole still imports successfully.

Idempotent: ``_apply()`` may be called multiple times; the openai/anthropic
patches are guarded by ``_rl4memory_corp_patched`` flags.
"""
from __future__ import annotations

import os
import warnings
from typing import Any


_TRUTHY = {"1", "true", "yes", "on"}


def is_active() -> bool:
    """Return True iff RL4MEMORY_CORP_NETWORK is set to a truthy value."""
    return os.environ.get("RL4MEMORY_CORP_NETWORK", "").strip().lower() in _TRUTHY


def _proxy_url() -> str | None:
    """Resolve proxy URL from env, preferring HTTPS_PROXY over HTTP_PROXY.

    Lower-case variants honored as a courtesy (some shells / docker setups
    only set one casing).
    """
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        v = os.environ.get(key)
        if v:
            return v
    return None


def _no_proxy_patterns() -> list[str]:
    """Parse NO_PROXY / no_proxy into a list of host patterns.

    Empty entries and a leading ``.`` (legacy curl-style ``.internal``) are
    stripped. Returns ``[]`` if neither var is set.
    """
    raw = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    out: list[str] = []
    for part in raw.split(","):
        host = part.strip().lstrip(".")
        if host:
            out.append(host)
    return out


def build_httpx_client(*, async_: bool = False) -> Any:
    """Return an httpx.Client / AsyncClient with verify=False and proxy from env.

    When a proxy is set, ``NO_PROXY`` entries are materialized as per-host
    httpx ``mounts`` so localhost / intranet hosts bypass the corp proxy
    (``trust_env`` does not help once ``proxy=`` is passed at the Client level).

    Raises ImportError if httpx isn't installed — callers should only invoke
    this from a path where httpx is already a transitive dep (e.g. via the
    openai SDK).
    """
    import httpx  # type: ignore

    proxy = _proxy_url()
    timeout = httpx.Timeout(60.0, connect=10.0)
    cls = httpx.AsyncClient if async_ else httpx.Client

    if proxy is None:
        # No proxy configured — single direct transport, NO_PROXY is moot.
        return cls(verify=False, timeout=timeout)

    # Build per-host mounts: NO_PROXY entries get a transport WITHOUT proxy,
    # everything else falls through to the catch-all transport WITH proxy.
    transport_cls = httpx.AsyncHTTPTransport if async_ else httpx.HTTPTransport
    mounts: dict[str, Any] = {}
    for host in _no_proxy_patterns():
        mounts[f"all://{host}"] = transport_cls(verify=False)
    mounts["all://"] = transport_cls(verify=False, proxy=proxy)

    try:
        return cls(verify=False, timeout=timeout, mounts=mounts)
    except TypeError:
        # Very old httpx without `mounts=` — degrade to legacy `proxies=`.
        # NO_PROXY won't be honored on this fallback path.
        try:
            return cls(verify=False, proxy=proxy, timeout=timeout)
        except TypeError:
            return cls(verify=False, proxies=proxy, timeout=timeout)


def _patch_ssl() -> None:
    import ssl

    try:
        ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore[attr-defined]
    except AttributeError:
        # Stripped Python build without _create_unverified_context — rare; skip.
        warnings.warn("uni_mem._corp_network: ssl._create_unverified_context unavailable; SSL bypass not applied")


def _patch_requests() -> None:
    try:
        import requests  # type: ignore
        import urllib3  # type: ignore
    except ImportError:
        return

    try:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    except Exception:  # noqa: BLE001
        pass

    if getattr(requests.Session, "_rl4memory_corp_patched", False):
        return

    _orig = requests.Session.merge_environment_settings

    def merge_environment_settings(self, url, proxies, stream, verify, cert):  # type: ignore[no-redef]
        settings = _orig(self, url, proxies, stream, verify, cert)
        settings["verify"] = False
        return settings

    requests.Session.merge_environment_settings = merge_environment_settings  # type: ignore[assignment]
    requests.Session._rl4memory_corp_patched = True  # type: ignore[attr-defined]


def _patch_openai() -> None:
    try:
        import openai  # type: ignore
    except ImportError:
        return

    if getattr(openai, "_rl4memory_corp_patched", False):
        return

    _orig_sync = getattr(openai, "OpenAI", None)
    _orig_async = getattr(openai, "AsyncOpenAI", None)
    if _orig_sync is None or _orig_async is None:
        # Older openai SDK or some odd import shim — bail rather than crash.
        return

    class _PatchedOpenAI(_orig_sync):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            if "http_client" not in kwargs or kwargs["http_client"] is None:
                kwargs["http_client"] = build_httpx_client(async_=False)
            super().__init__(*args, **kwargs)

    class _PatchedAsyncOpenAI(_orig_async):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            if "http_client" not in kwargs or kwargs["http_client"] is None:
                kwargs["http_client"] = build_httpx_client(async_=True)
            super().__init__(*args, **kwargs)

    openai.OpenAI = _PatchedOpenAI  # type: ignore[assignment]
    openai.AsyncOpenAI = _PatchedAsyncOpenAI  # type: ignore[assignment]
    openai._rl4memory_corp_patched = True  # type: ignore[attr-defined]


def _patch_anthropic() -> None:
    try:
        import anthropic  # type: ignore
    except ImportError:
        return

    if getattr(anthropic, "_rl4memory_corp_patched", False):
        return

    _orig = getattr(anthropic, "Anthropic", None)
    _orig_async = getattr(anthropic, "AsyncAnthropic", None)
    if _orig is None:
        return

    class _PatchedAnthropic(_orig):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            if "http_client" not in kwargs or kwargs["http_client"] is None:
                kwargs["http_client"] = build_httpx_client(async_=False)
            super().__init__(*args, **kwargs)

    anthropic.Anthropic = _PatchedAnthropic  # type: ignore[assignment]

    if _orig_async is not None:
        class _PatchedAsyncAnthropic(_orig_async):  # type: ignore[misc, valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                if "http_client" not in kwargs or kwargs["http_client"] is None:
                    kwargs["http_client"] = build_httpx_client(async_=True)
                super().__init__(*args, **kwargs)

        anthropic.AsyncAnthropic = _PatchedAsyncAnthropic  # type: ignore[assignment]

    anthropic._rl4memory_corp_patched = True  # type: ignore[attr-defined]


def _apply() -> bool:
    """Apply all corp-network patches. No-op if RL4MEMORY_CORP_NETWORK isn't set.

    Returns True iff patches were applied this call.
    """
    if not is_active():
        return False
    _patch_ssl()
    _patch_requests()
    _patch_openai()
    _patch_anthropic()
    return True


_APPLIED: bool = _apply()
