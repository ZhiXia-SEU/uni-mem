"""Tests for the airgapped proxy-sanitize path in ``rl4memory/_dotenv.py``.

Contract (see ``rl4memory/_dotenv.py`` docstring):

* ``RL4MEMORY_AIRGAPPED`` truthy in the real env → ``_sanitize()`` blanks every
  proxy env var (both cases, incl. ``ALL_PROXY``) to ``""`` and pins
  ``RL4MEMORY_CORP_NETWORK="0"``, running BEFORE ``load_dotenv``.
* Switch off → ``_sanitize()`` is a no-op; ``.env``/``_corp_network`` behavior
  is unchanged (the genuine corp-dev path is preserved).

The regression that matters most (GAP B): a stale ``.env`` carrying
``HTTP_PROXY=...`` + ``RL4MEMORY_CORP_NETWORK=1`` must NOT be able to route an
airgapped process through a proxy. ``_sanitize()`` runs first, so ``.env`` can
neither resurrect the proxy nor re-enable corp-network.

We drive ``_dotenv._load()`` / ``_sanitize()`` directly (importing the package
again won't re-run the import-time side effect). Env is mutated via
``monkeypatch.setenv/delenv`` so it auto-restores.
"""
from __future__ import annotations

import os
import sys
import types

import pytest

import uni_mem._corp_network as corp
import uni_mem._dotenv as dotenv_mod


_ALL_PROXY_KEYS = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
)


@pytest.fixture
def patched_env_path(tmp_path, monkeypatch):
    """Point ``_dotenv._ENV_PATH`` at a tmp file so we author .env content per test."""
    env_file = tmp_path / ".env"
    monkeypatch.setattr(dotenv_mod, "_ENV_PATH", env_file)
    return env_file


def test_airgapped_deletes_all_proxy_vars(monkeypatch):
    """Switch on → every proxy var blanked to "" (present-but-falsy), corp pinned "0".

    Empty string, not deleted: an absent key would be reloaded from a stale .env
    by the load_dotenv(override=False) that runs right after; "" blocks that and
    reads as "no proxy" to httpx/requests/qdrant-client.
    """
    monkeypatch.setenv("RL4MEMORY_AIRGAPPED", "1")
    for k in _ALL_PROXY_KEYS:
        monkeypatch.setenv(k, "http://corp-proxy.internal:8080")
    monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", "1")

    assert dotenv_mod._sanitize() is True
    for k in _ALL_PROXY_KEYS:
        assert os.environ.get(k) == "", f"{k} should have been blanked to ''"
    assert os.environ["RL4MEMORY_CORP_NETWORK"] == "0"


def test_airgapped_off_is_noop(monkeypatch):
    """Switch unset → sanitize returns False and touches nothing."""
    monkeypatch.delenv("RL4MEMORY_AIRGAPPED", raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://corp-proxy.internal:8080")

    assert dotenv_mod._sanitize() is False
    assert os.environ["HTTP_PROXY"] == "http://corp-proxy.internal:8080"


def test_sanitize_beats_dotenv_proxy(patched_env_path, monkeypatch):
    """GAP B regression: a stale .env can't resurrect proxy/corp when airgapped.

    _load() runs _sanitize() before load_dotenv, and pins corp="0" so
    override=False refuses to reload =1 from the file.
    """
    pytest.importorskip("dotenv")
    patched_env_path.write_text(
        "HTTP_PROXY=http://corp-proxy.internal:8080\n"
        "RL4MEMORY_CORP_NETWORK=1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RL4MEMORY_AIRGAPPED", "1")
    # Simulate a freshly-spawned worker: proxy/corp NOT inherited from the shell.
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("RL4MEMORY_CORP_NETWORK", raising=False)

    dotenv_mod._load()

    # Blanked to "" and NOT reloaded from .env (the whole point of GAP B).
    assert os.environ.get("HTTP_PROXY") == ""
    assert os.environ["RL4MEMORY_CORP_NETWORK"] == "0"


def test_corp_network_stays_off_after_airgapped_load(patched_env_path, monkeypatch):
    """After the airgapped load, _corp_network is inert: is_active False, _apply no-op."""
    pytest.importorskip("dotenv")
    patched_env_path.write_text(
        "HTTP_PROXY=http://corp-proxy.internal:8080\n"
        "RL4MEMORY_CORP_NETWORK=1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RL4MEMORY_AIRGAPPED", "1")
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("RL4MEMORY_CORP_NETWORK", raising=False)

    dotenv_mod._load()

    assert corp.is_active() is False
    # Booby-trapped openai: _apply must not touch it when corp is off.
    booby = types.ModuleType("openai")

    def boom(*a, **kw):  # pragma: no cover - only fires on a bug
        raise AssertionError("openai must not be patched after airgapped sanitize")

    booby.OpenAI = boom
    booby.AsyncOpenAI = boom
    monkeypatch.setitem(sys.modules, "openai", booby)
    assert corp._apply() is False


def test_airgapped_precedence_over_corp_in_env(monkeypatch):
    """Real-env RL4MEMORY_CORP_NETWORK=1 is overridden to "0" when airgapped."""
    monkeypatch.setenv("RL4MEMORY_AIRGAPPED", "1")
    monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", "1")
    monkeypatch.setenv("HTTPS_PROXY", "http://corp-proxy.internal:8080")

    assert dotenv_mod._sanitize() is True
    assert os.environ["RL4MEMORY_CORP_NETWORK"] == "0"
    assert os.environ.get("HTTPS_PROXY") == ""


def test_corp_path_preserved_when_not_airgapped(patched_env_path, monkeypatch):
    """No-regression: switch off leaves a genuine corp env intact."""
    pytest.importorskip("dotenv")
    monkeypatch.delenv("RL4MEMORY_AIRGAPPED", raising=False)
    monkeypatch.setenv("RL4MEMORY_CORP_NETWORK", "1")
    monkeypatch.setenv("HTTPS_PROXY", "http://corp-proxy.internal:8080")
    # .env present but its values must not clobber the real-env ones (override=False).
    patched_env_path.write_text("SOME_OTHER_KEY=x\n", encoding="utf-8")

    dotenv_mod._load()

    assert os.environ["HTTPS_PROXY"] == "http://corp-proxy.internal:8080"
    assert os.environ["RL4MEMORY_CORP_NETWORK"] == "1"
    assert corp.is_active() is True


def test_airgapped_truthy_variants(monkeypatch):
    """_airgapped honors the same truthy set as _corp_network.is_active."""
    for v in ["1", "true", "TRUE", "yes", "on"]:
        monkeypatch.setenv("RL4MEMORY_AIRGAPPED", v)
        assert dotenv_mod._airgapped() is True
    for v in ["", "0", "false", "no", "off"]:
        monkeypatch.setenv("RL4MEMORY_AIRGAPPED", v)
        assert dotenv_mod._airgapped() is False
