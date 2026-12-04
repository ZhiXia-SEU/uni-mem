"""Tests for ``rl4memory/_dotenv.py``.

The loader has three contract guarantees we must not regress:

1. ``override=False`` — environment values that are already set win over .env.
2. Missing ``.env`` is silently a no-op (no FileNotFoundError, no warning spam).
3. Missing ``python-dotenv`` is silently a no-op (we don't want a hard
   dependency for users who only `export` keys manually).

We don't trigger ``.env`` autoload via ``import uni_mem`` here — the package
is already imported by the test session, and re-importing won't re-run the
side effect. Instead we drive ``uni_mem._dotenv._load()`` directly.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest

import uni_mem._dotenv as dotenv_mod


@pytest.fixture
def patched_env_path(tmp_path, monkeypatch):
    """Point ``_dotenv._ENV_PATH`` at a tmp file so we can author content per test."""
    env_file = tmp_path / ".env"
    monkeypatch.setattr(dotenv_mod, "_ENV_PATH", env_file)
    return env_file


def test_missing_env_file_is_noop(patched_env_path, monkeypatch):
    """No .env file → _load returns False, no exception, env unchanged."""
    monkeypatch.delenv("DOTENV_TEST_KEY_X", raising=False)
    assert not patched_env_path.exists()
    assert dotenv_mod._load() is False
    assert "DOTENV_TEST_KEY_X" not in os.environ


def test_load_sets_unset_env(patched_env_path, monkeypatch):
    """A key not in os.environ gets populated from .env."""
    monkeypatch.delenv("DOTENV_TEST_KEY_A", raising=False)
    patched_env_path.write_text("DOTENV_TEST_KEY_A=from_file\n", encoding="utf-8")

    pytest.importorskip("dotenv")
    loaded = dotenv_mod._load()
    assert loaded is True
    assert os.environ.get("DOTENV_TEST_KEY_A") == "from_file"


def test_existing_env_wins_over_file(patched_env_path, monkeypatch):
    """override=False contract: shell-exported values are preserved."""
    monkeypatch.setenv("DOTENV_TEST_KEY_B", "from_shell")
    patched_env_path.write_text("DOTENV_TEST_KEY_B=from_file\n", encoding="utf-8")

    pytest.importorskip("dotenv")
    dotenv_mod._load()
    assert os.environ["DOTENV_TEST_KEY_B"] == "from_shell"


def test_missing_dotenv_package_is_noop(patched_env_path, monkeypatch):
    """If python-dotenv isn't importable, _load returns False without raising,
    even when a .env file exists."""
    patched_env_path.write_text("DOTENV_TEST_KEY_C=from_file\n", encoding="utf-8")
    monkeypatch.delenv("DOTENV_TEST_KEY_C", raising=False)

    # Simulate import failure by injecting a sentinel into sys.modules that
    # raises on attribute access — cheaper than rebuilding sys.path.
    saved = sys.modules.pop("dotenv", None)
    monkeypatch.setitem(sys.modules, "dotenv", None)  # `import dotenv` → ImportError
    try:
        result = dotenv_mod._load()
    finally:
        if saved is not None:
            sys.modules["dotenv"] = saved
        else:
            sys.modules.pop("dotenv", None)

    assert result is False
    assert "DOTENV_TEST_KEY_C" not in os.environ


def test_repo_root_anchored_at_package_parent():
    """The default _ENV_PATH should point at the repo root (one level above the
    package), regardless of cwd. We don't assert the path *exists* — only that
    it's structurally correct."""
    expected = Path(pkg_root := importlib.import_module("uni_mem").__file__).resolve().parent.parent / ".env"
    # Re-import _dotenv to re-resolve _ENV_PATH from the original code path.
    fresh = importlib.reload(importlib.import_module("uni_mem._dotenv"))
    assert fresh._ENV_PATH == expected
    del pkg_root  # silence unused
