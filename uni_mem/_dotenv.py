"""Auto-load ``.env`` from the repo root at package import time.

Loaded with ``override=False`` — values already set in the real environment
(e.g. ``export OPENAI_API_KEY=...`` in your shell, or values injected by a
launcher script) take precedence over ``.env`` file content. This means:

* Locally: drop a ``.env`` at the repo root filled from ``.env.example``;
  CLI entries (``generate_sft_data``, ``train_sft``, ``train_memory_agent``,
  ``run_eval``) pick up keys without manual ``export``.
* On A800 / CI: pre-existing env wins, so a job-scheduler injection of
  ``OPENAI_API_KEY`` can't be silently overridden by a stale ``.env``.

If ``python-dotenv`` is not installed (e.g. someone runs the package without
``pip install -r requirements-dev.txt``) this module is a no-op — the four
env vars listed in ``.env.example`` simply have to be exported manually.

The repo-root path is anchored to *this file's* parent's parent
(``uni_mem/_dotenv.py`` → ``uni_mem/`` → ``RL4Memory/``), so the loader
works regardless of the caller's cwd.

Airgapped proxy sanitize (RL4MEMORY_AIRGAPPED)
----------------------------------------------
Before ``.env`` is read, ``_sanitize()`` runs. When ``RL4MEMORY_AIRGAPPED`` is
truthy *in the real environment*, it blanks every proxy env var
(``HTTP_PROXY`` / ``HTTPS_PROXY`` / ``ALL_PROXY`` / ``NO_PROXY``, both cases) to
``""`` and pins ``RL4MEMORY_CORP_NETWORK="0"``. This guarantees no in-process
HTTP client (answerer / judge / embedder / qdrant — all read ``os.environ`` for
proxy at construction time, *after* this bootstrap) can be routed through a corp
proxy on an airgapped training node. (Proxy vars are set to ``""`` rather than
deleted so the ``load_dotenv(override=False)`` that follows can't reload them
from a stale ``.env`` — an absent key would be reloaded, an empty one is not.)

Why here, why this ordering — ``_LOADED = _load()`` runs when ``_dotenv`` is
imported, and ``_dotenv`` is the *first* import in ``__init__.py`` (before
``_corp_network``). So sanitizing at the top of ``_load()`` runs BEFORE
``load_dotenv`` can pull ``HTTP_PROXY`` / ``RL4MEMORY_CORP_NETWORK=1`` back out
of a stale ``.env``, and BEFORE ``_corp_network._apply()`` decides whether to
monkey-patch ``openai.OpenAI`` with a proxy client. Setting
``RL4MEMORY_CORP_NETWORK="0"`` (present + non-truthy) makes ``override=False``
refuse to reload ``=1`` from ``.env``, so ``_corp_network`` stays a no-op.

The switch is *asymmetric on purpose*: ``RL4MEMORY_AIRGAPPED`` is read only from
the real env and decides early, so a stale ``.env`` cannot weaponize it; whereas
``.env``'s ``RL4MEMORY_CORP_NETWORK=1`` is neutralized when the switch is on. The
only path to a proxy is *not* setting the switch AND having
``RL4MEMORY_CORP_NETWORK=1`` in the real env — the genuine corp-dev case, which
is left fully intact (sanitize is a no-op when the switch is off).
"""
from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ENV_PATH = _REPO_ROOT / ".env"

_TRUTHY = {"1", "true", "yes", "on"}

# All proxy env vars any HTTP client in this stack might honor. httpx's
# ``trust_env`` reads every one of these (including ``ALL_PROXY``); the launcher
# shell historically cleared only HTTP/HTTPS/NO_PROXY, leaving ALL_PROXY as a
# hole. Both casings — some shells/docker setups only set one.
_PROXY_KEYS = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
)


def _airgapped() -> bool:
    """True iff RL4MEMORY_AIRGAPPED is set truthy in the real environment."""
    return os.environ.get("RL4MEMORY_AIRGAPPED", "").strip().lower() in _TRUTHY


def _sanitize() -> bool:
    """Strip proxy env + force corp-network off when airgapped. No-op otherwise.

    Runs before ``load_dotenv`` so a stale ``.env`` can neither resurrect the
    proxy vars nor flip ``RL4MEMORY_CORP_NETWORK`` back to ``1``. Returns True
    iff the airgapped sanitize was applied this call.

    Proxy vars are pinned to ``""`` (present but falsy), NOT deleted: deleting
    would make them absent, and the ``load_dotenv(override=False)`` call right
    after would happily reload ``HTTP_PROXY=...`` from a stale ``.env``. An empty
    string blocks that reload (the key is "already set") and is treated as
    "no proxy" by httpx / requests / qdrant-client alike.
    """
    if not _airgapped():
        return False
    for key in _PROXY_KEYS:
        os.environ[key] = ""
    # Present + non-truthy: override=False won't reload =1 from .env, and
    # _corp_network.is_active() returns False → _apply() no-ops.
    os.environ["RL4MEMORY_CORP_NETWORK"] = "0"
    # mem0's PostHog telemetry can't reach us.i.posthog.com on an airgapped box
    # — every Memory() construction eats connect timeouts for nothing (mem0
    # telemetry.py:14 reads this at ITS import, which happens lazily after this
    # bootstrap). setdefault: an explicit real-env opt-in survives.
    os.environ.setdefault("MEM0_TELEMETRY", "False")
    return True


def _load() -> bool:
    """Try to load .env. Returns True iff a file was loaded successfully."""
    _sanitize()  # airgapped proxy strip — must precede load_dotenv (see docstring)
    try:
        from dotenv import load_dotenv  # type: ignore
    except ImportError:
        return False
    if not _ENV_PATH.is_file():
        return False
    return bool(load_dotenv(_ENV_PATH, override=False))


_LOADED: bool = _load()
