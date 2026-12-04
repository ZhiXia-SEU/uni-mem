"""Snapshot tests pinning the mem0ai private APIs that add_raw depends on.

add_raw (in rl4memory/tools/patched_mem0_memory.py) composes three private
mem0 APIs to write all three storage backends without invoking mem0's
internal fact-extraction LLM:
  1. mem0.memory.main._build_filters_and_metadata  (module-level fn)
  2. Memory._create_memory                         (writes vector_store + history)
  3. Memory._link_entities_for_memory              (writes entity_store)

Python's underscore convention does NOT prevent subclasses from calling
these — but mem0 may rename or change their signatures on minor bumps.
If that happens silently, add_raw still imports but silently breaks at
runtime (wrong call args -> AttributeError / TypeError, or worse, half-
written records). These tests freeze the expected names/signatures so
any drift surfaces as a red test before it reaches production.

If mem0 changes one of these on a planned bump, update both this snapshot
AND patched_mem0_memory.add_raw together.

Skipped locally on machines without mem0 installed (Windows dev box, mac);
runs wherever the pinned mem0ai version is installed.
"""
from __future__ import annotations

import inspect

import pytest

pytest.importorskip("mem0")

import mem0  # noqa: E402
import mem0.memory.main as _mem0_main  # noqa: E402
from mem0 import Memory  # noqa: E402

_TESTED_VERSION = "2.0.6"


def test_mem0_version_pinned():
    """add_raw was authored against this exact version. Bumping mem0 requires
    re-running the rest of this file to confirm the private APIs still match.
    """
    installed = getattr(mem0, "__version__", None)
    assert installed == _TESTED_VERSION, (
        f"add_raw / patched_mem0_memory pinned to mem0ai {_TESTED_VERSION}, "
        f"got {installed!r}. Re-run the rest of this test file against the "
        f"new version, update add_raw if signatures drifted, then bump _TESTED_VERSION."
    )


def test_build_filters_and_metadata_signature():
    """_build_filters_and_metadata must accept user_id / agent_id / run_id /
    input_metadata and return a (metadata, filters) pair. add_raw relies on
    both of those return slots."""
    fn = getattr(_mem0_main, "_build_filters_and_metadata", None)
    assert fn is not None, (
        "mem0.memory.main._build_filters_and_metadata is missing. add_raw "
        "needs it to normalize session ids into payload metadata."
    )
    sig = inspect.signature(fn)
    for required in ("user_id", "agent_id", "run_id", "input_metadata"):
        assert required in sig.parameters, (
            f"_build_filters_and_metadata signature drifted: "
            f"missing kw {required!r}. Got {list(sig.parameters)}"
        )


def test_memory_has_create_memory():
    """_create_memory is the one-stop primitive that writes vector_store
    (with text_lemmatized) AND db.add_history(ADD). add_raw composes it
    as step (a)."""
    assert hasattr(Memory, "_create_memory"), (
        "Memory._create_memory missing. add_raw cannot write vector_store + history."
    )
    sig = inspect.signature(Memory._create_memory)
    params = list(sig.parameters)
    # Expected: (self, data, existing_embeddings, metadata) in mem0 2.0.2.
    # We pin by checking those names are present (allow extra kw-only params later).
    for required in ("data", "existing_embeddings", "metadata"):
        assert required in sig.parameters, (
            f"Memory._create_memory signature drifted: missing {required!r}. "
            f"Got {params}"
        )


def test_memory_has_link_entities_for_memory():
    """_link_entities_for_memory writes entity_store rows + linked_memory_ids.
    add_raw composes it as step (b) so search-time entity boost stays alive."""
    assert hasattr(Memory, "_link_entities_for_memory"), (
        "Memory._link_entities_for_memory missing. add_raw cannot keep "
        "entity_store in sync; search-time entity boost will silently degrade."
    )
    sig = inspect.signature(Memory._link_entities_for_memory)
    params = list(sig.parameters)
    # Expected: (self, memory_id, text, filters) in mem0 2.0.2.
    for required in ("memory_id", "filters"):
        assert required in sig.parameters, (
            f"Memory._link_entities_for_memory signature drifted: "
            f"missing {required!r}. Got {params}"
        )


def test_add_raw_present_on_patched_memory():
    """Smoke check: after importing the patched module, the public add_raw
    handle exists on both sync and async subclasses."""
    from uni_mem.tools.patched_mem0_memory import (
        PatchedAsyncMem0Memory,
        PatchedMem0Memory,
    )
    assert callable(getattr(PatchedMem0Memory, "add_raw", None))
    assert callable(getattr(PatchedAsyncMem0Memory, "add_raw", None))
