"""Tests for the 7 memory tools and Mem0Factory.

Locally we run against MockMemory via Mem0Factory.use_mock(True). Real-mem0
behavior is exercised on the A800 (separate test marker â?out of scope here).
"""
from __future__ import annotations

import pytest

from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.tools.memory_tools import (
    AGENTIC_POLICY_TOOL_MAP,
    TOOL_MAP,
    AnswerQueryTool,
    CreateMemoryTool,
    DeleteMemoryTool,
    FinishEventTool,
    MemoryGetTool,
    MemoryGetAllTool,
    MemorySearchTool,
    UpdateMemoryTool,
    get_tools_schema,
    make_agentic_policy_tool_map,
    make_memory_search_tool,
    parse_tool_arguments,
)


@pytest.fixture(autouse=True)
def _mock_mem0_lifecycle():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


def test_tool_map_has_all_registered_tools():
    assert len(TOOL_MAP) == 9
    expected = {
        "memory_search", "create_memory", "update_memory", "delete_memory",
        "answer_query", "finish_event",
        "memory_get", "memory_get_all", "read_recent_dialogue",
    }
    assert set(TOOL_MAP.keys()) == expected


def test_agentic_policy_tool_maps():
    assert set(AGENTIC_POLICY_TOOL_MAP) == {
        "memory_search",
        "create_memory", "update_memory", "delete_memory",
        "answer_query", "finish_event",
    }


def test_get_tools_schema_defaults_to_agentic_policy_tools():
    names = {entry["function"]["name"] for entry in get_tools_schema()}
    assert names == set(AGENTIC_POLICY_TOOL_MAP)
    assert "memory_search" in names


def test_get_tools_schema_accepts_agentic_policy_tools():
    names = {entry["function"]["name"] for entry in get_tools_schema(AGENTIC_POLICY_TOOL_MAP)}
    assert names == set(AGENTIC_POLICY_TOOL_MAP)
    assert "memory_search" in names
    assert "memory_get_all" not in names
    assert "finish_event" in names


def test_memory_search_tool_schema_default_is_configurable():
    tool_cls = make_memory_search_tool(17)
    inst = tool_cls(name="memory_search")

    assert inst.json["function"]["parameters"]["properties"]["limit"]["default"] == 17
    assert tool_cls is make_memory_search_tool(17)


def test_memory_search_tool_configured_default_is_clamped_to_positive():
    tool_cls = make_memory_search_tool(0)
    inst = tool_cls(name="memory_search")

    assert inst.json["function"]["parameters"]["properties"]["limit"]["default"] == 1


def test_configured_memory_search_tool_map_survives_pickle_on_fresh_worker():
    """Regression for the Ray rollout-worker AttributeError: a tuned memory_search
    tool, AND the ``agent_args["tool_map"]`` dict that carries it, must unpickle in
    a process that never called ``make_memory_search_tool`` (the worker case).

    The earlier bug shipped a dynamically-typed ``MemorySearchToolLimit{N}`` class
    in the tool_map; pickling a *class* serializes it by qualname, so a worker that
    never built it raised ``Can't get attribute 'MemorySearchToolLimit{N}'``. The
    fix returns a ``functools.partial(MemorySearchTool, ...)`` — picklable by
    reference. We pickle the FACTORY VALUE itself (not just an instance) because
    that value is exactly what rides in ``agent_args["tool_map"]``.
    """
    import pickle

    import uni_mem.tools.memory_tools as mt

    # The real agent_args["tool_map"] shape: name -> tool factory value.
    tool_map = {"memory_search": make_memory_search_tool(20)}
    value_blob = pickle.dumps(tool_map["memory_search"])
    map_blob = pickle.dumps(tool_map)

    # Simulate the worker: it never called make_memory_search_tool(20), so any
    # per-limit cache entry / dynamic class symbol that the old scheme would have
    # leaked into the module is absent. (No-ops under the partial scheme, but they
    # assert the unpickle can't be secretly relying on driver-side state.)
    mt._CONFIGURED_MEMORY_SEARCH_TOOL_CACHE.pop(20, None)
    mt.__dict__.pop("MemorySearchToolLimit20", None)

    # rllm MultiTool builds each tool via value(name=name); do the same here.
    back_value = pickle.loads(value_blob)(name="memory_search")
    back_map = pickle.loads(map_blob)["memory_search"](name="memory_search")

    for inst in (back_value, back_map):
        assert isinstance(inst, MemorySearchTool)
        assert inst.default_limit == 20
        assert inst.name == "memory_search"
        assert inst.json["function"]["parameters"]["properties"]["limit"]["default"] == 20


def test_agentic_policy_tool_map_can_tune_memory_search_default():
    tool_map = make_agentic_policy_tool_map(memory_search_default_limit=13)
    schema = {
        entry["function"]["name"]: entry
        for entry in get_tools_schema(tool_map)
    }
    search_default = schema["memory_search"]["function"]["parameters"]["properties"]["limit"]["default"]

    assert search_default == 13
    assert set(tool_map) == set(AGENTIC_POLICY_TOOL_MAP)
    assert "memory_get_all" not in tool_map

    ext = make_agentic_policy_tool_map(memory_search_default_limit=13, include_answer_query=False)
    assert "answer_query" not in ext
    assert set(ext) == set(AGENTIC_POLICY_TOOL_MAP) - {"answer_query"}


def test_agentic_tool_schema_exposes_core_contract_tools_without_get_all():
    schema = {
        entry["function"]["name"]: entry["function"]
        for entry in get_tools_schema(AGENTIC_POLICY_TOOL_MAP)
    }

    assert "memory_get_all" not in schema
    assert "memory_get" not in schema
    assert {"memory_search", "create_memory", "answer_query", "finish_event"} <= set(schema)
    assert schema["finish_event"]["parameters"]["required"] == []
    assert schema["memory_search"]["parameters"]["required"] == ["query"]
    assert schema["answer_query"]["parameters"]["required"] == ["answer"]


@pytest.mark.parametrize("tool_cls", list(TOOL_MAP.values()))
def test_tool_constructable_with_only_name_kwarg(tool_cls):
    """rllm MultiTool calls tool_cls(name=name) â?no other args. Defaults must cover it."""
    inst = tool_cls(name=tool_cls.NAME)
    assert inst.name == tool_cls.NAME
    assert isinstance(inst.json, dict)
    fn = inst.json["function"]
    assert fn["name"] == tool_cls.NAME
    assert "description" in fn and fn["description"]
    assert fn["parameters"]["type"] == "object"


def test_create_memory_then_search_roundtrip():
    add = CreateMemoryTool(name="create_memory")
    search = MemorySearchTool(name="memory_search")
    rid = "ep_test_001"

    out = add.forward(
        content="The user's favorite color is blue.",
        _run_id=rid,
        _memory_metadata={"created_at": "2024-01-01T00:00:00+00:00"},
    )
    assert out.error is None
    assert out.output["id"]

    res = search.forward(query="favorite color", limit=3, _run_id=rid)
    assert res.error is None
    assert res.output["query"] == "favorite color"
    results = res.output["results"]
    assert isinstance(results, list)
    assert len(results) >= 1
    assert "color" in results[0]["memory"].lower()
    assert "id" in results[0]  # critical: update/delete need id
    assert "created_at" not in results[0]
    assert results[0]["updated_at"] == "2024-01-01T00:00:00+00:00"


def test_memory_search_filters_backend_fields_and_rounds_score():
    search = MemorySearchTool(name="memory_search")
    rid = "ep_test_filter"
    dirty = {
        "id": "m1",
        "memory": "Alice likes tea.",
        "hash": "deadbeef",
        "metadata": {"k": "v"},
        "score": 0.123456,
        "created_at": "2023-05-08T10:00:00-07:00",
        "updated_at": None,
        "run_id": rid,
        "user_id": "u1",
        "actor_id": "a1",
        "role": "user",
    }

    class _FakeMem:
        def search(self, query, filters, top_k):
            return {"results": [dirty]}

    Mem0Factory._instances[rid] = _FakeMem()
    res = search.forward(query="tea", limit=3, _run_id=rid)
    assert res.error is None
    assert res.output["results"] == [{
        "id": "m1",
        "memory": "Alice likes tea.",
        "score": 0.123,
        "updated_at": "2023-05-08T10:00:00-07:00",
    }]

    dirty["updated_at"] = "2023-06-01T10:00:00-07:00"
    res = search.forward(query="tea", limit=3, _run_id=rid)
    assert res.output["results"][0]["updated_at"] == "2023-06-01T10:00:00-07:00"


def test_update_memory_and_delete():
    add = CreateMemoryTool(name="create_memory")
    upd = UpdateMemoryTool(name="update_memory")
    dele = DeleteMemoryTool(name="delete_memory")
    get_all = MemoryGetAllTool(name="memory_get_all")
    rid = "ep_test_002"

    a = add.forward(
        content="Bob lives in Seattle.",
        _run_id=rid,
        _memory_metadata={"created_at": "2024-01-01T00:00:00+00:00"},
    )
    mid = a.output["id"]

    upd_out = upd.forward(
        memory_id=mid,
        content="Bob lives in Portland.",
        _run_id=rid,
        _memory_metadata={"updated_at": "2024-02-02T00:00:00+00:00"},
    )
    assert upd_out.error is None

    listing = get_all.forward(limit=10, _run_id=rid)
    contents = [m["memory"] for m in listing.output]
    assert any("Portland" in c for c in contents)
    updated = next(m for m in listing.output if "Portland" in m["memory"])
    assert "created_at" not in updated
    assert updated["updated_at"] == "2024-02-02T00:00:00+00:00"
    stored = Mem0Factory.get_or_create(rid).get(mid)
    assert stored["created_at"] == "2024-01-01T00:00:00+00:00"
    assert stored["updated_at"] == "2024-02-02T00:00:00+00:00"

    del_out = dele.forward(memory_id=mid, _run_id=rid)
    assert del_out.error is None
    assert get_all.forward(limit=10, _run_id=rid).output == []


def test_memory_get_reads_single_memory():
    add = CreateMemoryTool(name="create_memory")
    get = MemoryGetTool(name="memory_get")
    rid = "ep_test_get"

    created = add.forward(
        content="Alice likes oolong tea.",
        _run_id=rid,
        _memory_metadata={"created_at": "2024-01-01T00:00:00+00:00"},
    )
    mid = created.output["id"]

    out = get.forward(memory_id=mid, _run_id=rid)
    assert out.error is None
    assert out.output == {
        "id": mid,
        "memory": "Alice likes oolong tea.",
        "updated_at": "2024-01-01T00:00:00+00:00",
    }


def test_finish_event_passes_summary():
    tool = FinishEventTool(name="finish_event")
    out = tool.forward(summary="done")
    assert out.output == {"status": "event_finished", "summary": "done"}


def test_tool_missing_run_id_returns_error_not_crash():
    add = CreateMemoryTool(name="create_memory")
    out = add.forward(content="orphan write")  # no _run_id
    assert out.error and "_run_id" in out.error


def test_memory_tools_reject_empty_required_arguments():
    rid = "ep_empty_args"
    add = CreateMemoryTool(name="create_memory")
    search = MemorySearchTool(name="memory_search")
    update = UpdateMemoryTool(name="update_memory")
    delete = DeleteMemoryTool(name="delete_memory")
    get = MemoryGetTool(name="memory_get")

    assert "content" in add.forward(content="  ", _run_id=rid).error
    assert "query" in search.forward(query="", _run_id=rid).error
    assert "memory_id" in update.forward(memory_id="", content="ok", _run_id=rid).error
    assert "content" in update.forward(memory_id="m1", content=" \t", _run_id=rid).error
    assert "memory_id" in delete.forward(memory_id=" ", _run_id=rid).error
    assert "memory_id" in get.forward(memory_id="", _run_id=rid).error


def test_answer_query_passes_through():
    sa = AnswerQueryTool(name="answer_query")
    out = sa.forward(answer="42", _run_id="ep_x")
    assert out.output == {"answer": "42"}


def test_run_ids_are_isolated():
    add = CreateMemoryTool(name="create_memory")
    search = MemorySearchTool(name="memory_search")

    add.forward(content="alpha lives here", _run_id="ep_A")
    add.forward(content="beta lives here", _run_id="ep_B")

    a_results = search.forward(query="alpha", limit=5, _run_id="ep_A").output["results"]
    b_results = search.forward(query="alpha", limit=5, _run_id="ep_B").output["results"]
    assert any("alpha" in r["memory"] for r in a_results)
    # ep_B has no "alpha" memory â?score-based; substring miss â?score 0 but still listed
    # depending on Mock implementation. Check no leakage of "alpha lives here" content:
    assert all("alpha" not in r["memory"] for r in b_results)


def test_factory_cleanup_removes_namespace():
    add = CreateMemoryTool(name="create_memory")
    rid = "ep_clean"
    add.forward(content="forgettable", _run_id=rid)
    assert rid in Mem0Factory.active_run_ids()
    Mem0Factory.cleanup(rid)
    assert rid not in Mem0Factory.active_run_ids()


def test_factory_cleanup_deletes_registered_history_db_files(tmp_path):
    rid = "ep_history_cleanup"
    db_path = tmp_path / f"{rid}.db"
    sidecars = [
        db_path,
        tmp_path / f"{rid}.db-wal",
        tmp_path / f"{rid}.db-shm",
        tmp_path / f"{rid}.db-journal",
    ]
    for path in sidecars:
        path.write_text("x", encoding="utf-8")

    Mem0Factory._instances[rid] = type(
        "_FakeMem",
        (),
        {"delete_all": lambda self, run_id=None: {"deleted": 0}},
    )()
    Mem0Factory._history_db_paths[rid] = db_path

    Mem0Factory.cleanup(rid)

    assert rid not in Mem0Factory.active_run_ids()
    assert all(not path.exists() for path in sidecars)


def test_parse_tool_arguments_accepts_dict_and_string():
    assert parse_tool_arguments({"x": 1}) == {"x": 1}
    assert parse_tool_arguments('{"x": 1}') == {"x": 1}
    assert parse_tool_arguments("not json") == {"_raw": "not json"}
    assert parse_tool_arguments(None) == {}


# ---------------------------------------------------------------- search renderers

from uni_mem.tools.memory_tools import (  # noqa: E402
    SEARCH_RENDERERS,
    get_search_renderer,
    render_search_results_compact,
    render_search_results_full,
    search_render_probe,
)

_PROBE_PAYLOAD = {
    "query": "q",
    "results": [
        {"id": "abc", "memory": "Alice runs", "score": 0.5, "updated_at": "2024-01-02T03:04:05"},
    ],
}


def test_search_renderers_registry_known_names():
    # Locked set — adding/removing a renderer is a deliberate, reviewed change
    # (and shifts no spec_hash until a version selects the new name).
    assert set(SEARCH_RENDERERS) == {"compact", "full"}
    assert SEARCH_RENDERERS["compact"] is render_search_results_compact
    assert SEARCH_RENDERERS["full"] is render_search_results_full


def test_get_search_renderer_unknown_raises():
    with pytest.raises(ValueError, match="unknown search_render"):
        get_search_renderer("nope")


def test_full_renderer_differs_from_compact():
    compact = render_search_results_compact(_PROBE_PAYLOAD)
    full = render_search_results_full(_PROBE_PAYLOAD)
    assert compact != full
    # full keeps the raw UUID + full timestamp; compact trims to date.
    assert "2024-01-02T03:04:05" in full
    assert "2024-01-02T03:04:05" not in compact


def test_full_renderer_ignores_alias():
    # "full" shows real ids regardless of an alias map.
    assert render_search_results_full(_PROBE_PAYLOAD, alias_of=lambda u: "m1") == \
        render_search_results_full(_PROBE_PAYLOAD, alias_of=None)


def test_search_render_probe_is_deterministic_and_distinguishes_impls():
    assert search_render_probe("compact") == search_render_probe("compact")
    assert search_render_probe("compact")  # non-empty
    assert search_render_probe("compact") != search_render_probe("full")


def test_update_preserves_and_accumulates_chunk_lineage():
    """A memory re-edited from a later chunk keeps every chunk it passed through.

    line 53 code path. The known under-count is mem0's update overwriting
    chunk_idx with the updating chunk, so a memory first written from a gold chunk
    and later edited from another reads as belonging only to the later chunk.
    MockMemory.update must mirror PatchedMem0Memory._merge_chunk_lineage: lineage
    is unioned, never overwritten. Also covers the metadata=None update (a chunk
    with no unique session date), which must NOT drop the accumulated history.
    """
    add = CreateMemoryTool(name="create_memory")
    upd = UpdateMemoryTool(name="update_memory")
    get_all = MemoryGetAllTool(name="memory_get_all")
    rid = "ep_lineage_001"

    a = add.forward(
        content="Alice likes tea.",
        _run_id=rid,
        _memory_metadata={"chunk_idx": 0, "chunk_lineage": [0]},
    )
    mid = a.output["id"]

    # Update from chunk 3 — lineage must accumulate {0, 3}, not become [3].
    # Read the RAW store row (get_all through the tool layer strips metadata via
    # _compact_memory_item — lineage is hidden metadata, correct).
    r1 = upd.forward(
        memory_id=mid,
        content="Alice likes green tea.",
        _run_id=rid,
        _memory_metadata={"chunk_idx": 3, "chunk_lineage": [3]},
    )
    assert r1.error is None
    stored = Mem0Factory.get_or_create(rid).get(mid)
    assert stored["metadata"]["chunk_lineage"] == [0, 3]

    # Update with metadata=None (chunk with no unique session date): history kept.
    r2 = upd.forward(memory_id=mid, content="Alice loves iced green tea.", _run_id=rid)
    assert r2.error is None
    stored2 = Mem0Factory.get_or_create(rid).get(mid)
    assert stored2["metadata"]["chunk_lineage"] == [0, 3]
