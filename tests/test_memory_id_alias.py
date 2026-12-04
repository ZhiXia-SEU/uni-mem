"""Tests for the episode-local memory-id alias + compact search rendering.

Covers the model-facing token-saving path added to AgenticMemoryEnv:
- render_search_results_compact (pure function): alias substitution, date-only
  timestamps, score formatting, robustness to missing fields / empty results.
- alias round-trip through env.step: the model sees m1/m2..., and update/delete
  arguments carrying an alias are translated back to the real id before the
  backend runs; unknown aliases / raw ids pass through untouched.
- cache fidelity: the evidence cache fed to the external answerer keeps the full
  id + full timestamp, unaffected by the compact model-facing rendering.
- alias OFF: full ids are shown and the translation layer short-circuits.

All local-runnable (MockMemory, no rllm/vllm/qdrant).
"""
from __future__ import annotations

import pytest

from uni_mem._rllm_shim import RewardOutput
from uni_mem.environments.agentic_memory_env import AgenticMemoryEnv
from uni_mem.tools.mem0_factory import Mem0Factory
from uni_mem.tools.memory_tools import TOOL_MAP, render_search_results_compact


# ------------------------------------------------------------ pure function


def _alias_minter():
    table: dict[str, str] = {}
    seq = [0]

    def alias_of(u: str) -> str:
        if u not in table:
            seq[0] += 1
            table[u] = f"m{seq[0]}"
        return table[u]

    return alias_of, table


def test_render_aliases_id_and_trims_timestamp():
    payload = {
        "query": "Alice tea",
        "results": [
            {
                "id": "21316024-04bf-4b74-8673-841e1824898f",
                "memory": "Alice prefers jasmine tea",
                "score": 0.861,
                "updated_at": "2022-10-06T00:00:00+00:00",
            }
        ],
    }
    alias_of, table = _alias_minter()
    out = render_search_results_compact(payload, alias_of=alias_of)
    assert "m1" in out
    assert "21316024" not in out  # full UUID elided
    assert "updated=2022-10-06" in out  # date only, no time/tz tail
    assert "T00:00:00" not in out
    assert "score=0.86" in out  # score to 2 places
    assert "memory=Alice prefers jasmine tea" in out
    assert table == {"21316024-04bf-4b74-8673-841e1824898f": "m1"}


def test_render_alias_off_shows_full_id():
    payload = {"results": [{"id": "abc-123", "memory": "x", "score": 0.5}]}
    out = render_search_results_compact(payload, alias_of=None)
    assert "abc-123" in out


def test_render_is_much_shorter_than_json():
    import json

    results = [
        {
            "id": f"{i:08d}-04bf-4b74-8673-841e1824898f",
            "memory": "Joanna made dairy-free chocolate coconut cupcakes with raspberry frosting",
            "score": 0.85 + i / 1000,
            "updated_at": "2022-09-05T00:00:00+00:00",
        }
        for i in range(20)
    ]
    payload = {"query": "q", "results": results}
    alias_of, _ = _alias_minter()
    compact = render_search_results_compact(payload, alias_of=alias_of)
    raw_json = json.dumps(payload, ensure_ascii=False)
    # Each result loses the UUID (~36 chars), the timestamp tail, and JSON
    # scaffolding — the compact form stays well under the JSON length while
    # keeping explicit field labels for weak/base policies.
    assert len(compact) < 0.65 * len(raw_json)


def test_render_missing_fields_and_empty_do_not_raise():
    alias_of, _ = _alias_minter()
    # no score, no timestamp
    out = render_search_results_compact(
        {"results": [{"id": "x1", "memory": "bare"}]}, alias_of=alias_of
    )
    assert "bare" in out
    # empty results
    assert render_search_results_compact({"query": "q", "results": []}, alias_of=alias_of) == (
        "query: q\n(no results)"
    )
    # malformed payload falls back to str() rather than raising
    assert render_search_results_compact("not a dict", alias_of=alias_of) == "not a dict"


def test_render_prepends_results_header_to_nonempty_results():
    """Non-empty results carry a small header and field-labelled result lines."""
    alias_of, _ = _alias_minter()
    out = render_search_results_compact(
        {"query": "Alice", "results": [{"id": "u1", "memory": "Alice prefers tea", "score": 0.9}]},
        alias_of=alias_of,
    )
    lines = out.splitlines()
    assert lines[0] == "query: Alice"
    assert lines[1] == "results:"
    # the header sits before the (single) result line; it is not a result itself
    assert "m1" in lines[2]
    assert "score=0.90" in lines[2]
    assert "memory=Alice prefers tea" in lines[2]


def test_render_no_results_header_for_empty_or_malformed():
    """Empty results and malformed payloads must NOT get a results header (the exact
    '(no results)' shape and the str() fallback stay intact)."""
    alias_of, _ = _alias_minter()
    assert "results:" not in render_search_results_compact(
        {"query": "q", "results": []}, alias_of=alias_of
    )
    assert "results:" not in render_search_results_compact("not a dict", alias_of=alias_of)


# ------------------------------------------------------------ env round-trip


def _stub_reward(task_info, action):
    answered = [a for a in action if a]
    score = 1.0 if answered else 0.0
    return RewardOutput(reward=score, metadata={}, is_correct=score > 0.5)


def _make_task() -> dict:
    return {
        "conversation_id": "alias_test",
        "conversation": [
            {"role": "system", "content": "[Session 1 date: 2022-10-06]"},
            {"role": "user", "content": "Alice says she prefers jasmine tea.", "session_id": 1, "date": "2022-10-06"},
            {"role": "assistant", "content": "Noted.", "session_id": 1, "date": "2022-10-06"},
        ],
        "qa_pairs": [{"question": "What does Alice prefer?", "answer": ["jasmine tea"], "category": "1"}],
        "data_source": "locomo",
    }


def _tc(name: str, **args) -> dict:
    return {"function": {"name": name, "arguments": args}}


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.reset_all()


def _new_env(**kwargs) -> AgenticMemoryEnv:
    return AgenticMemoryEnv.from_dict(
        {**_make_task(), "tool_map": TOOL_MAP, "reward_fn": _stub_reward, **kwargs}
    )


def _seed(env: AgenticMemoryEnv, contents: list[str]) -> list[str]:
    """Insert memories directly into the backend with a full ISO timestamp.

    Returns the real backend ids in insertion order.
    """
    mem = Mem0Factory.get_or_create(env.run_id)
    ids = []
    for c in contents:
        res = mem.add_raw(content=c, run_id=env.run_id, metadata={"updated_at": "2022-10-06T00:00:00+00:00"})
        ids.append(res["id"])
    return ids


def test_model_sees_alias_then_update_translates_back():
    env = _new_env()
    env.reset()
    _seed(env, ["Alice prefers jasmine tea"])

    # search renders the result with an alias
    obs, _, _, _ = env.step([_tc("memory_search", query="Alice")])
    rendered = obs["tool_outputs"]["0:memory_search"]
    assert "m1" in rendered
    assert "updated=2022-10-06" in rendered
    real_id = env._alias_to_uuid["m1"]

    # update by alias -> env translates m1 back to the real id -> backend hits
    obs2, _, _, _ = env.step([_tc("update_memory", memory_id="m1", content="Alice prefers oolong tea")])
    out2 = obs2["tool_outputs"]["0:update_memory"]
    assert "error" not in out2.lower()
    assert "not found" not in out2.lower()
    assert Mem0Factory.get_or_create(env.run_id).get(real_id)["memory"] == "Alice prefers oolong tea"


def test_delete_by_alias_hits_the_right_memory():
    env = _new_env()
    env.reset()
    ids = _seed(env, ["Alice prefers jasmine tea", "Bob plays chess"])

    # distinct query so the jasmine memory is the top (score=1.0) result -> m1
    obs, _, _, _ = env.step([_tc("memory_search", query="Alice prefers jasmine tea")])
    assert "m1" in obs["tool_outputs"]["0:memory_search"]
    target = env._alias_to_uuid["m1"]

    env.step([_tc("delete_memory", memory_id="m1")])
    remaining = Mem0Factory.get_or_create(env.run_id).get_all(filters={"run_id": env.run_id})["results"]
    remaining_ids = {m["id"] for m in remaining}
    assert target not in remaining_ids
    assert len(remaining_ids) == len(ids) - 1


def test_unknown_alias_passes_through_and_errors():
    env = _new_env()
    env.reset()
    _seed(env, ["Alice prefers jasmine tea"])
    env.step([_tc("memory_search", query="Alice")])  # mints m1 only

    # m999 is alias-shaped but unknown -> passed through untouched -> backend miss
    obs, _, _, _ = env.step([_tc("update_memory", memory_id="m999", content="x")])
    assert "not found" in obs["tool_outputs"]["0:update_memory"].lower()


def test_raw_uuid_passes_through_when_alias_on():
    env = _new_env()
    env.reset()
    real_ids = _seed(env, ["Alice prefers jasmine tea"])
    env.step([_tc("memory_search", query="Alice")])  # observed retrieval gate

    # model returns the raw id (not alias-shaped) -> passthrough -> hits
    obs, _, _, _ = env.step([_tc("update_memory", memory_id=real_ids[0], content="updated raw")])
    assert "not found" not in obs["tool_outputs"]["0:update_memory"].lower()
    assert Mem0Factory.get_or_create(env.run_id).get(real_ids[0])["memory"] == "updated raw"


def test_alias_off_shows_full_id_and_short_circuits_translation():
    env = _new_env(memory_id_alias=False)
    env.reset()
    real_ids = _seed(env, ["Alice prefers jasmine tea"])

    obs, _, _, _ = env.step([_tc("memory_search", query="Alice")])
    rendered = obs["tool_outputs"]["0:memory_search"]
    assert real_ids[0] in rendered  # full id shown
    assert env._alias_to_uuid == {}  # no aliases minted
    # full-id update still works (translation layer is a no-op)
    obs2, _, _, _ = env.step([_tc("update_memory", memory_id=real_ids[0], content="z")])
    assert "not found" not in obs2["tool_outputs"]["0:update_memory"].lower()


def test_cache_keeps_full_id_and_timestamp():
    env = _new_env()
    env.reset()
    _seed(env, ["Alice prefers jasmine tea"])
    env.step([_tc("memory_search", query="Alice")])

    # The evidence cache feeding the external answerer is the RAW dict: full
    # timestamp (with the time/tz tail) preserved, not the date-only render.
    assert env._retrieved_memories, "search should have cached evidence"
    cached = env._retrieved_memories[0]
    assert cached["updated_at"] == "2022-10-06T00:00:00+00:00"
    assert "id" in cached and cached["id"]  # full backend id, not an alias
    assert not cached["id"].startswith("m") or len(cached["id"]) > 4


def test_alias_is_stable_across_repeated_searches():
    env = _new_env()
    env.reset()
    _seed(env, ["Alice prefers jasmine tea"])
    # Two DISTINCT queries that both retrieve the same memory (substring match):
    # identical queries would be short-circuited by the duplicate-search gate, so
    # we vary the query to genuinely exercise alias stability across searches.
    obs1, _, _, _ = env.step([_tc("memory_search", query="Alice")])
    alias_after_first = env._alias_to_uuid.copy()
    assert "m1" in obs1["tool_outputs"]["0:memory_search"]
    obs2, _, _, _ = env.step([_tc("memory_search", query="jasmine tea")])
    # same memory keeps the same alias on a second search (no re-minting)
    assert env._alias_to_uuid == alias_after_first
    assert "m1" in obs2["tool_outputs"]["0:memory_search"]
