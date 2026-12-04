"""generate_sft_data's mem0 overrides, startup preflight and rollout progress.

Three behaviours, each of which was silently absent before:

1. **mem0 overrides reach the yaml.** This was the ONE mem0 entry point that never
   wired ``add_mem0_override_args`` / ``overrides_from_args``, so it was pinned to
   whatever configs/mem0.yaml literally said while every eval entry point and the
   RL launcher overrode the embedder. The embedder is not part of ``spec_hash``, so
   the resulting SFT-vs-RL divergence was undetectable by the manifest check.
2. **Preflight probes only the services the run reaches.** In particular
   ``--teacher mock`` must not require credentials — the local smoke tests run it
   with none.
3. **Progress is armed.** The envs already call ``progress.task_*``; the tracker is
   a disabled-by-default singleton, so those calls were no-ops on this path.
"""
from __future__ import annotations

import argparse

import pytest

from uni_mem.sft import generate_sft_data
from uni_mem.utils import preflight, progress


def _args(**over) -> argparse.Namespace:
    """A parsed CLI with the minimum the planners read, overridable per test."""
    base = dict(
        teacher="openai",
        teacher_model="glm-5.2",
        teacher_api_key="sk-teacher",
        teacher_base_url="https://relay.example/v1",
        external_answerer=True,
        answerer_model="gpt-4o",
        answerer_api_key="sk-answerer",
        answerer_base_url="https://relay.example/v1",
        preflight_timeout=20.0,
    )
    base.update(over)
    return argparse.Namespace(**base)


def _mem0_cfg(model="qwen3-embedding", dims=2560, collection="rl4mem_d2560_sft") -> dict:
    return {
        "embedder": {
            "provider": "openai",
            "config": {
                "model": model,
                "api_key": "sk-embed",
                "openai_base_url": "http://localhost:8001/v1",
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": collection,
                "host": "localhost",
                "port": 6333,
                "embedding_model_dims": dims,
            },
        },
        "llm": {"provider": "openai", "config": {"model": "gpt-4.1-mini"}},
    }


def _by_name(checks) -> dict:
    return {c.name: c for c in checks}


# ------------------------------------------------------------------ (1) overrides


def test_parser_exposes_the_shared_mem0_override_flags():
    """Same spelling as run_eval / run_mem0_baseline — not a bespoke --embedding-model."""
    args = generate_sft_data.parse_args([
        "--embedder-model", "qwen3-embedding",
        "--embedder-dims", "2560",
        "--collection-name", "rl4mem_d2560_sft",
        "--mem0-override", "llm.config.temperature=0.2",
    ])
    assert args.embedder_model == "qwen3-embedding"
    assert args.embedder_dims == 2560
    assert args.collection_name == "rl4mem_d2560_sft"
    assert args.mem0_override == ["llm.config.temperature=0.2"]


def test_configure_mem0_threads_overrides_into_the_yaml(monkeypatch):
    """The regression that made the run chase the yaml's fallback embedder."""
    seen = {}

    def _fake_configure_mem0(**kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(generate_sft_data, "configure_mem0", _fake_configure_mem0)
    args = generate_sft_data.parse_args([
        "--embedder-model", "qwen3-embedding",
        "--embedder-dims", "2560",
        "--collection-name", "rl4mem_d2560_sft",
    ])
    generate_sft_data._configure_mem0(args)

    assert seen["overrides"] == {
        "embedder.config.model": "qwen3-embedding",
        "vector_store.config.embedding_model_dims": 2560,
        "vector_store.config.collection_name": "rl4mem_d2560_sft",
    }


def test_no_override_flags_leaves_the_yaml_untouched(monkeypatch):
    """An invocation without the new flags must behave exactly as before."""
    seen = {}
    monkeypatch.setattr(generate_sft_data, "configure_mem0", lambda **kw: seen.update(kw))
    generate_sft_data._configure_mem0(generate_sft_data.parse_args([]))
    assert seen["overrides"] == {}


# ------------------------------------------------------------------ (2) preflight


def test_plan_probes_teacher_answerer_embedder_and_qdrant():
    checks = _by_name(generate_sft_data._plan_sft_checks(_args(), _mem0_cfg()))
    assert set(checks) == {"teacher", "answerer", "embedder", "qdrant"}
    assert checks["teacher"].params["model"] == "glm-5.2"
    assert checks["embedder"].params["model"] == "qwen3-embedding"
    # The dim assertion is the whole point of the embedder probe: qdrant pins dims
    # per collection, so a mismatch would otherwise fail on the first memory write.
    assert checks["embedder"].params["expect_dims"] == 2560
    assert checks["qdrant"].params == {
        "base_url": "http://localhost:6333",
        "collection": "rl4mem_d2560_sft",
        "expect_dims": 2560,
    }


def test_answerer_probe_deduped_when_it_shares_the_teacher_target():
    args = _args(answerer_model="glm-5.2", answerer_api_key="sk-teacher")
    names = [c.name for c in generate_sft_data._plan_sft_checks(args, None)]
    assert names == ["teacher"]


def test_mock_teacher_needs_no_credentials():
    """--teacher mock is the scripted smoke switch; the local tests pass no keys."""
    args = _args(teacher="mock", teacher_api_key=None, teacher_base_url=None,
                 answerer_api_key=None, answerer_base_url=None)
    assert generate_sft_data._plan_sft_checks(args, None) == []


def test_mock_teacher_still_probes_a_real_mem0():
    """Smoke-testing real qdrant/embedder wiring with a mock teacher is legitimate."""
    args = _args(teacher="mock", teacher_api_key=None, answerer_api_key=None)
    names = [c.name for c in generate_sft_data._plan_sft_checks(args, _mem0_cfg())]
    assert names == ["embedder", "qdrant"]


def test_anthropic_teacher_is_not_probed_with_the_openai_stack():
    """check_chat_endpoint speaks the OpenAI SDK — a probe on the wrong stack would
    report a failure the real run never hits."""
    args = _args(teacher="anthropic", external_answerer=False)
    assert generate_sft_data._plan_sft_checks(args, None) == []


def test_mock_mem0_skips_the_backend_probes():
    names = [c.name for c in generate_sft_data._plan_sft_checks(_args(), None)]
    assert names == ["teacher", "answerer"]


def test_file_backed_qdrant_skips_the_http_probe():
    cfg = _mem0_cfg()
    cfg["vector_store"]["config"] = {"path": "/tmp/qdrant_local", "embedding_model_dims": 1024}
    names = [c.name for c in generate_sft_data._plan_sft_checks(_args(), cfg)]
    assert "qdrant" not in names
    assert "embedder" in names


def test_preflight_returns_false_when_a_probe_fails(monkeypatch, caplog):
    monkeypatch.setattr(
        generate_sft_data.Mem0Factory, "current_config", classmethod(lambda cls: None)
    )
    monkeypatch.setattr(
        preflight, "execute_checks",
        lambda planned, timeout=20.0: [
            preflight.CheckResult("teacher", True, "ok"),
            preflight.CheckResult("answerer", False, "boom"),
        ],
    )
    with caplog.at_level("INFO"):
        assert generate_sft_data._sft_preflight(_args()) is False
    assert "FAIL" in caplog.text


def test_resolved_config_is_logged_and_the_key_is_masked(caplog):
    with caplog.at_level("INFO"):
        generate_sft_data._log_resolved_services(_args(), _mem0_cfg())
    text = caplog.text
    assert "qwen3-embedding" in text
    assert "rl4mem_d2560_sft" in text
    assert "dims=2560" in text
    assert "glm-5.2" in text
    assert "sk-teacher" not in text  # masked


def test_plan_mem0_checks_matches_what_run_eval_plans():
    """The extraction must be behaviour-preserving: eval and SFT probe the memory
    backend with byte-identical params, otherwise the two can drift apart again."""
    eval_args = argparse.Namespace(
        vllm_base_url="http://localhost:8000/v1", judge="none", external_answerer=False,
        mem0_aligned_pass=False,
    )
    cfg = _mem0_cfg()
    eval_mem0 = [c for c in preflight.plan_run_eval_checks(eval_args, cfg)
                 if c.name in ("embedder", "qdrant")]
    sft_mem0 = [c for c in generate_sft_data._plan_sft_checks(_args(), cfg)
                if c.name in ("embedder", "qdrant")]
    assert [(c.name, c.kind, c.params) for c in eval_mem0] == \
           [(c.name, c.kind, c.params) for c in sft_mem0]


# ------------------------------------------------------------------ (3) progress


@pytest.fixture(autouse=True)
def _reset_progress():
    yield
    progress.reset()


def test_progress_tracker_is_armable_for_episode_counts():
    progress.enable(80)
    progress.task_started("ep_a", 55, "conv-26")
    progress.task_progress("ep_a", 31)
    snap = progress.snapshot()
    assert snap["total_tasks"] == 80
    assert snap["running_tasks"][0] == {
        "conv": "conv-26", "done": 31, "total": 55,
        "elapsed": snap["running_tasks"][0]["elapsed"],
    }
    assert "conv=conv-26  events 31/55" in progress.format_block()


def test_fmt_duration_is_the_public_alias():
    assert progress.fmt_duration(301) == "05:01"
    assert progress.fmt_duration(3661) == "1:01:01"
