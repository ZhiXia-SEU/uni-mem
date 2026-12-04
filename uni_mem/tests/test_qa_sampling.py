"""Tests for dynamic per-(conversation, step) QA sub-sampling (next stack).

Split from ``tests/test_dynamic_qa_sampling.py``: that file stays with the
frozen ``rl4memory`` package because it also exercises
``rl4memory.rl.resample_patch``; those resample_patch cases are NOT duplicated
here. This copy guards the ``uni_mem`` side of the same contracts:

- ``conversation_utils.stable_seed`` reproducibility + ``prepare_locomo._stable_seed``
  re-export equivalence.
- ``MemoryEnv._sample_qa`` seeded by ``task["_rl_resample_key"]``: GRPO sibling
  agreement (same key + same conversation → same subset), cross-key freshness,
  category exclusion, the ``<= qa_sample_size`` full-coverage short-circuit (so
  eval stays unchanged), the no-key fallback to the per-instance rng, and the
  ``_rl_validate`` full-pool override.

All local (no rllm / GPU).
"""
from __future__ import annotations

import pytest

from uni_mem.data.conversation_utils import stable_seed
from uni_mem.data.prepare_locomo import _stable_seed
from uni_mem.environments.agentic_memory_env import AgenticMemoryEnv
from uni_mem.tools.mem0_factory import Mem0Factory


@pytest.fixture(autouse=True)
def _mock_mem0():
    Mem0Factory.use_mock(True)
    yield
    Mem0Factory.use_mock(False)


def _qa_pool(n: int = 120) -> list[dict]:
    # ~1 in 10 is adversarial cat=5 (dropped before sampling).
    return [
        {"question": f"q{i}", "answer": [f"a{i}"], "category": (5 if i % 10 == 0 else 2)}
        for i in range(n)
    ]


def _make_env(
    conv_id: str = "convA",
    *,
    key=None,
    qa_sample_size: int = 50,
    seed: int = 42,
    validate: bool = False,
):
    info = {
        "conversation_id": conv_id,
        "data_source": "locomo",
        "qa_pairs": _qa_pool(),
        "qa_sample_size": qa_sample_size,
        "qa_sample_seed": seed,
        "exclude_categories": [5],
    }
    if key is not None:
        info["_rl_resample_key"] = key
    if validate:
        info["_rl_validate"] = True
    return AgenticMemoryEnv.from_dict(info)


def _subset_questions(env) -> list[str]:
    return [q["question"] for q in env._sample_qa(env._task_qa_pairs())]


# ------------------------------------------------------------------ stable_seed


def test_stable_seed_reproducible():
    assert stable_seed("conv", 3, 42) == stable_seed("conv", 3, 42)
    assert stable_seed("conv", 3, 42) != stable_seed("conv", 4, 42)
    assert stable_seed("conv", 3, 42) != stable_seed("conv2", 3, 42)
    assert stable_seed("conv", 3, 42) != stable_seed("conv", 3, 7)


def test_prepare_locomo_reexports_stable_seed():
    # prepare_locomo._stable_seed IS conversation_utils.stable_seed (same object),
    # so the frozen-expansion path and the env's dynamic path use one hash.
    assert _stable_seed is stable_seed


# --------------------------------------------------------------- _sample_qa


def test_sibling_agreement_same_key_same_subset():
    # Two independent env instances with the same conversation + resample key must
    # draw the identical subset — this is what makes GRPO siblings comparable.
    a = _subset_questions(_make_env(key=7))
    b = _subset_questions(_make_env(key=7))
    assert a == b
    assert len(a) == 50


def test_different_key_reshuffles():
    # A different resample key (= next training step / epoch) draws a fresh subset.
    assert _subset_questions(_make_env(key=7)) != _subset_questions(_make_env(key=8))


def test_different_conversation_different_subset():
    # Same key but different conversation → different seed → (almost surely) a
    # different subset. (Distinct QA text would differ regardless; here the pools
    # are identical so this asserts the conv_id actually enters the seed.)
    assert _subset_questions(_make_env("convA", key=7)) != _subset_questions(
        _make_env("convB", key=7)
    )


def test_cat5_excluded_from_subset():
    env = _make_env(key=1)
    sampled = env._sample_qa(env._task_qa_pairs())
    assert all(int(q["category"]) != 5 for q in sampled)


def test_huge_sample_size_is_full_coverage_and_key_agnostic():
    # Eval sets qa_sample_size=10**9 → the <= short-circuit returns ALL non-cat5
    # QAs in order, regardless of any injected key. Guards eval behavior.
    pool = _qa_pool()
    n_non_adv = sum(1 for q in pool if int(q["category"]) != 5)
    with_key = _subset_questions(_make_env(key=7, qa_sample_size=10**9))
    no_key = _subset_questions(_make_env(qa_sample_size=10**9))
    assert len(with_key) == n_non_adv
    assert with_key == no_key  # key ignored on the full-coverage path


def test_no_key_falls_back_to_instance_rng():
    # Without a resample key (non-RL / no seam) the env uses its per-instance rng:
    # still size-50 and cat5-free, just not cross-instance deterministic.
    env = _make_env()  # no key
    sampled = env._sample_qa(env._task_qa_pairs())
    assert len(sampled) == 50
    assert all(int(q["category"]) != 5 for q in sampled)


# --------------------------------------------------------------- _sample_qa (validation)


def test_validate_returns_full_pool():
    # A validation row (_rl_validate) must evaluate on the FULL post-cat-filter
    # pool regardless of qa_sample_size — never a 50-QA sub-sample.
    pool = _qa_pool()
    n_non_adv = sum(1 for q in pool if int(q["category"]) != 5)
    env = _make_env(validate=True, qa_sample_size=50)
    sampled = env._sample_qa(env._task_qa_pairs())
    assert len(sampled) == n_non_adv
    assert all(int(q["category"]) != 5 for q in sampled)


def test_validate_ignores_resample_key_and_is_stable():
    # Validation coverage must not move with the step key: two different keys
    # (= two validation rounds at different global_steps) yield the identical
    # full pool, so the val curve is comparable across checkpoints.
    a = _subset_questions(_make_env(key=7, validate=True))
    b = _subset_questions(_make_env(key=999, validate=True))
    assert a == b
    assert len(a) == sum(1 for q in _qa_pool() if int(q["category"]) != 5)


def test_validate_overrides_training_subsample():
    # Same conversation + key: training sub-samples to 50, validation takes all.
    train = _subset_questions(_make_env(key=7))
    val = _subset_questions(_make_env(key=7, validate=True))
    assert len(train) == 50
    assert len(val) > len(train)


# ---------------------------------------------- _sample_qa (validation QA cap)


def _make_capped_env(cap: int, *, conv_id: str = "convA", key=None, seed: int = 42):
    info = {
        "conversation_id": conv_id,
        "data_source": "locomo",
        "qa_pairs": _qa_pool(),
        "qa_sample_size": 50,
        "qa_sample_seed": seed,
        "val_qa_sample_size": cap,
        "exclude_categories": [5],
        "_rl_validate": True,
    }
    if key is not None:
        info["_rl_resample_key"] = key
    return AgenticMemoryEnv.from_dict(info)


def test_val_qa_cap_default_off_keeps_full_pool():
    # cap=0 (the default) must be byte-identical to the historical full-pool
    # protocol — flipping nothing changes nothing.
    n_non_adv = sum(1 for q in _qa_pool() if int(q["category"]) != 5)
    env = _make_capped_env(0)
    assert len(env._sample_qa(env._task_qa_pairs())) == n_non_adv


def test_val_qa_cap_draws_fixed_subset():
    # cap>0: seeded subset of exactly `cap`, cat5-free, identical across env
    # instances AND across resample keys (val rounds) — the fixed-draw property
    # that made full coverage comparable is preserved by the pinned key=-1.
    a = _make_capped_env(30, key=7)
    b = _make_capped_env(30, key=999)
    qa_a = a._sample_qa(a._task_qa_pairs())
    qa_b = b._sample_qa(b._task_qa_pairs())
    assert len(qa_a) == 30
    assert [q["question"] for q in qa_a] == [q["question"] for q in qa_b]
    assert all(int(q["category"]) != 5 for q in qa_a)


def test_val_qa_cap_varies_by_conversation():
    # conv_id enters the seed: different conversations draw different subsets.
    a = _make_capped_env(30, conv_id="convA")
    b = _make_capped_env(30, conv_id="convB")
    assert [q["question"] for q in a._sample_qa(a._task_qa_pairs())] != [
        q["question"] for q in b._sample_qa(b._task_qa_pairs())
    ]


def test_val_qa_cap_at_or_above_pool_is_full_pool():
    # cap >= pool size short-circuits to the full pool in dataset order.
    n_non_adv = sum(1 for q in _qa_pool() if int(q["category"]) != 5)
    env = _make_capped_env(n_non_adv + 10)
    full = _make_capped_env(0)
    assert env._sample_qa(env._task_qa_pairs()) == full._sample_qa(full._task_qa_pairs())


def test_val_qa_cap_does_not_touch_training_rows():
    # Training rows (no _rl_validate) keep the step-keyed 50-QA draw even when
    # the cap is set — the knob is validation-only.
    info = {
        "conversation_id": "convA",
        "data_source": "locomo",
        "qa_pairs": _qa_pool(),
        "qa_sample_size": 50,
        "qa_sample_seed": 42,
        "val_qa_sample_size": 30,
        "exclude_categories": [5],
        "_rl_resample_key": 7,
    }
    env = AgenticMemoryEnv.from_dict(info)
    assert len(env._sample_qa(env._task_qa_pairs())) == 50
