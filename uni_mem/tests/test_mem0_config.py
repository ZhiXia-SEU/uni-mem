"""Guards for ``uni_mem.utils.mem0_config`` (configure_mem0 / overrides).

拆迁来源：``tests/test_train_rl.py``（约 529-757 行）里只测 mem0_config 模块的
12 个用例。那个文件整体留守冻结旧包（它还测 ``rl4memory.rl.train_memory_agent``
旧 RL 入口），而机制层已迁入 uni_mem——这里把 mem0_config 相关用例
逐字节复刻一份指向 ``uni_mem.utils.mem0_config`` / ``uni_mem.tools.mem0_factory``，
让现役栈的 configure_mem0 / _apply_overrides / _coerce / overrides_from_args
不再零测试。除 import 前缀（rl4memory → uni_mem）与内联进来的
``_write_baseline_yaml`` helper / ``_reset_mem0_factory`` autouse fixture 外，
测试逻辑与原件保持一致。

守护对象：
  * ``configure_mem0``：yaml 加载 → 非 mapping 拒绝 → overrides 深合并 →
    EMBEDDING_* env 注入 → ``Mem0Factory.configure``
  * ``_apply_overrides``：dotted-key 深合并、缺失中间键自动创建、
    与非 dict 节点冲突时 fail loudly
  * ``_coerce``：CLI 字符串 → int/float/bool 原生类型
  * ``overrides_from_args``：shortcut flags（embedder / memllm）+ 通用
    --mem0-override 汇聚成一个 dotted-key dict，collection name 自动派生
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from uni_mem.tools.mem0_factory import Mem0Factory


@pytest.fixture(autouse=True)
def _reset_mem0_factory():
    yield
    Mem0Factory.reset_all()


def test_standalone_eval_guard_allows_unset_zero_and_negative(monkeypatch):
    from uni_mem.utils.mem0_config import reject_shared_mem0_pool_in_standalone_eval

    for value in (None, "", "0", "-1"):
        if value is None:
            monkeypatch.delenv("RL4MEM_MEM0_RAY_ACTORS", raising=False)
        else:
            monkeypatch.setenv("RL4MEM_MEM0_RAY_ACTORS", value)
        reject_shared_mem0_pool_in_standalone_eval("test.eval")


@pytest.mark.parametrize("value", ["1", "16"])
def test_standalone_eval_guard_rejects_training_pool(value, monkeypatch):
    from uni_mem.utils.mem0_config import reject_shared_mem0_pool_in_standalone_eval

    monkeypatch.setenv("RL4MEM_MEM0_RAY_ACTORS", value)
    with pytest.raises(RuntimeError, match="Set RL4MEM_MEM0_RAY_ACTORS=0"):
        reject_shared_mem0_pool_in_standalone_eval("test.eval")


def test_standalone_eval_guard_rejects_non_integer(monkeypatch):
    from uni_mem.utils.mem0_config import reject_shared_mem0_pool_in_standalone_eval

    monkeypatch.setenv("RL4MEM_MEM0_RAY_ACTORS", "many")
    with pytest.raises(RuntimeError, match="must be an integer"):
        reject_shared_mem0_pool_in_standalone_eval("test.eval")


@pytest.mark.parametrize(
    ("module_name", "entrypoint"),
    [
        ("uni_mem.eval.run_eval", "uni_mem.eval.run_eval"),
        ("uni_mem.eval.run_eval_api", "uni_mem.eval.run_eval_api"),
        ("uni_mem.eval.run_mem0_baseline", "uni_mem.eval.run_mem0_baseline"),
    ],
)
def test_standalone_eval_entrypoints_fail_before_setup(module_name, entrypoint, monkeypatch):
    import importlib

    monkeypatch.setenv("RL4MEM_MEM0_RAY_ACTORS", "16")
    module = importlib.import_module(module_name)
    with pytest.raises(RuntimeError, match=entrypoint):
        module.main(["--use-mock-mem0", "--max-tasks", "1"])


def test_configure_mem0_yaml_path(tmp_path, monkeypatch):
    """The extracted helper must accept a yaml path and forward to Mem0Factory.configure."""
    from uni_mem.utils.mem0_config import configure_mem0

    monkeypatch.setenv("EMBEDDING_API_KEY", "x")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://relay/v1")
    cfg_path = tmp_path / "mem0.yaml"
    cfg_path.write_text(
        "embedder:\n  provider: openai\n  config:\n    model: qwen3-embedding-0.6b\n",
        encoding="utf-8",
    )
    configure_mem0(use_mock=False, config_yaml_path=str(cfg_path))

    assert Mem0Factory._use_mock is False
    assert Mem0Factory._config is not None
    assert Mem0Factory._config["embedder"]["provider"] == "openai"


def test_configure_mem0_rejects_non_mapping(tmp_path):
    """Non-dict yaml content should raise — caught early before training spins up."""
    from uni_mem.utils.mem0_config import configure_mem0

    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text("- just\n- a\n- list\n", encoding="utf-8")

    with pytest.raises(ValueError, match="not a YAML mapping"):
        configure_mem0(use_mock=False, config_yaml_path=str(cfg_path))


# ---------------------------------------------------------- runtime overrides


def _write_baseline_yaml(path):
    path.write_text(
        "embedder:\n"
        "  provider: openai\n"
        "  config:\n"
        "    model: text-embedding-3-small\n"
        "vector_store:\n"
        "  provider: qdrant\n"
        "  config:\n"
        "    collection_name: baseline\n"
        "    embedding_model_dims: 1536\n",
        encoding="utf-8",
    )


def test_apply_overrides_deep_merge(tmp_path, monkeypatch):
    """Dotted-key overrides deep-merge into the loaded yaml without touching the file."""
    from uni_mem.utils.mem0_config import configure_mem0

    monkeypatch.setenv("EMBEDDING_API_KEY", "x")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://relay/v1")
    cfg_path = tmp_path / "mem0.yaml"
    _write_baseline_yaml(cfg_path)

    configure_mem0(
        use_mock=False,
        config_yaml_path=str(cfg_path),
        overrides={
            "embedder.config.model": "text-embedding-3-large",
            "vector_store.config.embedding_model_dims": 3072,
            "vector_store.config.collection_name": "sweep_run_42",
        },
    )
    assert Mem0Factory._config["embedder"]["config"]["model"] == "text-embedding-3-large"
    assert Mem0Factory._config["vector_store"]["config"]["embedding_model_dims"] == 3072
    assert Mem0Factory._config["vector_store"]["config"]["collection_name"] == "sweep_run_42"


def test_apply_overrides_creates_missing_intermediate_keys(tmp_path, monkeypatch):
    """Overriding a path whose parent doesn't exist in the yaml should create it."""
    from uni_mem.utils.mem0_config import configure_mem0

    monkeypatch.setenv("EMBEDDING_API_KEY", "x")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://relay/v1")
    cfg_path = tmp_path / "mem0.yaml"
    _write_baseline_yaml(cfg_path)

    configure_mem0(
        use_mock=False,
        config_yaml_path=str(cfg_path),
        overrides={"llm.config.model": "gpt-4o-mini"},
    )
    assert Mem0Factory._config["llm"]["config"]["model"] == "gpt-4o-mini"


def test_apply_overrides_rejects_conflict_with_non_dict(tmp_path, monkeypatch):
    """A dotted path that tries to descend through a non-dict node should raise."""
    from uni_mem.utils.mem0_config import configure_mem0

    monkeypatch.setenv("EMBEDDING_API_KEY", "x")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://relay/v1")
    cfg_path = tmp_path / "mem0.yaml"
    _write_baseline_yaml(cfg_path)

    with pytest.raises(ValueError, match="conflicts with existing non-dict"):
        configure_mem0(
            use_mock=False,
            config_yaml_path=str(cfg_path),
            # embedder.config.model is already a string — can't descend into it
            overrides={"embedder.config.model.variant": "foo"},
        )


def test_coerce_casts_strings_to_native_types(tmp_path, monkeypatch):
    """String-looking numerics arriving from CLI --mem0-override should land typed."""
    from uni_mem.utils.mem0_config import configure_mem0

    monkeypatch.setenv("EMBEDDING_API_KEY", "x")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://relay/v1")
    cfg_path = tmp_path / "mem0.yaml"
    _write_baseline_yaml(cfg_path)

    configure_mem0(
        use_mock=False,
        config_yaml_path=str(cfg_path),
        overrides={
            "vector_store.config.embedding_model_dims": "1024",
            "llm.config.temperature": "0.7",
            "llm.config.streaming": "false",
        },
    )
    assert Mem0Factory._config["vector_store"]["config"]["embedding_model_dims"] == 1024
    assert Mem0Factory._config["llm"]["config"]["temperature"] == 0.7
    assert Mem0Factory._config["llm"]["config"]["streaming"] is False


def test_overrides_from_args_shortcuts_and_generic():
    """Shortcut flags + --mem0-override compose into one overrides dict."""
    from uni_mem.utils.mem0_config import overrides_from_args

    args = SimpleNamespace(
        embedder_model="qwen3-embedding-0.6b",
        embedder_dims=1024,
        collection_name=None,  # auto-derive from embedder
        mem0_override=["llm.config.temperature=0.3"],
    )
    out = overrides_from_args(args)
    assert out["embedder.config.model"] == "qwen3-embedding-0.6b"
    assert out["vector_store.config.embedding_model_dims"] == 1024
    # Auto-derived collection name contains the embedder model.
    assert "qwen3-embedding-0.6b" in out["vector_store.config.collection_name"]
    assert out["llm.config.temperature"] == "0.3"  # coercion happens later


def test_overrides_from_args_explicit_collection_wins_over_auto_derive():
    from uni_mem.utils.mem0_config import overrides_from_args

    args = SimpleNamespace(
        embedder_model="text-embedding-3-large",
        embedder_dims=3072,
        collection_name="my_sweep",
        mem0_override=[],
    )
    out = overrides_from_args(args)
    assert out["vector_store.config.collection_name"] == "my_sweep"


def test_overrides_from_args_rejects_malformed_generic():
    from uni_mem.utils.mem0_config import overrides_from_args

    args = SimpleNamespace(
        embedder_model=None, embedder_dims=None, collection_name=None,
        mem0_override=["no_equals_sign"],
    )
    with pytest.raises(ValueError, match="KEY=VALUE"):
        overrides_from_args(args)


def test_overrides_from_args_memllm_shortcuts():
    """--memllm-* CLI flags route to llm.config.{model,openai_base_url,api_key}."""
    from uni_mem.utils.mem0_config import overrides_from_args

    args = SimpleNamespace(
        embedder_model=None, embedder_dims=None, collection_name=None,
        memllm_model="qwen3-8b",
        memllm_base_url="http://localhost:8000/v1",
        memllm_api_key="dummy",
        mem0_override=[],
    )
    out = overrides_from_args(args)
    assert out["llm.config.model"] == "qwen3-8b"
    # Field name must be `openai_base_url`, not `base_url` — mem0 OpenAIConfig only
    # reads the prefixed form (see mem0/llms/openai.py).
    assert out["llm.config.openai_base_url"] == "http://localhost:8000/v1"
    assert out["llm.config.api_key"] == "dummy"


def test_overrides_from_args_memllm_partial():
    """A subset of --memllm-* flags only emits entries for the flags that were set."""
    from uni_mem.utils.mem0_config import overrides_from_args

    args = SimpleNamespace(
        embedder_model=None, embedder_dims=None, collection_name=None,
        memllm_model=None,
        memllm_base_url="http://localhost:8000/v1",
        memllm_api_key=None,
        mem0_override=[],
    )
    out = overrides_from_args(args)
    assert out == {"llm.config.openai_base_url": "http://localhost:8000/v1"}


def test_configure_mem0_memllm_overrides_deep_merge(tmp_path, monkeypatch):
    """End-to-end: --memllm-* values land inside Mem0Factory._config.llm.config."""
    from uni_mem.utils.mem0_config import configure_mem0, overrides_from_args

    monkeypatch.setenv("EMBEDDING_API_KEY", "x")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://relay/v1")
    cfg_path = tmp_path / "mem0.yaml"
    _write_baseline_yaml(cfg_path)

    args = SimpleNamespace(
        embedder_model=None, embedder_dims=None, collection_name=None,
        memllm_model="qwen3-8b",
        memllm_base_url="http://localhost:8000/v1",
        memllm_api_key="dummy",
        mem0_override=[],
    )
    configure_mem0(
        use_mock=False,
        config_yaml_path=str(cfg_path),
        overrides=overrides_from_args(args),
    )
    llm_cfg = Mem0Factory._config["llm"]["config"]
    assert llm_cfg["model"] == "qwen3-8b"
    assert llm_cfg["openai_base_url"] == "http://localhost:8000/v1"
    assert llm_cfg["api_key"] == "dummy"
