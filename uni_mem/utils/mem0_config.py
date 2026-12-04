"""Provider-agnostic Mem0 setup helper.

Originally lived as ``_configure_mem0`` inside ``rl4memory/sft/generate_sft_data.py``.
Hoisted out so SFT (argparse) and RL (Hydra DictConfig) entries can share a single
loader. The function mutates the global ``Mem0Factory`` class state (intended).

Three modes:
  * ``use_mock=True``                 → in-memory MockMemory (no mem0ai/Qdrant).
  * ``config_yaml_path=...``          → YAML mapping handed to ``Mem0Factory.configure``.
  * neither (both falsy)              → mock fallback (matches SFT smoke behavior).

Runtime overrides:
  Pass ``overrides={"embedder.config.model": "text-embedding-3-large", ...}``
  to patch the loaded YAML before it's handed to the factory. Keys use dotted
  paths and are deep-merged, so a sweep can vary the embedder without ever
  touching the yaml file. See ``_apply_overrides``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from ..tools.mem0_factory import Mem0Factory


def reject_shared_mem0_pool_in_standalone_eval(entrypoint: str) -> None:
    """Fail before rollout when a standalone eval inherits the training pool flag.

    ``RL4MEM_MEM0_RAY_ACTORS`` is serviced by the training launcher, which creates
    named Ray actors and injects a descriptor into every rollout environment.
    Standalone eval entrypoints do neither.  Letting them continue would turn the
    eventual factory error into a tool error and could produce plausible-looking
    but invalid scores with no working memory backend.
    """
    raw_value = os.environ.get("RL4MEM_MEM0_RAY_ACTORS", "0").strip() or "0"
    try:
        actor_count = int(raw_value)
    except ValueError as exc:
        raise RuntimeError(
            f"{entrypoint}: RL4MEM_MEM0_RAY_ACTORS must be an integer, got {raw_value!r}. "
            "Set RL4MEM_MEM0_RAY_ACTORS=0 for standalone evaluation."
        ) from exc
    if actor_count > 0:
        raise RuntimeError(
            f"{entrypoint}: RL4MEM_MEM0_RAY_ACTORS={actor_count} requests the "
            "training launcher's shared Mem0 Ray pool, but standalone evaluation "
            "has no driver-created service descriptor. Set RL4MEM_MEM0_RAY_ACTORS=0 "
            "for standalone evaluation."
        )


def configure_mem0(
    *,
    use_mock: bool = False,
    config_yaml_path: str | os.PathLike[str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> None:
    """Set up ``Mem0Factory`` for the current process.

    Must be called once per process (factory state is class-level). Safe to call
    again — ``use_mock`` resets cached instances.

    ``overrides`` lets callers (CLI sweeps, tests) patch individual fields of
    the loaded yaml using dotted keys: ``{"embedder.config.model": "text-embedding-3-large",
    "vector_store.config.embedding_model_dims": 3072}``. Values are cast from
    strings when they look numeric (see ``_coerce``); pass native types from
    Python call sites to skip casting.
    """
    if use_mock or config_yaml_path is None:
        Mem0Factory.use_mock(True)
        return

    import yaml  # type: ignore  # lazy: only required on real-Mem0 path

    cfg = yaml.safe_load(Path(config_yaml_path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"mem0 config at {config_yaml_path} is not a YAML mapping")
    if overrides:
        _apply_overrides(cfg, overrides)
    _inject_embedder_env(cfg)
    _apply_config(cfg)


def _apply_overrides(cfg: dict[str, Any], overrides: Mapping[str, Any]) -> None:
    """Deep-merge dotted-key overrides into ``cfg``.

    Intermediate mappings are created on demand. Hitting a non-dict at an
    intermediate segment is an error — signals a typo or a genuine schema
    conflict that should fail loudly rather than silently clobber.
    """
    for dotted, value in overrides.items():
        keys = dotted.split(".")
        if not keys or any(not k for k in keys):
            raise ValueError(f"invalid override key: {dotted!r}")
        node = cfg
        for k in keys[:-1]:
            nxt = node.get(k)
            if nxt is None:
                nxt = {}
                node[k] = nxt
            elif not isinstance(nxt, dict):
                raise ValueError(
                    f"override {dotted!r} conflicts with existing non-dict at {k!r}"
                )
            node = nxt
        node[keys[-1]] = _coerce(value)


def _coerce(v: Any) -> Any:
    """Cast string-looking numerics so ``--mem0-override foo=1536`` arrives as int.

    Non-string inputs pass through unchanged — callers from Python can pass
    native types directly and skip this.
    """
    if not isinstance(v, str):
        return v
    low = v.strip().lower()
    if low in {"true", "false"}:
        return low == "true"
    if low in {"null", "none", "~"}:
        return None
    try:
        return int(low)
    except ValueError:
        pass
    try:
        return float(low)
    except ValueError:
        pass
    return v


def _inject_embedder_env(cfg: dict[str, Any]) -> None:
    """Inject EMBEDDING_API_KEY / EMBEDDING_BASE_URL into the mem0 embedder config.

    Only fires when the embedder uses an OpenAI-compatible provider. Values
    explicitly set in the YAML take precedence over env. Raises if the env
    vars are missing — we do NOT fall back to OPENAI_* to avoid accidentally
    routing embedding traffic to the chat relay.
    """
    embedder = cfg.get("embedder")
    if not isinstance(embedder, dict):
        return
    if embedder.get("provider", "") != "openai":
        return
    api_key = os.environ.get("EMBEDDING_API_KEY")
    base_url = os.environ.get("EMBEDDING_BASE_URL")
    if not api_key or not base_url:
        raise RuntimeError(
            "EMBEDDING_API_KEY and EMBEDDING_BASE_URL must be set in .env "
            "when the mem0 embedder uses an OpenAI-compatible provider. "
            "These are intentionally NOT inherited from OPENAI_* to avoid "
            "accidental cross-relay misuse."
        )
    econf = embedder.setdefault("config", {})
    if not isinstance(econf, dict):
        raise ValueError("embedder.config in mem0 YAML must be a mapping")
    econf.setdefault("api_key", api_key)
    econf.setdefault("openai_base_url", base_url)


def _apply_config(cfg: dict[str, Any]) -> None:
    """Indirection point for tests; production calls just delegate to the factory."""
    Mem0Factory.configure(cfg)


# ------------------------------------------------------------ CLI helpers


def add_mem0_override_args(parser: Any) -> None:
    """Attach shortcut flags + a generic --mem0-override to an argparse parser.

    Shared across run_eval / run_mem0_baseline so every mem0 entry point
    exposes the same sweep knobs. Use ``overrides_from_args`` to collect
    them back into the dotted-key dict ``configure_mem0`` expects.
    """
    parser.add_argument("--embedder-model", default=None,
                        help="Shortcut for --mem0-override embedder.config.model=...")
    parser.add_argument("--embedder-dims", type=int, default=None,
                        help="Shortcut for --mem0-override "
                             "vector_store.config.embedding_model_dims=... . MUST match "
                             "the embedder model's native dim (3-small=1536, 3-large=3072, "
                             "qwen3-embedding-0.6b=1024).")
    parser.add_argument("--collection-name", default=None,
                        help="Shortcut for --mem0-override vector_store.config.collection_name=... "
                             "Defaults to '<yaml value>__<embedder-model>' when --embedder-model "
                             "is passed, to avoid qdrant dim-mismatch across sweep runs.")
    # Memory-LLM shortcuts: mem0 内部 fact-extraction / update-memory 调用的 LLM。
    # 这三个字段对应 mem0ai OpenAIConfig 里的 model / openai_base_url / api_key
    # (见 mem0/llms/openai.py)，CLI 给的值优先于 yaml 默认，再优先于 OPENAI_*
    # 环境变量。answerer / judge 走独立的 OPENAI_* 通道，不受这里影响。
    parser.add_argument("--memllm-model", default=None,
                        help="Shortcut for --mem0-override llm.config.model=... . "
                             "切换 mem0 fact-extraction / update-memory 用的 LLM。")
    parser.add_argument("--memllm-base-url", default=None,
                        help="Shortcut for --mem0-override llm.config.openai_base_url=... "
                             "(e.g. http://localhost:8000/v1 for local vLLM). "
                             "未设时 fallback 到 $OPENAI_BASE_URL（与 answerer/judge 共用）。")
    parser.add_argument("--memllm-api-key", default=None,
                        help="Shortcut for --mem0-override llm.config.api_key=... . "
                             "vLLM 不校验时填 'dummy' 即可；未设时 fallback 到 $OPENAI_API_KEY。")
    parser.add_argument("--mem0-override", action="append", default=[],
                        metavar="KEY=VALUE",
                        help="Generic escape hatch: dotted path into the mem0 yaml. "
                             "Repeatable. Example: --mem0-override llm.config.temperature=0.2")


def overrides_from_args(args: Any) -> dict[str, Any]:
    """Collect shortcut flags + --mem0-override into a single dotted-key dict.

    Precedence: generic --mem0-override entries are applied AFTER the shortcut
    flags, so a user can override a shortcut from the same invocation if they
    need to (e.g. shortcut sets dims, generic override tweaks a sub-field).
    """
    out: dict[str, Any] = {}
    if getattr(args, "embedder_model", None) is not None:
        out["embedder.config.model"] = args.embedder_model
    if getattr(args, "embedder_dims", None) is not None:
        out["vector_store.config.embedding_model_dims"] = args.embedder_dims

    # Auto-derive a per-embedder collection name to avoid qdrant's dim pinning
    # biting you when swept — only when the user didn't name one explicitly.
    if getattr(args, "collection_name", None) is not None:
        out["vector_store.config.collection_name"] = args.collection_name
    elif getattr(args, "embedder_model", None) is not None:
        # Slashes etc would break qdrant collection names; keep it simple.
        safe = args.embedder_model.replace("/", "_").replace(":", "_")
        out["vector_store.config.collection_name"] = f"rl4memory_baseline__{safe}"

    if getattr(args, "memllm_model", None) is not None:
        out["llm.config.model"] = args.memllm_model
    if getattr(args, "memllm_base_url", None) is not None:
        out["llm.config.openai_base_url"] = args.memllm_base_url
    if getattr(args, "memllm_api_key", None) is not None:
        out["llm.config.api_key"] = args.memllm_api_key

    for item in getattr(args, "mem0_override", []) or []:
        if "=" not in item:
            raise ValueError(f"--mem0-override must be KEY=VALUE, got {item!r}")
        k, _, v = item.partition("=")
        out[k.strip()] = v
    return out
