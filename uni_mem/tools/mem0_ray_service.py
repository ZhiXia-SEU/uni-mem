"""Driver-side lifecycle for the shared training Mem0 Ray actor pool."""
from __future__ import annotations

import os
from typing import Any


def start_training_mem0_service(workflow_args: dict[str, Any]) -> dict[str, Any] | None:
    """Create one warmed pool and inject its descriptor into workflow env args.

    Called only by the training driver after ``ray.init`` and before it creates
    the TaskRunner.  Workers receive a plain descriptor and attach lazily.
    """
    n_workers = int(os.environ.get("RL4MEM_MEM0_RAY_ACTORS", "0"))
    if n_workers <= 0:
        return None
    env_args = workflow_args.setdefault("env_args", {})
    mem0_cfg = env_args.get("mem0_config") or {}
    if mem0_cfg.get("use_mock"):
        raise RuntimeError("RL4MEM_MEM0_RAY_ACTORS is incompatible with use_mock=True")
    yaml_path = mem0_cfg.get("yaml_path") or mem0_cfg.get("config_path")
    if not yaml_path:
        raise RuntimeError(
            "RL4MEM_MEM0_RAY_ACTORS requires env_args.mem0_config.config_path"
        )

    from ..utils.mem0_config import configure_mem0
    from .mem0_factory import Mem0Factory
    from .mem0_ray_actor_proxy import create_shared_mem0_pool

    configure_mem0(config_yaml_path=yaml_path, overrides=mem0_cfg.get("overrides") or None)
    config_dict = Mem0Factory.current_config()
    if config_dict is None:
        raise RuntimeError("failed to resolve real mem0 configuration for shared Ray pool")
    descriptor = create_shared_mem0_pool(
        n_workers=n_workers,
        config_dict=config_dict,
        call_timeout=float(os.environ.get("RL4MEM_MEM0_CALL_TIMEOUT", "600")),
    )
    env_args["mem0_service"] = descriptor
    return descriptor


def stop_training_mem0_service(descriptor: dict[str, Any] | None) -> None:
    if descriptor is None:
        return
    from .mem0_ray_actor_proxy import destroy_shared_mem0_pool

    destroy_shared_mem0_pool(descriptor)
