"""Custom launcher that injects ``MemoryVerlBackend`` into the unified path.

The stock ``VerlTaskRunner.run`` hardcodes ``backend_cls=VerlBackend`` inline when
it constructs ``UnifiedTrainer`` (``rllm/trainer/verl/verl_launcher.py:84-93``) —
it is not a class attribute or a kwarg, so injecting a subclass requires copying
that one method and swapping the single line. Everything else
(``workflow_class`` / ``workflow_args`` / ``store`` / ``traj_grouping_hook`` /
``traj_group_adv_estimator_map``) already flows through ``**kwargs`` from
``VerlTrainerLauncher.train`` → ``runner.run.remote(...)`` →
``UnifiedTrainer(**kwargs)``, so nothing else needs overriding.

We keep the copied ``run`` byte-faithful to upstream except:
  1. ``backend_cls=VerlBackend`` → ``backend_cls=get_backend_class()`` (our subclass).
The copied ``train`` deviates in one line too: the ray.init runtime_env is wrapped
in ``_forward_env_prefixes`` (SWANLAB_* and the Ascend HCCL_/ASCEND_ families are
missing from rllm's forward whitelist).
This keeps the drift surface to two lines (R-14: our whole verl contact is
3 override methods + this copied launcher, pinned to commit cd9ea0e).

BOX-ONLY: this imports rllm/verl and constructs Ray actors — it cannot run on the
local Mac. Validated on the A800 (P4/A1).
"""
from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger(__name__)

# Mirrors ray._private.runtime_env.constants.RAY_JOB_CONFIG_JSON_ENV_VAR (a
# self-named string). Kept as a literal so this module stays importable and
# testable on the ray-less local Mac.
_RAY_JOB_CONFIG_ENV = "RAY_JOB_CONFIG_JSON_ENV_VAR"


# Host env prefixes that must reach the Ray workers but are absent from rllm's
# own ``FORWARD_PREFIXES`` whitelist.
#   SWANLAB_*  — offline logging (see _forward_env_prefixes docstring).
#   HCCL_*     — Ascend collective-comm timeouts/interface pinned by
#                lib_grpo_next.sh; worker-side default is 120s connect, which
#                reads as a hang on the agentic path.
#   ASCEND_*   — CANN runtime knobs (incl. ASCEND_RT_VISIBLE_DEVICES).
#   TASK_QUEUE_ENABLE / RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES —
#                NPU throughput + the "don't let Ray rewrite visibility" switch.
#   RL4MEM_* — RL4Memory worker controls, including the overlong guard,
#                truncation diagnostics, phased-mode settings, and the NPU
#                weight-sync→shm sitecustomize gate.  These are especially easy
#                to lose when attaching to a pre-started multi-node cluster.
#   RL4MEMORY_*  — airgapped-mode and corporate-network settings.
#   PYTHONWARNINGS — targeted dependency warning filters from the launch script.
_FORWARD_PREFIXES = (
    "SWANLAB_",
    "HCCL_",
    "ASCEND_",
    "TASK_QUEUE_",
    "RAY_EXPERIMENTAL_NOSET_ASCEND",
    "RL4MEM_",
    "RL4MEMORY_",
    "PYTHONWARNINGS",
)


def _forward_env_prefixes(runtime_env: dict) -> dict:
    """Inject whitelisted host env vars into the Ray workers' env_vars (mutates and returns).

    rllm's ``get_ppo_ray_runtime_env`` forwards host env vars by prefix whitelist
    (``FORWARD_PREFIXES``) and neither ``SWANLAB_`` nor the Ascend families are on
    it. Single-node runs survive by accident — the self-started raylet is a child
    of the driver, so actors inherit the launcher's exports — but on a pre-started
    / multi-node cluster the TaskRunner actor sees the ``ray start`` environment
    instead: SWANLAB_MODE then falls back to verl's default "cloud" and Tracking
    init dies on the airgapped box, and the HCCL timeouts revert to a 120s connect
    default that surfaces as a mid-step hang. SWANLAB_LOG_DIR is also pinned to an
    absolute path (resolved against the driver cwd = repo root, B3) because the
    actor's cwd is not guaranteed.

    Keys already set by a ``ray job submit`` runtime_env are skipped so ray.init's
    merge keeps the job config's value (same pop-to-let-job-win contract as
    upstream). Empty values are not forwarded — an empty SWANLAB_MODE would read
    as an invalid mode worker-side instead of falling through to the default.
    """
    try:
        job_cfg = json.loads(os.environ.get(_RAY_JOB_CONFIG_ENV, "{}")).get("runtime_env", {}) or {}
        job_keys = set(job_cfg.get("env_vars") or {})
    except (json.JSONDecodeError, TypeError, AttributeError):
        job_keys = set()
    env_vars = runtime_env.setdefault("env_vars", {})
    for key, val in os.environ.items():
        if not key.startswith(_FORWARD_PREFIXES) or not val or key in job_keys:
            continue
        env_vars[key] = os.path.abspath(val) if key == "SWANLAB_LOG_DIR" else val
    return runtime_env


def build_launcher(config, *, workflow_class, workflow_args=None, train_dataset=None, val_dataset=None, store=None, **kwargs):
    """Return a ``VerlTrainerLauncher`` whose Ray runner injects ``MemoryVerlBackend``.

    Constructed lazily (rllm imports happen here, inside the entry process where
    rllm is installed). The returned launcher's ``.train()`` runs the unified loop
    with our backend subclass.
    """
    import ray
    from rllm.trainer.unified_trainer import UnifiedTrainer
    from rllm.trainer.verl.ray_runtime_env import get_ppo_ray_runtime_env
    from rllm.trainer.verl.train_agent_ppo import TaskRunner
    from rllm.trainer.verl.verl_launcher import VerlTrainerLauncher

    from .backend_ext import get_backend_class

    @ray.remote(num_cpus=1)
    class MemoryVerlTaskRunner(TaskRunner):
        """Copy of ``VerlTaskRunner`` (verl_launcher.py:17-100) injecting our backend.

        The body mirrors upstream exactly except ``backend_cls`` (marked below).
        """

        def run(self, config, workflow_class, workflow_args, hydra_overrides=None, train_dataset=None, val_dataset=None, **kwargs):  # type: ignore
            import os
            import socket
            from pprint import pprint

            from omegaconf import OmegaConf
            from verl.trainer.ppo.utils import need_reference_policy
            from verl.utils import hf_processor, hf_tokenizer
            from verl.utils.config import validate_config
            from verl.utils.fs import copy_to_local

            from rllm.trainer.verl.utils import sync_config

            print(f"MemoryVerlTaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")
            sync_config(config, hydra_overrides=hydra_overrides)
            OmegaConf.resolve(config)
            pprint(OmegaConf.to_container(config))

            is_separated = config.rllm.get("async_training", {}).get("enable", False)
            if is_separated:
                from verl.experimental.separation.utils import create_resource_pool_manager, create_role_worker_mapping
                from verl.trainer.ppo.utils import Role

                config.actor_rollout_ref.rollout.nnodes = config.rollout.nnodes
                config.actor_rollout_ref.rollout.n_gpus_per_node = config.rollout.n_gpus_per_node

                role_worker_mapping, ray_worker_group_cls = create_role_worker_mapping(config)
                trainer_roles = {r: cls for r, cls in role_worker_mapping.items() if r != Role.Rollout}
                resource_pool_manager = create_resource_pool_manager(config, roles=list(trainer_roles.keys()))
            else:
                actor_rollout_cls, ray_worker_group_cls = self.add_actor_rollout_worker(config)
                self.add_ref_policy_worker(config, actor_rollout_cls)
                trainer_roles = self.role_worker_mapping
                resource_pool_manager = self.init_resource_pool_mgr(config)

            validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=False)

            local_path = copy_to_local(
                config.actor_rollout_ref.model.path,
                use_shm=config.actor_rollout_ref.model.get("use_shm", False),
            )
            trust_remote_code = config.data.get("trust_remote_code", False)
            tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
            processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

            backend_args = {
                "tokenizer": tokenizer,
                "processor": processor,
                "role_worker_mapping": trainer_roles,
                "resource_pool_manager": resource_pool_manager,
                "ray_worker_group_cls": ray_worker_group_cls,
            }

            trainer = None
            try:
                from .save_best import maybe_save_best

                # Identity when rllm.checkpoint.save_best is off, so the disabled
                # path constructs the stock UnifiedTrainer exactly as before.
                trainer_cls = maybe_save_best(UnifiedTrainer, config)
                trainer = trainer_cls(
                    backend_cls=get_backend_class(),  # <-- ONLY CHANGE vs upstream: MemoryVerlBackend
                    config=config,
                    workflow_class=workflow_class,
                    train_dataset=train_dataset,
                    val_dataset=val_dataset,
                    workflow_args=workflow_args,
                    backend_args=backend_args,
                    **kwargs,
                )
                trainer.fit()
            except Exception as e:
                print(f"Error training Verl: {e}")
                raise e
            finally:
                if trainer is not None:
                    trainer.shutdown()

    class MemoryVerlTrainerLauncher(VerlTrainerLauncher):
        """VerlTrainerLauncher whose ``train`` spins up ``MemoryVerlTaskRunner``.

        Copy of ``VerlTrainerLauncher.train`` (verl_launcher.py:120-158) with the
        runner class swapped and the runtime_env wrapped in
        ``_forward_swanlab_env``. Kwargs/store/hooks pass through unchanged.
        """

        def train(self):
            own_ray = False
            mem0_service = None
            if not ray.is_initialized():
                from rllm.trainer.ray_init_utils import get_ray_init_settings

                ray_init_settings = get_ray_init_settings(self.config)
                ray.init(runtime_env=_forward_env_prefixes(get_ppo_ray_runtime_env()), **ray_init_settings)
                own_ray = True

            try:
                from ..tools.mem0_ray_service import start_training_mem0_service
                mem0_service = start_training_mem0_service(self.workflow_args)
            except Exception:
                # A requested shared pool must fail the job rather than silently
                # falling back to the slow single-process Mem0 path.
                if int(os.environ.get("RL4MEM_MEM0_RAY_ACTORS", "0")) > 0:
                    raise
                mem0_service = None

            try:
                from hydra.core.hydra_config import HydraConfig
                hydra_overrides = list(HydraConfig.get().overrides.task)
            except (ValueError, AttributeError, ImportError):
                hydra_overrides = []

            try:
                runner = MemoryVerlTaskRunner.remote()  # type: ignore
                ray.get(
                    runner.run.remote(
                        config=self.config,
                        workflow_class=self.workflow_class,
                        workflow_args=self.workflow_args,
                        store=self.store,
                        hydra_overrides=hydra_overrides,
                        train_dataset=self.train_dataset,
                        val_dataset=self.val_dataset,
                        **self.kwargs,
                    )
                )
            finally:
                if mem0_service is not None:
                    try:
                        from ..tools.mem0_ray_service import stop_training_mem0_service
                        stop_training_mem0_service(mem0_service)
                    except Exception:
                        logger.exception("shared Mem0 Ray pool cleanup failed")
                if own_ray:
                    try:
                        ray.shutdown()
                    except Exception:
                        logger.exception("ray.shutdown during launcher cleanup failed")

    return MemoryVerlTrainerLauncher(
        config=config,
        workflow_class=workflow_class,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        workflow_args=workflow_args,
        store=store,
        **kwargs,
    )
