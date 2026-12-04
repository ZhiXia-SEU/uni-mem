"""Phased launcher with pool-aware backend and an all-filtered batch guard.

The stock ``VerlTaskRunner.run`` hardcodes ``backend_cls`` inline when it builds
``UnifiedTrainer`` (it is neither a class attribute nor a kwarg), so injecting the
phased backend requires copying that one method and swapping the single line:
``get_backend_class()`` → ``get_phased_backend_class()``. Everything else
(workflow_class / workflow_args / store / traj_grouping_hook) flows through
``**kwargs`` unchanged, exactly as in ``launcher.py``.

Keep runtime setup in lockstep with ``launcher.py``. The phased path additionally
wraps UnifiedTrainer so an explicitly skipped pool/query batch never reaches
upstream empty-episode metrics or an actor update. BOX-ONLY: needs rllm/verl/Ray.
"""
from __future__ import annotations

import logging
import os

# Imported rather than re-copied: the whitelist inside it is device-dependent
# (SWANLAB_ + the Ascend HCCL_/ASCEND_ families), so a second copy would drift
# the moment one stack gains a prefix the other lacks. The lockstep-copy rule
# above is about ``TaskRunner.run``, which cannot be subclassed.
from .launcher import _forward_env_prefixes

logger = logging.getLogger(__name__)


def build_phased_launcher(config, *, workflow_class, workflow_args=None, train_dataset=None, val_dataset=None, store=None, **kwargs):
    """Return a launcher whose Ray runner injects ``PhasedMemoryVerlBackend``.

    Mirror of ``launcher.build_launcher`` — the only diff is the backend class the
    TaskRunner constructs (``get_phased_backend_class`` instead of
    ``get_backend_class``)."""
    import ray
    from rllm.trainer.unified_trainer import UnifiedTrainer
    from rllm.trainer.verl.ray_runtime_env import get_ppo_ray_runtime_env
    from rllm.trainer.verl.train_agent_ppo import TaskRunner
    from rllm.trainer.verl.verl_launcher import VerlTrainerLauncher

    from .phased_backend_ext import get_phased_backend_class  # PHASED (vs .backend_ext.get_backend_class)

    @ray.remote(num_cpus=1)
    class PhasedMemoryVerlTaskRunner(TaskRunner):
        """Copy of ``VerlTaskRunner`` injecting the PHASED backend.

        The body mirrors upstream / ``launcher.MemoryVerlTaskRunner`` exactly
        except ``backend_cls`` (marked below).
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

            print(f"PhasedMemoryVerlTaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")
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
                from .pool_build_retry import make_pool_skip_trainer
                from .save_best import maybe_save_best

                # Stacked wrappers: pool-skip overrides _train_batch_async,
                # save-best overrides the validation method, so they compose.
                # maybe_save_best is the identity when the switch is off.
                trainer_cls = maybe_save_best(make_pool_skip_trainer(UnifiedTrainer), config)
                trainer = trainer_cls(
                    backend_cls=get_phased_backend_class(),  # <-- PHASED: PhasedMemoryVerlBackend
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

    class PhasedMemoryVerlTrainerLauncher(VerlTrainerLauncher):
        """VerlTrainerLauncher whose ``train`` spins up ``PhasedMemoryVerlTaskRunner``.

        Copy of ``launcher.MemoryVerlTrainerLauncher.train`` with the runner class
        swapped; kwargs/store/hooks pass through unchanged.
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
                if int(os.environ.get("RL4MEM_MEM0_RAY_ACTORS", "0")) > 0:
                    raise
                mem0_service = None

            try:
                from hydra.core.hydra_config import HydraConfig
                hydra_overrides = list(HydraConfig.get().overrides.task)
            except (ValueError, AttributeError, ImportError):
                hydra_overrides = []

            try:
                runner = PhasedMemoryVerlTaskRunner.remote()  # type: ignore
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

    return PhasedMemoryVerlTrainerLauncher(
        config=config,
        workflow_class=workflow_class,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        workflow_args=workflow_args,
        store=store,
        **kwargs,
    )
