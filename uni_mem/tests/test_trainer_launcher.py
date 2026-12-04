"""_forward_env_prefixes 的本地单测。

rllm 的 get_ppo_ray_runtime_env 按前缀白名单转发 env,SWANLAB_ 与昇腾侧的
HCCL_/ASCEND_ 族都不在名单上——多机/预起 Ray 集群时 actor 看不到
SWANLAB_MODE/SWANLAB_LOG_DIR(mode 落回 "cloud" 在 airgapped 盒子上炸掉
Tracking init),也看不到 HCCL 超时(落回 120s 建链默认,在 agentic 长 episode
上表现为中途假死)。launcher 侧的注入函数是纯函数,本地可测;真正的 ray.init
接线属 BOX-ONLY。
"""

import os

from uni_mem.trainer.launcher import _RAY_JOB_CONFIG_ENV, _forward_env_prefixes


def test_forwards_swanlab_vars_and_abspaths_log_dir(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SWANLAB_MODE", "local")
    monkeypatch.setenv("SWANLAB_LOG_DIR", "outputs/exp1/swanlog")
    monkeypatch.delenv(_RAY_JOB_CONFIG_ENV, raising=False)

    runtime_env = {"env_vars": {"NCCL_DEBUG": "WARN"}}
    out = _forward_env_prefixes(runtime_env)

    assert out is runtime_env  # 原地改、返回同对象,与调用点的包裹写法一致
    assert out["env_vars"]["SWANLAB_MODE"] == "local"
    assert out["env_vars"]["SWANLAB_LOG_DIR"] == str(tmp_path / "outputs/exp1/swanlog")
    assert os.path.isabs(out["env_vars"]["SWANLAB_LOG_DIR"])
    assert out["env_vars"]["NCCL_DEBUG"] == "WARN"  # 已有键不动


def test_creates_env_vars_when_missing(monkeypatch):
    monkeypatch.setenv("SWANLAB_MODE", "local")
    monkeypatch.delenv("SWANLAB_LOG_DIR", raising=False)
    monkeypatch.delenv(_RAY_JOB_CONFIG_ENV, raising=False)

    out = _forward_env_prefixes({})
    assert out["env_vars"]["SWANLAB_MODE"] == "local"


def test_skips_empty_values(monkeypatch):
    # 空值不转发:worker 侧空串会被 verl tracking 当成非法 mode,而不是落默认
    monkeypatch.setenv("SWANLAB_MODE", "")
    monkeypatch.delenv(_RAY_JOB_CONFIG_ENV, raising=False)

    out = _forward_env_prefixes({"env_vars": {}})
    assert "SWANLAB_MODE" not in out["env_vars"]


def test_job_config_keys_win(monkeypatch):
    # ray job submit 的 runtime_env 设过的键要跳过,否则 ray.init merge 冲突报错
    monkeypatch.setenv("SWANLAB_MODE", "local")
    monkeypatch.setenv("SWANLAB_API_KEY", "k-123")
    monkeypatch.setenv(
        _RAY_JOB_CONFIG_ENV,
        '{"runtime_env": {"env_vars": {"SWANLAB_MODE": "offline"}}}',
    )

    out = _forward_env_prefixes({"env_vars": {}})
    assert "SWANLAB_MODE" not in out["env_vars"]
    assert out["env_vars"]["SWANLAB_API_KEY"] == "k-123"


def test_malformed_job_config_is_ignored(monkeypatch):
    monkeypatch.setenv("SWANLAB_MODE", "local")
    monkeypatch.setenv(_RAY_JOB_CONFIG_ENV, "not-json")

    out = _forward_env_prefixes({"env_vars": {}})
    assert out["env_vars"]["SWANLAB_MODE"] == "local"


def test_forwards_ascend_env_families(monkeypatch):
    # NPU 侧:lib_grpo_next.sh export 的 HCCL 超时族 / CANN 旋钮 / Ray 可见性开关
    # 都必须到 worker,否则多机时落回 HCCL 默认 120s 建链 = agentic 长 episode 假死。
    monkeypatch.delenv(_RAY_JOB_CONFIG_ENV, raising=False)
    monkeypatch.setenv("HCCL_CONNECT_TIMEOUT", "1800")
    monkeypatch.setenv("HCCL_EXEC_TIMEOUT", "3600")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", "1")
    monkeypatch.setenv(
        "PYTHONWARNINGS", "ignore::UserWarning:torch_npu.utils.collect_env"
    )

    out = _forward_env_prefixes({"env_vars": {}})

    assert out["env_vars"]["HCCL_CONNECT_TIMEOUT"] == "1800"
    assert out["env_vars"]["HCCL_EXEC_TIMEOUT"] == "3600"
    assert out["env_vars"]["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3"
    assert out["env_vars"]["TASK_QUEUE_ENABLE"] == "1"
    assert out["env_vars"]["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] == "1"
    assert out["env_vars"]["PYTHONWARNINGS"] == (
        "ignore::UserWarning:torch_npu.utils.collect_env"
    )


def test_unlisted_prefixes_are_not_forwarded(monkeypatch):
    # 白名单是白名单:不在册的 host env 不搭车(避免把 driver 的无关 env 灌进 worker)
    monkeypatch.delenv(_RAY_JOB_CONFIG_ENV, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("SOME_UNRELATED_VAR", "x")

    out = _forward_env_prefixes({"env_vars": {}})

    assert "CUDA_VISIBLE_DEVICES" not in out["env_vars"]
    assert "SOME_UNRELATED_VAR" not in out["env_vars"]


def test_forwards_npu_force_shm_gate(monkeypatch):
    # RL4MEM_NPU_FORCE_SHM 是权重同步→shm sitepatch(scripts/sitepatch_npu/)的总开关
    # (2026-08-13 起默认 0、IPC 转正,=1 是逃生门):显式置 1 时必须 forward 到 rollout /
    # EngineCore worker —— 否则 worker 里 sitecustomize 读不到这个 env、不会 patch,
    # 用户在卡 update_weights 时看到的现象和没启这个开关一模一样。
    monkeypatch.delenv(_RAY_JOB_CONFIG_ENV, raising=False)
    monkeypatch.setenv("RL4MEM_NPU_FORCE_SHM", "1")

    out = _forward_env_prefixes({"env_vars": {}})

    assert out["env_vars"]["RL4MEM_NPU_FORCE_SHM"] == "1"


def test_forwards_rl4memory_worker_controls(monkeypatch):
    # These are set after a multi-node Ray cluster has already started. They
    # must travel in the job runtime_env; raylet process inheritance cannot
    # carry them from the head shell to remote nodes.
    monkeypatch.delenv(_RAY_JOB_CONFIG_ENV, raising=False)
    monkeypatch.setenv("RL4MEM_OVERLONG_TOKEN_BUDGET", "34200")
    monkeypatch.setenv("RL4MEM_DUMP_TRUNCATIONS", "1")
    monkeypatch.setenv("RL4MEM_PHASE_MODE", "query_only")

    out = _forward_env_prefixes({"env_vars": {}})

    assert out["env_vars"]["RL4MEM_OVERLONG_TOKEN_BUDGET"] == "34200"
    assert out["env_vars"]["RL4MEM_DUMP_TRUNCATIONS"] == "1"
    assert out["env_vars"]["RL4MEM_PHASE_MODE"] == "query_only"
