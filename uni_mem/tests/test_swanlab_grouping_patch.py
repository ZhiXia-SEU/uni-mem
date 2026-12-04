"""swanlab_grouping_patch 的本地单测(swanlab 用 stub,本地 env 不装)。

真实栈(swanlab 0.9.0 + swanboard 0.1.10b2)的端到端验证在 2026-07-20 用
临时 venv 做过:stock 全部落 "default" namespace,armed 后 namespace 表出现
actor/batch/val 分组、Display 链接正确。这里只回归纯逻辑面。
"""

import sys
import types

import pytest

from uni_mem.trainer.swanlab_grouping_patch import arm_swanlab_local_grouping


def _install_stub(monkeypatch, with_column_info=True):
    """把 swanlab.deprecated.local 塞进 sys.modules,_ColumnInfo 抄上游形状。"""
    local_mod = types.ModuleType("swanlab.deprecated.local")
    if with_column_info:

        class _ColumnInfo:  # 与 swanlab/deprecated/local.py:185 同形
            def __init__(self, key, kid, chart_type):
                self.key = key
                self.kid = kid
                self.chart_type = chart_type
                self.section_name = "default"
                self.section_sort = 0

        local_mod._ColumnInfo = _ColumnInfo
    deprecated_mod = types.ModuleType("swanlab.deprecated")
    deprecated_mod.local = local_mod
    swanlab_mod = types.ModuleType("swanlab")
    swanlab_mod.deprecated = deprecated_mod
    for name, mod in [
        ("swanlab", swanlab_mod),
        ("swanlab.deprecated", deprecated_mod),
        ("swanlab.deprecated.local", local_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)
    return local_mod


@pytest.mark.parametrize(
    "key,expected_section",
    [
        ("batch/avg_f1", "batch"),
        ("val/locomo/avg_A", "val"),  # 多段取第一段
        ("lonely_key", "default"),  # 无斜杠保持 default
        ("/weird", "default"),  # 首段为空不覆盖
    ],
)
def test_section_name_from_prefix(monkeypatch, key, expected_section):
    local_mod = _install_stub(monkeypatch)
    assert arm_swanlab_local_grouping() is True
    info = local_mod._ColumnInfo(key, "1", chart_type=None)
    assert info.section_name == expected_section
    assert info.key == key  # stock 字段不受影响


def test_arm_is_idempotent(monkeypatch):
    local_mod = _install_stub(monkeypatch)
    assert arm_swanlab_local_grouping() is True
    once = local_mod._ColumnInfo.__init__
    assert arm_swanlab_local_grouping() is True
    assert local_mod._ColumnInfo.__init__ is once  # 没有二次包裹


def test_noop_without_swanlab(monkeypatch):
    for name in list(sys.modules):
        if name == "swanlab" or name.startswith("swanlab."):
            monkeypatch.delitem(sys.modules, name)
    # sys.modules 的 None 项让 import 直接抛 ImportError,与"没装"等价 —— 单纯
    # delitem 只清缓存,在装了 swanlab 的训练机上会重新 import 成功(2026-08-12 910B 实锤)
    monkeypatch.setitem(sys.modules, "swanlab", None)
    # swanlab 缺席 → import 失败 → False 且不抛
    assert arm_swanlab_local_grouping() is False


def test_noop_when_column_info_renamed(monkeypatch):
    _install_stub(monkeypatch, with_column_info=False)
    assert arm_swanlab_local_grouping() is False
