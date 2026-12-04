"""Helper tests for ``uni_mem.eval.legacy_runner``.

拆迁来源：``tests/test_run_eval_wiring.py``（留守旧包，指 ``rl4memory.eval.run_eval``）。
机制层迁入 uni_mem 后，新栈 eval driver（``uni_mem/eval/run_eval.py``）的
热路径依赖 legacy_runner 的纯 helper；本文件把旧 wiring 测试中**不涉及旧引擎**的
helper 用例复制一份指向 ``uni_mem.eval.legacy_runner``，测试逻辑与旧文件逐字节
等价（仅 import 路径改为新栈，``install_run_eval_fakes`` fixture 内联并裁掉只有
_build_engine 才需要的 engine/transformers/answerer 假模块）。

已搬用例（18 个）：
- parse_args 默认与组合：external answerer 默认开/显式关、thinking flag 三态、
  anti-crash gate 默认（dup-search cap 3 / output-budget auto -1）
- _resolve_disable_thinking 三态（CLI 覆盖 / 读 yaml / 缺省不注入）×7
- _partition_records_for_judge（cat=5 切分 / 空 exclude / judge 聚合不计入）×3
- _quiet_rllm_tool_parser（print 重绑 DEBUG 截断 / debug=INFO 全量 / 无 rllm 不崩）×3
- _resolve_max_event_output_tokens 三态（含 _EVENT_OUTPUT_BUDGET_RESERVE_TOKENS 推导与 2000 下限）

未搬用例（旧引擎专属，legacy_runner 已裁剪对应符号，留守 tests/test_run_eval_wiring.py
指旧包）：
- test_run_eval_agentic_answerer_uses_updated_at、test_build_engine_* ×5 —— 依赖已删的
  ``_build_engine`` / AgentExecutionEngine
- test_tolerant_parse_* ×3 —— 依赖已删的 ``_tolerant_parse_qwen_tool_calls``
- test_harden_rllm_tool_parser_* ×2 —— 依赖已删的 ``_harden_rllm_tool_parser``
- test_eval_writes_harness_manifest / test_eval_record_has_harness_version_field ——
  测 harness/report 机制层与旧 main() 的 E4 落盘行为，非 legacy_runner helper

另注：``_parse_exclude_categories``（legacy_runner 版，返回 list[int]）在旧
wiring 文件中没有直接用例，无可搬——``tests/test_run_mem0_baseline.py`` 里的同名
测试针对 run_mem0_baseline 的另一实现（返回 set），不属本文件范围。
"""
from __future__ import annotations

import argparse
import sys
from types import ModuleType

import pytest


@pytest.fixture
def install_run_eval_fakes(monkeypatch):
    """旧文件同名 fixture 的内联裁剪版：只装 _quiet_rllm_tool_parser 需要的
    rllm.parser.tool_parser 假模块（engine/transformers/answerer 假件只有已删的
    _build_engine 用例才需要）。"""
    fake_rllm = ModuleType("rllm")
    fake_parser_pkg = ModuleType("rllm.parser")
    fake_tool_parser_mod = ModuleType("rllm.parser.tool_parser")
    fake_tool_parser_mod.print = print  # the bare builtin the vendored module uses
    fake_parser_pkg.tool_parser = fake_tool_parser_mod

    monkeypatch.setitem(sys.modules, "rllm", fake_rllm)
    monkeypatch.setitem(sys.modules, "rllm.parser", fake_parser_pkg)
    monkeypatch.setitem(sys.modules, "rllm.parser.tool_parser", fake_tool_parser_mod)

    yield


def test_quiet_rllm_tool_parser_reroutes_print(install_run_eval_fakes, caplog):
    """The vendored tool_parser's bare print() must be rebound to a DEBUG logger
    shim so a thinking model's reasoning doesn't flood the terminal."""
    import logging

    from uni_mem.eval.legacy_runner import _quiet_rllm_tool_parser

    tp = sys.modules["rllm.parser.tool_parser"]
    assert tp.print is print  # starts as the builtin

    _quiet_rllm_tool_parser(max_len=20)
    assert tp.print is not print  # rebound to our shim

    with caplog.at_level(logging.DEBUG, logger="rllm.parser.tool_parser"):
        tp.print("Error parsing tool call: " + "x" * 500)
    rec = [r for r in caplog.records if r.name == "rllm.parser.tool_parser"]
    assert rec, "shim should log at DEBUG"
    msg = rec[0].getMessage()
    assert msg.startswith("Error parsing tool")  # truncated to max_len
    assert "[+" in msg and "chars]" in msg  # overflow marker
    # nothing logged at INFO/WARNING — stays quiet by default
    assert rec[0].levelno == logging.DEBUG


def test_quiet_rllm_tool_parser_debug_shows_full_at_info(install_run_eval_fakes, caplog):
    """--debug-tool-parse logs the FULL failed payload at INFO (no truncation)."""
    import logging

    from uni_mem.eval.legacy_runner import _quiet_rllm_tool_parser

    tp = sys.modules["rllm.parser.tool_parser"]
    _quiet_rllm_tool_parser(max_len=20, debug=True)

    payload = "Error parsing tool call: " + "y" * 500
    with caplog.at_level(logging.INFO, logger="rllm.parser.tool_parser"):
        tp.print(payload)
    rec = [r for r in caplog.records if r.name == "rllm.parser.tool_parser"]
    assert rec, "debug shim should log at INFO"
    assert rec[0].levelno == logging.INFO
    assert rec[0].getMessage() == payload  # full, untruncated
    assert "chars]" not in rec[0].getMessage()


def test_quiet_rllm_tool_parser_safe_without_rllm(monkeypatch):
    """With rllm absent (local dev), the helper is a silent no-op, not a crash."""
    # Ensure no real/fake rllm.parser.tool_parser is importable for this test.
    for name in ("rllm.parser.tool_parser", "rllm.parser", "rllm"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    from uni_mem.eval.legacy_runner import _quiet_rllm_tool_parser

    _quiet_rllm_tool_parser()  # import fails internally -> caught -> no raise


def test_external_answerer_defaults_on():
    """No flag => external answerer ON, matching training yaml enabled: true.

    Guards the eval/train alignment fix: forgetting the flag used to silently
    evaluate the self-answer path, which is a different通路 than training.
    """
    from uni_mem.eval.legacy_runner import parse_args

    args = parse_args([])
    assert args.external_answerer is True


def test_no_external_answerer_flag_opts_into_self_answer():
    """--no-external-answerer is the explicit self-answer ablation switch."""
    from uni_mem.eval.legacy_runner import parse_args

    args = parse_args(["--no-external-answerer"])
    assert args.external_answerer is False


# ---------------------------------------------------------- Qwen3 thinking switch


def test_resolve_disable_thinking_defaults_no_inject(tmp_path):
    """无 CLI、policy-config 缺失 → 默认不注入 (disable_thinking=False)."""
    import argparse

    from uni_mem.eval.legacy_runner import _resolve_disable_thinking

    args = argparse.Namespace(enable_thinking=None, policy_config=tmp_path / "missing.yaml")
    assert _resolve_disable_thinking(args) is False


def test_resolve_disable_thinking_policy_config_none_no_inject():
    """无 CLI、policy_config=None（默认）→ 不注入。"""
    import argparse

    from uni_mem.eval.legacy_runner import _resolve_disable_thinking

    args = argparse.Namespace(enable_thinking=None, policy_config=None)
    assert _resolve_disable_thinking(args) is False


def test_resolve_disable_thinking_cli_enable_overrides(tmp_path):
    """--enable-thinking 强制开思考，即便 yaml 写 disable_thinking: true 也覆盖。"""
    import argparse

    from uni_mem.eval.legacy_runner import _resolve_disable_thinking

    cfg = tmp_path / "c.yaml"
    cfg.write_text("rllm:\n  disable_thinking: true\n")
    args = argparse.Namespace(enable_thinking=True, policy_config=cfg)
    assert _resolve_disable_thinking(args) is False


def test_resolve_disable_thinking_cli_disable_overrides(tmp_path):
    """--no-enable-thinking 强制关思考，即便 yaml 写 disable_thinking: false。"""
    import argparse

    from uni_mem.eval.legacy_runner import _resolve_disable_thinking

    cfg = tmp_path / "c.yaml"
    cfg.write_text("rllm:\n  disable_thinking: false\n")
    args = argparse.Namespace(enable_thinking=False, policy_config=cfg)
    assert _resolve_disable_thinking(args) is True


def test_resolve_disable_thinking_reads_yaml_true(tmp_path):
    """无 CLI → 读 policy-config 的 rllm.disable_thinking: true。"""
    import argparse

    from uni_mem.eval.legacy_runner import _resolve_disable_thinking

    cfg = tmp_path / "c.yaml"
    cfg.write_text("rllm:\n  disable_thinking: true\n")
    args = argparse.Namespace(enable_thinking=None, policy_config=cfg)
    assert _resolve_disable_thinking(args) is True


def test_resolve_disable_thinking_reads_yaml_false(tmp_path):
    """无 CLI → 读 policy-config 的 rllm.disable_thinking: false（开思考）。"""
    import argparse

    from uni_mem.eval.legacy_runner import _resolve_disable_thinking

    cfg = tmp_path / "c.yaml"
    cfg.write_text("rllm:\n  disable_thinking: false\n")
    args = argparse.Namespace(enable_thinking=None, policy_config=cfg)
    assert _resolve_disable_thinking(args) is False


def test_resolve_disable_thinking_yaml_missing_key_no_inject(tmp_path):
    """yaml 存在但无 rllm.disable_thinking 键 → 默认不注入。"""
    import argparse

    from uni_mem.eval.legacy_runner import _resolve_disable_thinking

    cfg = tmp_path / "c.yaml"
    cfg.write_text("rllm:\n  other: 1\n")
    args = argparse.Namespace(enable_thinking=None, policy_config=cfg)
    assert _resolve_disable_thinking(args) is False


def test_parse_args_thinking_flag_tri_state():
    """--enable-thinking 三态：默认 None、显式开 True、显式关 False。"""
    from uni_mem.eval.legacy_runner import parse_args

    assert parse_args([]).enable_thinking is None
    assert parse_args(["--enable-thinking"]).enable_thinking is True
    assert parse_args(["--no-enable-thinking"]).enable_thinking is False


# ---------------------------------------------------------- cat5 judge exclusion


def _eval_record(qa_index: int, category: str):
    """Minimal EvalRecord for partition tests (is_correct_judge defaults None)."""
    from uni_mem.eval.report import EvalRecord

    return EvalRecord(
        conversation_id="c",
        qa_index=qa_index,
        category=category,
        question="Q",
        reference=[],
        pred_extracted="p",
        pred_raw="p",
        f1=0.0,
        em=0.0,
    )


def test_partition_records_for_judge_splits_excluded_category():
    """cat=5 records go to `skipped`, everything else to `to_judge`."""
    from uni_mem.eval.legacy_runner import _partition_records_for_judge

    records = [
        _eval_record(0, "4"),
        _eval_record(1, "5"),
        _eval_record(2, "2"),
        _eval_record(3, "5"),
    ]
    to_judge, skipped = _partition_records_for_judge(records, [5])

    assert [r.qa_index for r in to_judge] == [0, 2]
    assert [r.qa_index for r in skipped] == [1, 3]
    # int-typed exclude vs str-typed category must still match.
    assert all(r.category == "5" for r in skipped)


def test_partition_records_for_judge_empty_exclude_judges_all():
    """--exclude-categories "" => nothing skipped, behavior == judge all."""
    from uni_mem.eval.legacy_runner import _partition_records_for_judge

    records = [_eval_record(0, "4"), _eval_record(1, "5")]
    to_judge, skipped = _partition_records_for_judge(records, [])

    assert len(to_judge) == 2
    assert skipped == []


def test_excluded_records_never_count_in_judge_aggregation():
    """A skipped cat=5 record with is_correct_judge=None is dropped by
    aggregate_by_category — same J-score whether or not it was in the list."""
    from uni_mem.eval.legacy_runner import _partition_records_for_judge
    from uni_mem.eval.report import aggregate_by_category

    judged = _eval_record(0, "4")
    judged.is_correct_judge = True
    cat5 = _eval_record(1, "5")
    # Mimic _maybe_judge's handling of the skipped partition.
    _, skipped = _partition_records_for_judge([judged, cat5], [5])
    for r in skipped:
        r.is_correct_judge = None
        r.judge_text = "skipped: excluded category"

    stats = aggregate_by_category([judged, cat5], exclude_categories=["5"])
    # cat=5 bucket must not appear; only cat=4 (plus the overall rollup) survives.
    assert "5" not in stats
    assert "4" in stats
    assert stats["4"].judge_acc == 1.0
    assert cat5.is_correct_judge is None


# ---------------------------------------------------------- 防崩去噪 gate wiring


def test_parse_args_anti_crash_gate_defaults():
    """New harness gates default to: dup-search cap 3, output-budget auto (-1)."""
    from uni_mem.eval.legacy_runner import parse_args

    args = parse_args([])
    assert args.max_consecutive_duplicate_search == 3
    assert args.max_event_output_tokens == -1


def test_resolve_max_event_output_tokens_three_state():
    """-1 derives from max_prompt_length; 0 disables; positive is verbatim; a
    tiny prompt budget floors at 2000 so the gate can't be disabled by accident."""
    import argparse

    from uni_mem.eval.legacy_runner import (
        _EVENT_OUTPUT_BUDGET_RESERVE_TOKENS,
        _resolve_max_event_output_tokens,
    )

    derive = argparse.Namespace(max_event_output_tokens=-1, max_prompt_length=32768)
    assert _resolve_max_event_output_tokens(derive) == 32768 - _EVENT_OUTPUT_BUDGET_RESERVE_TOKENS

    disabled = argparse.Namespace(max_event_output_tokens=0, max_prompt_length=32768)
    assert _resolve_max_event_output_tokens(disabled) == 0

    explicit = argparse.Namespace(max_event_output_tokens=12345, max_prompt_length=32768)
    assert _resolve_max_event_output_tokens(explicit) == 12345

    tiny = argparse.Namespace(max_event_output_tokens=-1, max_prompt_length=5000)
    assert _resolve_max_event_output_tokens(tiny) == 2000  # floored
