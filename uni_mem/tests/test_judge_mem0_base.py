"""Opt-in screenshot judges: prompt rendering, CLI isolation, and both eval passes."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from uni_mem.eval import legacy_runner, llm_judge, report, run_eval
from uni_mem.eval.llm_judge import JudgeClient
from uni_mem.eval.report import EvalRecord
from uni_mem.sft.teacher_client import TeacherResponse


class CaptureClient:
    def __init__(self, response='{"label": "CORRECT"}'):
        self.response = response
        self.prompts = []

    def chat(self, messages, tools):
        self.prompts.append(messages[-1]["content"])
        return TeacherResponse(content=self.response, finish_reason="stop")


@pytest.mark.parametrize("mode", ["mem0_base", "mem_r2"])
def test_cli_screenshot_mode_changes_only_judge_mode(mode):
    original = vars(legacy_runner.parse_args([]))
    selected = vars(legacy_runner.parse_args(["--judge-mode", mode]))
    assert original["judge_mode"] == "with_evidence"
    assert selected == {**original, "judge_mode": mode}
    assert legacy_runner.parse_args(["--judge", "none", "--judge-mode", mode]).judge == "none"
    with pytest.raises(SystemExit):
        legacy_runner.parse_args(["--judge-mode", "unknown"])


@pytest.mark.parametrize("response,correct", [
    ('{"label": "CORRECT"}', True),
    ('{"label": "WRONG"}', False),
    ('The answer matches the fact.\n{"label": "CORRECT"}', True),
])
def test_mem0_base_render_and_parse(response, correct):
    fake = CaptureClient(response)
    judge = JudgeClient(client=fake, mode="mem0_base")
    result = asyncio.run(judge.judge(
        question="What gift did Alice receive?", reference=["a blue bracelet"],
        pred="Alice received a blue bracelet.", evidence="SECRET_GOLD_EVIDENCE",
    ))
    prompt = fake.prompts[0]
    assert result["is_correct"] is correct
    assert 'Your task is to label an answer to a question as "CORRECT" or "WRONG".' in prompt
    assert "Gold answer: A shell necklace" in prompt
    assert "‘last Tuesday’ or ‘next month’" in prompt
    assert "‘May 7th’ vs ‘7 May’" in prompt
    assert "First, provide a short (one sentence) explanation" in prompt
    assert prompt.endswith('Just return the label CORRECT or WRONG in a json format with the key as "label".')
    assert "Question: What gift did Alice receive?" in prompt
    assert "Gold answer: a blue bracelet" in prompt
    assert "Generated answer: Alice received a blue bracelet." in prompt
    assert "SECRET_GOLD_EVIDENCE" not in prompt
    assert "Evidence" not in prompt
    assert "{" not in prompt
    assert "14 days" not in prompt
    assert "50%" not in prompt


def test_invalid_client_mode_fails_before_sdk_setup():
    with pytest.raises(ValueError, match="Unknown judge mode"):
        JudgeClient(mode="unknown")


@pytest.mark.parametrize("response,correct", [
    ('{"label": "CORRECT"}', True),
    ('{"label": "WRONG"}', False),
    ('The dates match.\n{"label": "CORRECT"}', True),
    ('```json\n{"label": "WRONG"}\n```', False),
])
def test_mem_r2_render_and_parse(response, correct):
    fake = CaptureClient(response)
    judge = JudgeClient(client=fake, mode="mem_r2")
    result = asyncio.run(judge.judge(
        question="When did Alice arrive?", reference=["May 7"],
        pred="Alice arrived on 7 May.", evidence="SECRET_GOLD_EVIDENCE",
    ))
    assert result["is_correct"] is correct
    # The supplied screenshot is the prompt contract, including both output
    # instructions. Only its visual line wrapping is removed.
    assert fake.prompts == ['''Your task is to label an answer to a question as ’CORRECT’ or ’WRONG’.
You will be given:
(1) a question, (2) a gold (ground truth) answer, (3) a generated answer.

The gold answer is usually concise; the generated answer may be longer.
Be generous: if the generated answer touches on the same topic/date as the gold, count CORRECT. Different formats for the same date (e.g. "May 7" vs "7 May") are CORRECT.

Question: When did Alice arrive?
Gold answer: May 7
Generated answer: Alice arrived on 7 May.

First give a one-sentence reasoning, then finish with CORRECT or WRONG. Do NOT include both.

Return a JSON object with key "label" whose value is exactly "CORRECT" or "WRONG".''']


@pytest.mark.parametrize("response", [
    "", "CORRECT", '{"reasoning": "CORRECT"}',
    '{"label": "INCORRECT"}', '{"label": "CORRECT or WRONG"}',
])
def test_mem_r2_retries_unparseable_labels(response):
    fake = CaptureClient(response)
    judge = JudgeClient(
        client=fake, mode="mem_r2", max_retries=2, backoff_initial=0,
    )
    result = asyncio.run(judge.judge(question="Q", reference=["A"], pred="A"))
    assert result["is_correct"] is False
    assert result["judgment"].startswith("judge_unparseable:")
    assert len(fake.prompts) == 2


@pytest.mark.parametrize("mode", [None, "base", "with_evidence", "mem0_base", "mem_r2"])
def test_run_eval_judges_both_passes_with_selected_mode(monkeypatch, tmp_path, mode):
    """Run the real CLI/scoring/report spine; stub only rollout and external services."""
    from uni_mem.harness import manifest
    from uni_mem.tools.mem0_factory import Mem0Factory
    from uni_mem.utils import mem0_config

    def record(question):
        return EvalRecord(
            conversation_id="test", qa_index=0, category="4", question=question,
            reference=["bracelet"], pred_extracted="bracelet", pred_raw="A bracelet.",
            f1=0.5, em=0.0, evidence_text="SECRET_GOLD_EVIDENCE",
        )

    agentic = record("Agentic question?")
    aligned = record("Aligned question?")
    fake = CaptureClient()
    judges = []

    def make_judge(**kwargs):
        judge = JudgeClient(client=fake, **kwargs)
        judges.append(judge)
        return judge

    monkeypatch.setattr(llm_judge, "JudgeClient", make_judge)
    monkeypatch.setattr(mem0_config, "configure_mem0", lambda **kw: None)
    monkeypatch.setattr(mem0_config, "reject_shared_mem0_pool_in_standalone_eval", lambda *a: None)
    monkeypatch.setattr(legacy_runner, "_load_tasks", lambda *a: [])
    monkeypatch.setattr(run_eval, "_build_workflow_engine", lambda *a, **kw: (
        None, SimpleNamespace(manifest=lambda: {}),
    ))
    monkeypatch.setattr(manifest, "write_manifest", lambda *a: tmp_path / "harness.json")
    monkeypatch.setattr(run_eval, "_run_rollout", lambda *a: [])
    monkeypatch.setattr(report, "build_eval_records", lambda *a: [agentic])
    monkeypatch.setattr(run_eval, "_answerer_from_args", lambda *a, **kw: None)
    monkeypatch.setattr(legacy_runner, "_mem0_aligned_records", lambda *a, **kw: ([aligned], 0))
    monkeypatch.setattr(Mem0Factory, "set_defer_cleanup", lambda *a: None)
    monkeypatch.setattr(Mem0Factory, "cleanup_all", lambda: None)

    argv = ["--dataset", "locomo", "--harness-version", "v4_3", "--parallel", "10",
            "--external-answerer", "--mem0-aligned-pass", "--skip-preflight",
            "--progress-interval", "0", "--output-dir", str(tmp_path)]
    if mode is not None:
        argv += ["--judge-mode", mode]
    assert run_eval.main(argv) == 0
    assert len(judges) == 1
    assert judges[0].mode == (mode or "with_evidence")
    config = json.loads((tmp_path / "run_config.json").read_text(encoding="utf-8"))
    assert config["args"]["judge_mode"] == (mode or "with_evidence")
    assert len(fake.prompts) == 2
    assert "Question: Agentic question?" in fake.prompts[0]
    assert "Question: Aligned question?" in fake.prompts[1]
    for prompt in fake.prompts:
        assert ("SECRET_GOLD_EVIDENCE" in prompt) == (mode in (None, "with_evidence"))
        assert prompt.startswith("Your task is to label") == (mode in ("mem0_base", "mem_r2"))
        assert "Generated answer: A bracelet." in prompt
    for folder in ("agentic_policy", "mem0_aligned"):
        saved = json.loads((tmp_path / folder / "records.json").read_text(encoding="utf-8"))
        assert saved[0]["is_correct_judge"] is True
