"""Shared-memory prompt selection through the actual eval argument factory."""
from __future__ import annotations

import json
import pickle

from uni_mem.eval import legacy_runner, run_eval
from uni_mem.prompts.answerer import ANSWERER_SYSTEM_PROMPT_MEM_R2


def test_mem_r2_cli_reaches_both_answerers_and_run_config(tmp_path):
    base = ["--external-answerer", "--mem0-aligned-pass", "--judge-mode", "mem0_base"]
    original = legacy_runner.parse_args(base)
    selected = legacy_runner.parse_args(base + ["--answerer-prompt", "mem_r2"])
    assert vars(selected) == {**vars(original), "answerer_prompt": "mem_r2"}

    for time_field in ("updated_at", "created_at"):
        answerer = run_eval._answerer_from_args(selected, memory_time_field=time_field)
        restored = pickle.loads(pickle.dumps(answerer))
        assert restored.answerer_prompt == "mem_r2"
        assert restored._system_template == ANSWERER_SYSTEM_PROMPT_MEM_R2
        assert restored.memory_time_field == time_field
        assert restored.max_tokens == 512
        assert restored.temperature == 0.0

    path = legacy_runner._write_run_config(tmp_path, selected, base)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["args"]["answerer_prompt"] == "mem_r2"
    assert saved["args"]["judge_mode"] == "mem0_base"


def test_mem_r2_removes_original_speaker_rule_and_group_placeholders():
    body = ANSWERER_SYSTEM_PROMPT_MEM_R2
    for removed in (
        "two speakers", "both speakers", "Do not confuse character names",
        "actual users who created", "Memories for user", "speaker_1", "speaker_2",
    ):
        assert removed not in body
    assert "7. The answer should be less than 5-6 words." in body
    assert body.endswith("ANSWER: <final answer>{strict_fallback}")
