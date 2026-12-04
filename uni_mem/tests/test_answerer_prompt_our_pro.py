"""Default-based prompt variants and their eval CLI wiring."""
from __future__ import annotations

import json
import pickle

import pytest

from uni_mem.eval import legacy_runner, run_eval
from uni_mem.prompts.answerer import (
    ANSWERER_SYSTEM_PROMPT,
    ANSWERER_SYSTEM_PROMPT_OUR_PRO_V1,
    ANSWERER_SYSTEM_PROMPT_OUR_PRO_V2,
    ANSWERER_SYSTEM_PROMPT_OUR_PRO_V3,
    ANSWERER_SYSTEM_PROMPT_OUR_PRO_V11,
    ANSWERER_SYSTEM_PROMPT_OUR_PRO_V12,
    ANSWERER_SYSTEM_PROMPT_OUR_PRO_V13,
    ANSWERER_SYSTEM_PROMPT_OUR_PRO_V14,
)


SHORT_ANSWER = "The answer should be less than 5-6 words."
TIME_RULES = '''If there is a question about time references (like "last year", "two months ago", etc.),
   calculate the actual date based on the memory timestamp. For example, if a memory from
   4 May 2022 mentions "went to India last year," then the trip occurred in 2021.
Always convert relative time references to specific dates, months, or years. For example,
   convert "last year" to "2022" or "two months ago" to "March 2023" based on the memory
   timestamp.'''
IGNORE_REFERENCE = "Ignore the reference while answering the question."


@pytest.mark.parametrize("template, addition", [
    (ANSWERER_SYSTEM_PROMPT_OUR_PRO_V1, SHORT_ANSWER),
    (ANSWERER_SYSTEM_PROMPT_OUR_PRO_V2, TIME_RULES + "\n" + SHORT_ANSWER),
    (ANSWERER_SYSTEM_PROMPT_OUR_PRO_V3,
     TIME_RULES + " " + IGNORE_REFERENCE + "\n" + SHORT_ANSWER),
], ids=["our_pro_v1", "our_pro_v2", "our_pro_v3"])
def test_variants_only_insert_requested_rules(template, addition):
    prefix, suffix = ANSWERER_SYSTEM_PROMPT.split("\n\nOutput only:")
    assert template == prefix + "\n\n" + addition + "\n\nOutput only:" + suffix


@pytest.mark.parametrize("name, template", [
    ("our_pro_v1", ANSWERER_SYSTEM_PROMPT_OUR_PRO_V1),
    ("our_pro_v2", ANSWERER_SYSTEM_PROMPT_OUR_PRO_V2),
    ("our_pro_v3", ANSWERER_SYSTEM_PROMPT_OUR_PRO_V3),
    ("our_pro_v11", ANSWERER_SYSTEM_PROMPT_OUR_PRO_V11),
    ("our_pro_v12", ANSWERER_SYSTEM_PROMPT_OUR_PRO_V12),
    ("our_pro_v13", ANSWERER_SYSTEM_PROMPT_OUR_PRO_V13),
    ("our_pro_v14", ANSWERER_SYSTEM_PROMPT_OUR_PRO_V14),
], ids=["our_pro_v1", "our_pro_v2", "our_pro_v3",
        "our_pro_v11", "our_pro_v12", "our_pro_v13", "our_pro_v14"])
def test_cli_reaches_both_answerers_and_run_config(tmp_path, name, template):
    base = [
        "--external-answerer", "--mem0-aligned-pass", "--judge-mode", "mem0_base",
        "--answerer-model", "gpt-oss-120b", "--answerer-max-tokens", "4096",
        "--answerer-timeout", "180",
    ]
    original = legacy_runner.parse_args(base)
    argv = base + ["--answerer-prompt", name]
    selected = legacy_runner.parse_args(argv)
    assert original.answerer_prompt == "default"
    assert vars(selected) == {**vars(original), "answerer_prompt": name}

    for time_field in ("updated_at", "created_at"):
        answerer = run_eval._answerer_from_args(selected, memory_time_field=time_field)
        restored = pickle.loads(pickle.dumps(answerer))
        assert restored.answerer_prompt == name
        assert restored._system_template == template
        assert restored.memory_time_field == time_field
        assert restored.model == "gpt-oss-120b"
        assert restored.max_tokens == 4096
        assert restored._timeout == 180
        assert restored.temperature == 0.0

    path = legacy_runner._write_run_config(tmp_path, selected, argv)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["args"]["answerer_prompt"] == name
    assert saved["args"]["judge_mode"] == "mem0_base"


@pytest.mark.parametrize("name, template, words", [
    ("our_pro_v11", ANSWERER_SYSTEM_PROMPT_OUR_PRO_V11, 8),
    ("our_pro_v12", ANSWERER_SYSTEM_PROMPT_OUR_PRO_V12, 12),
    ("our_pro_v13", ANSWERER_SYSTEM_PROMPT_OUR_PRO_V13, 16),
    ("our_pro_v14", ANSWERER_SYSTEM_PROMPT_OUR_PRO_V14, 20),
], ids=["our_pro_v11", "our_pro_v12", "our_pro_v13", "our_pro_v14"])
def test_extended_short_answer_variants(name, template, words):
    assert legacy_runner.parse_args(["--answerer-prompt", name]).answerer_prompt == name
    assert f"The answer should be less than {words} words." in template
    assert template.replace(f"less than {words} words", "less than 5-6 words") == ANSWERER_SYSTEM_PROMPT_OUR_PRO_V1
