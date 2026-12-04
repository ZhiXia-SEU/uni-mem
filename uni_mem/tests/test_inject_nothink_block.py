"""Unit tests for sft/inject_nothink_block (pure logic; no pandas, rllm or real tokenizer).

The fake parser mirrors the box's QwenChatTemplateParser: ``disable_thinking=True``
appends the empty-think block to ``assistant_token`` and every assistant message
(history included) is rendered with it.
"""
from __future__ import annotations

import re

import pytest

from uni_mem.sft import inject_nothink_block as m

BLOCK = "<think>\n\n</think>\n\n"
TC = '<tool_call>{"name": "finish_event", "arguments": {}}</tool_call>'


class FakeQwenChatTemplateParser:
    def __init__(self, disable_thinking=False):
        self.assistant_token = "<|im_start|>assistant\n" + (BLOCK if disable_thinking else "")
        self.generation_prompt = self.assistant_token

    def parse(self, messages, add_generation_prompt=False, is_first_msg=False):
        out = ""
        for x in messages:
            c = str(x["content"]).strip()
            if x["role"] == "assistant":
                out += self.assistant_token + c + "<|im_end|>\n"
            elif x["role"] == "tool":
                out += "<|im_start|>user\n<tool_response>\n" + c + "\n</tool_response><|im_end|>\n"
            else:
                out += f"<|im_start|>{x['role']}\n" + c + "<|im_end|>\n"
        return out + (self.generation_prompt if add_generation_prompt else "")


class FakeTok:
    """Word / whitespace-run tokenizer: adjacent whitespace merges, like real BPE."""

    def encode(self, s, add_special_tokens=False):
        return [hash(t) % 10**6 for t in re.findall(r"\s+|\w+|.", s)]


def _row(n_assist=2):
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    for k in range(n_assist):
        msgs.append({"role": "assistant", "content": TC})
        msgs.append({"role": "tool", "content": f"T{k}"})
    return msgs


def _convert(rows, **kw):
    return m.convert_messages_column(
        rows, FakeQwenChatTemplateParser(), FakeQwenChatTemplateParser(True), FakeTok(), **kw
    )


def test_derive_block_from_parser():
    assert m.derive_block(FakeQwenChatTemplateParser(), FakeQwenChatTemplateParser(True)) == BLOCK


def test_derive_block_rejects_non_qwen_and_noop():
    class Other(FakeQwenChatTemplateParser):
        pass

    Other.__name__ = "LlamaChatTemplateParser"
    with pytest.raises(m.VerifyError):
        m.derive_block(Other(), Other(True))
    with pytest.raises(m.VerifyError):  # disable_thinking adds nothing
        m.derive_block(FakeQwenChatTemplateParser(), FakeQwenChatTemplateParser())


def test_every_assistant_turn_gets_block_other_roles_untouched():
    res = _convert([_row(3)])
    new = res["new"][0]
    for old, n in zip(_row(3), new):
        if old["role"] == "assistant":
            assert n["content"] == BLOCK + TC
        else:
            assert n == old


def test_render_matches_nothink_render_byte_for_byte():
    rows = [_row(2)]
    new = _convert(rows)["new"][0]
    raw, nt = FakeQwenChatTemplateParser(), FakeQwenChatTemplateParser(True)
    assert "".join(raw.parse([x]) for x in new) == "".join(nt.parse([x]) for x in rows[0])


def test_idempotent_rerun():
    first = _convert([_row()])["new"][0]
    res = _convert([first])
    assert res["new"][0] == first
    assert res["stats"]["rows_already_converted"] == 1


@pytest.mark.parametrize("body", [
    "<think>**Planning**\n\n</think>\n\n" + TC,
    TC + " </think>",
])
def test_rows_with_literal_think_are_dropped_whole(body):
    bad = _row()
    bad[2] = {"role": "assistant", "content": body}
    res = _convert([_row(), bad, _row(1)])
    assert res["keep"] == [0, 2] and res["dropped"] == [1]
    assert res["stats"]["rows_dropped"] == 1 and res["stats"]["rows_out"] == 2


def test_think_tag_in_tool_or_user_message_does_not_drop():
    row = _row()
    row[1] = {"role": "user", "content": "talk about <think> tags"}
    assert _convert([row])["keep"] == [0]


def test_extra_message_keys_preserved():
    row = _row(1)
    row[2] = {"role": "assistant", "content": TC, "name": "x"}
    assert _convert([row])["new"][0][2]["name"] == "x"


def test_verify_fails_when_render_diverges():
    class QwenDrifting(FakeQwenChatTemplateParser):
        def parse(self, messages, **kw):  # raw parser silently mangles content
            return super().parse(messages, **kw).replace("finish_event", "X")

    with pytest.raises(m.VerifyError, match="render mismatch"):
        m.convert_messages_column([_row()], QwenDrifting(), FakeQwenChatTemplateParser(True), FakeTok())


def test_verify_fails_on_token_merge_across_boundary():
    class QwenNoStrip(FakeQwenChatTemplateParser):
        def parse(self, messages, **kw):
            return "".join(
                (self.assistant_token + x["content"] + "<|im_end|>\n") if x["role"] == "assistant"
                else f"<|im_start|>{x['role']}\n{x['content']}<|im_end|>\n"
                for x in messages)

    row = _row(1)
    row[2] = {"role": "assistant", "content": "\n" + TC}  # newline merges with block's "\n\n"
    with pytest.raises(m.VerifyError, match="token merge"):
        m.convert_messages_column([row], QwenNoStrip(), QwenNoStrip(True), FakeTok())


def test_stats_and_over_length():
    res = _convert([_row(1), _row(4)], max_length=20)
    st = res["stats"]
    assert st["rows_in"] == 2 and st["tokens_added_total"] > 0
    assert st["tokens_new_max"] >= st["tokens_new_p50"]
    assert st["rows_over_max_length"] >= 1


def test_find_manifest_prefers_beside_then_parent(tmp_path):
    (tmp_path / "data").mkdir()
    src = tmp_path / "data" / "a.parquet"
    assert m._find_manifest(src) is None
    (tmp_path / m.MANIFEST_FILENAME).write_text("{}")
    assert m._find_manifest(src) == tmp_path / m.MANIFEST_FILENAME
    (tmp_path / "data" / m.MANIFEST_FILENAME).write_text("{}")
    assert m._find_manifest(src) == tmp_path / "data" / m.MANIFEST_FILENAME
