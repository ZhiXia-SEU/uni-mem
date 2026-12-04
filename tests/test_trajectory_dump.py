"""Tests for the trajectory_dump module."""
from __future__ import annotations

import json
from pathlib import Path

from uni_mem._rllm_shim import Step, Trajectory
from uni_mem.eval.trajectory_dump import dump_trajectories, _full_messages


def _read_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _make_traj(
    uid: str,
    task_id: str,
    messages: list[dict],
    *,
    reward: float = 0.5,
    step_info: dict | None = None,
) -> Trajectory:
    step = Step(
        chat_completions=messages,
        reward=reward,
        done=True,
        metadata=step_info or {"event": "finish_event", "reason": "ok"},
    )
    traj = Trajectory(
        uid=uid,
        steps=[step],
        reward=reward,
        metadata={"task_id": task_id, "avg_f1": 0.5},
    )
    # Mimic how the engine attaches the source task dict to the trajectory.
    traj.task = {"conversation_id": task_id}
    return traj


def test_dump_writes_per_conv_pretty_json_and_manifest(tmp_path: Path):
    msgs = [
        {"role": "system", "content": "you are an agent"},
        {"role": "user",   "content": "EXTRACT_PROMPT body"},
        {"role": "assistant", "content": '<tool_call>{"name":"extract_memory_facts","arguments":{"facts":["x"]}}</tool_call>'},
        {"role": "tool",   "content": '{"status":"ok"}', "tool_call_id": "tc-1"},
    ]
    traj = _make_traj("uid-1", "conv_abc", msgs)
    out = dump_trajectories([traj], tmp_path)

    assert out == tmp_path
    assert not (tmp_path / "trajectories.jsonl").exists()
    assert list(tmp_path.glob("traj_*.md")) == []

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_trajectories"] == 1
    assert manifest["conversations"]["conv_abc"] == {
        "task_id": "conv_abc",
        "path": "by_conv/conv_abc.json",
        "num_trajectories": 1,
    }

    records = _read_json(tmp_path / "by_conv" / "conv_abc.json")
    assert len(records) == 1
    rec = records[0]
    assert rec["uid"] == "uid-1"
    assert rec["task_id"] == "conv_abc"
    assert rec["reward"] == 0.5
    assert rec["info"]["avg_f1"] == 0.5
    assert len(rec["messages"]) == 4
    assert rec["steps"] == [
        {
            "step_index": 0,
            "reward": 0.5,
            "done": True,
            "info": {"event": "finish_event", "reason": "ok"},
        }
    ]


def test_dump_multiple_conversations(tmp_path: Path):
    trajs = [
        _make_traj(f"uid-{i}", f"conv_{i}", [{"role": "user", "content": f"q{i}"}])
        for i in range(3)
    ]
    dump_trajectories(trajs, tmp_path)

    files = sorted((tmp_path / "by_conv").glob("*.json"))
    assert [p.name for p in files] == ["conv_0.json", "conv_1.json", "conv_2.json"]
    assert [_read_json(p)[0]["uid"] for p in files] == ["uid-0", "uid-1", "uid-2"]

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_trajectories"] == 3
    assert sorted(manifest["conversations"]) == ["conv_0", "conv_1", "conv_2"]


def test_dump_multiple_trajectories_for_same_conversation(tmp_path: Path):
    trajs = [
        _make_traj("uid-a", "conv_same", [{"role": "user", "content": "q1"}], reward=0.1),
        _make_traj("uid-b", "conv_same", [{"role": "user", "content": "q2"}], reward=0.2),
    ]
    dump_trajectories(trajs, tmp_path)

    records = _read_json(tmp_path / "by_conv" / "conv_same.json")
    assert [r["uid"] for r in records] == ["uid-a", "uid-b"]
    assert [r["reward"] for r in records] == [0.1, 0.2]

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["conversations"]["conv_same"]["num_trajectories"] == 2


def test_dump_overwrites_existing_conv_file_for_same_output_dir(tmp_path: Path):
    dump_trajectories(
        [_make_traj("uid-old", "conv_reuse", [{"role": "user", "content": "old"}])],
        tmp_path,
    )
    dump_trajectories(
        [_make_traj("uid-new", "conv_reuse", [{"role": "user", "content": "new"}])],
        tmp_path,
    )

    records = _read_json(tmp_path / "by_conv" / "conv_reuse.json")
    assert [r["uid"] for r in records] == ["uid-new"]


def test_dump_removes_stale_jsonl_for_same_conversation(tmp_path: Path):
    by_conv = tmp_path / "by_conv"
    by_conv.mkdir(parents=True)
    stale = by_conv / "conv_reuse.jsonl"
    stale.write_text('{"uid":"old"}\n', encoding="utf-8")

    dump_trajectories(
        [_make_traj("uid-new", "conv_reuse", [{"role": "user", "content": "new"}])],
        tmp_path,
    )

    assert not stale.exists()
    assert _read_json(by_conv / "conv_reuse.json")[0]["uid"] == "uid-new"


def test_dump_sanitizes_conversation_filename_but_keeps_raw_task_id(tmp_path: Path):
    traj = _make_traj("uid-safe", "conv/with space", [{"role": "user", "content": "x"}])
    dump_trajectories([traj], tmp_path)

    records = _read_json(tmp_path / "by_conv" / "conv_with_space.json")
    assert records[0]["task_id"] == "conv/with space"

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["conversations"]["conv/with space"]["path"] == "by_conv/conv_with_space.json"


def test_dump_handles_missing_task_dict(tmp_path: Path):
    """No traj.task dict â?falls back to info.task_id then to positional slug."""
    step = Step(chat_completions=[{"role": "user", "content": "x"}], reward=0.0, done=True, metadata={})
    traj = Trajectory(uid="uid-x", steps=[step], reward=0.0, metadata={"task_id": "from_info"})
    # Intentionally no traj.task attribute set.
    dump_trajectories([traj], tmp_path)

    records = _read_json(tmp_path / "by_conv" / "from_info.json")
    assert records[0]["task_id"] == "from_info"


def test_dump_handles_empty_trajectory_list(tmp_path: Path):
    out = dump_trajectories([], tmp_path)
    assert out == tmp_path
    assert not (tmp_path / "trajectories.jsonl").exists()
    assert list(tmp_path.glob("traj_*.md")) == []
    assert list((tmp_path / "by_conv").glob("*.json")) == []
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8")) == {
        "total_trajectories": 0,
        "conversations": {},
    }


def test_dump_preserves_tool_calls_field_in_json(tmp_path: Path):
    """Assistant messages may carry structured tool_calls alongside content."""
    msgs = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "tc1", "type": "function", "function": {"name": "create_memory", "arguments": "{\"content\":\"x\"}"}}
            ],
        }
    ]
    traj = _make_traj("uid-tc", "conv_tc", msgs)
    dump_trajectories([traj], tmp_path)
    rec = _read_json(tmp_path / "by_conv" / "conv_tc.json")[0]
    assert rec["messages"][0]["tool_calls"][0]["function"]["name"] == "create_memory"


def test_dump_records_all_step_event_metadata(tmp_path: Path):
    steps = [
        Step(
            chat_completions=[{"role": "user", "content": "ingest"}],
            reward=0.0,
            done=False,
            metadata={"event": "ingest_event_start", "event_type": "ingest"},
        ),
        Step(
            chat_completions=[{"role": "user", "content": "query"}],
            reward=1.0,
            done=True,
            metadata={"event": "query_event_done", "event_type": "query", "event_step_count": 2},
        ),
    ]
    traj = Trajectory(uid="uid-events", steps=steps, reward=1.0, metadata={"task_id": "conv_events"})
    traj.task = {"conversation_id": "conv_events"}

    dump_trajectories([traj], tmp_path)
    rec = _read_json(tmp_path / "by_conv" / "conv_events.json")[0]
    assert rec["steps"] == [
        {
            "step_index": 0,
            "reward": 0.0,
            "done": False,
            "info": {"event": "ingest_event_start", "event_type": "ingest"},
        },
        {
            "step_index": 1,
            "reward": 1.0,
            "done": True,
            "info": {"event": "query_event_done", "event_type": "query", "event_step_count": 2},
        },
    ]


def test_full_messages_unions_across_trimmed_steps(tmp_path: Path):
    """MemoryAgent trims messages on chunk boundary; the union recovers them.

    Simulates the real failure mode: step 0 sees chunk-1 (rounds A, B), step 1
    sees the trimmed view chunk-2 (system + round B + new round C). Final
    step's snapshot has lost round A, but union across steps recovers it.
    """
    system = {"role": "system", "content": "you are an agent"}
    round_a_user = {"role": "user", "content": "chunk-1 EXTRACT"}
    round_a_asst = {"role": "assistant", "content": "facts from chunk-1"}
    round_b_user = {"role": "user", "content": "chunk-1 OPERATE"}
    round_b_asst = {"role": "assistant", "content": "added facts"}
    round_c_user = {"role": "user", "content": "chunk-2 EXTRACT"}
    round_c_asst = {"role": "assistant", "content": "facts from chunk-2"}

    step0_snapshot = [system, round_a_user, round_a_asst, round_b_user, round_b_asst]
    # MemoryAgent kept only the last round when it advanced to chunk-2; round A is gone.
    step1_snapshot = [system, round_b_user, round_b_asst, round_c_user, round_c_asst]

    steps = [
        Step(chat_completions=step0_snapshot, reward=0.0, done=False, metadata={}),
        Step(chat_completions=step1_snapshot, reward=1.0, done=True, metadata={}),
    ]
    traj = Trajectory(uid="uid-trim", steps=steps, reward=1.0, metadata={"task_id": "conv_trim"})
    traj.task = {"conversation_id": "conv_trim"}

    full = _full_messages(traj)
    # All six unique messages should be present, in chronological order.
    contents = [m["content"] for m in full]
    assert contents == [
        "you are an agent",
        "chunk-1 EXTRACT",
        "facts from chunk-1",
        "chunk-1 OPERATE",
        "added facts",
        "chunk-2 EXTRACT",
        "facts from chunk-2",
    ]

    dump_trajectories([traj], tmp_path)
    rec = _read_json(tmp_path / "by_conv" / "conv_trim.json")[0]
    contents = [m["content"] for m in rec["messages"]]
    # The early round that was trimmed away in step 1's snapshot must reappear.
    assert "chunk-1 EXTRACT" in contents
    assert "facts from chunk-1" in contents
    assert "chunk-2 EXTRACT" in contents


def test_full_messages_dedupes_tool_responses_by_call_id(tmp_path: Path):
    """Two tool responses with identical content but different ids stay distinct."""
    msgs_step0 = [
        {"role": "tool", "content": '{"status":"ok"}', "tool_call_id": "tc-1"},
    ]
    msgs_step1 = [
        {"role": "tool", "content": '{"status":"ok"}', "tool_call_id": "tc-1"},  # dup
        {"role": "tool", "content": '{"status":"ok"}', "tool_call_id": "tc-2"},  # new
    ]
    traj = Trajectory(
        uid="uid-dup",
        steps=[
            Step(chat_completions=msgs_step0, reward=0.0, done=False, metadata={}),
            Step(chat_completions=msgs_step1, reward=0.0, done=True, metadata={}),
        ],
        reward=0.0,
        metadata={"task_id": "conv_dup"},
    )
    full = _full_messages(traj)
    assert len(full) == 2
    assert [m["tool_call_id"] for m in full] == ["tc-1", "tc-2"]


def test_full_messages_preserves_repeated_tool_results_across_trimmed_events(tmp_path: Path):
    """Identical per-event tool ids/results are distinct messages.

    The env uses per-response ids such as ``0:update_memory`` and mem0 returns
    a fixed success payload for updates. Global fingerprint dedupe used to drop
    the second event's tool output from exported ``messages``.
    """
    system = {"role": "system", "content": "you are an agent"}
    update_ok = '{"message": "Memory updated successfully!"}'

    event1_user = {"role": "user", "content": "EVENT TYPE: ingest\nNEW MESSAGES:\nCaroline: accepted"}
    event1_asst_update = {
        "role": "assistant",
        "content": '<tool_call>\n{"name":"update_memory","arguments":{"memory_id":"m2","content":"accepted"}}\n</tool_call>',
    }
    event1_tool = {"role": "tool", "content": update_ok, "tool_call_id": "0:update_memory"}
    event1_asst_finish = {
        "role": "assistant",
        "content": '<tool_call>\n{"name":"finish_event","arguments":{}}\n</tool_call>',
    }

    event2_user = {"role": "user", "content": "EVENT TYPE: ingest\nNEW MESSAGES:\nCaroline: counseling"}
    event2_asst_update = {
        "role": "assistant",
        "content": '<tool_call>\n{"name":"update_memory","arguments":{"memory_id":"m3","content":"counseling"}}\n</tool_call>',
    }
    event2_tool = {"role": "tool", "content": update_ok, "tool_call_id": "0:update_memory"}
    event2_asst_finish = {
        "role": "assistant",
        "content": '<tool_call>\n{"name":"finish_event","arguments":{}}\n</tool_call>',
    }

    steps = [
        Step(chat_completions=[system, event1_user, event1_asst_update], reward=0.0, done=False, metadata={}),
        Step(
            chat_completions=[system, event1_user, event1_asst_update, event1_tool, event1_asst_finish],
            reward=0.0,
            done=False,
            metadata={},
        ),
        # MemoryAgent trims to the current event: system + event2 round.
        Step(chat_completions=[system, event2_user, event2_asst_update], reward=0.0, done=False, metadata={}),
        Step(
            chat_completions=[system, event2_user, event2_asst_update, event2_tool, event2_asst_finish],
            reward=1.0,
            done=True,
            metadata={},
        ),
    ]
    traj = Trajectory(uid="uid-repeat", steps=steps, reward=1.0, metadata={"task_id": "conv_repeat"})
    traj.task = {"conversation_id": "conv_repeat"}

    full = _full_messages(traj)
    repeated_tools = [m for m in full if m.get("role") == "tool" and m.get("tool_call_id") == "0:update_memory"]
    assert repeated_tools == [event1_tool, event2_tool]

    dump_trajectories([traj], tmp_path)
    rec = _read_json(tmp_path / "by_conv" / "conv_repeat.json")[0]
    repeated_tools = [
        m for m in rec["messages"] if m.get("role") == "tool" and m.get("tool_call_id") == "0:update_memory"
    ]
    assert repeated_tools == [event1_tool, event2_tool]
