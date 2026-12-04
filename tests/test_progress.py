"""Tests for ``rl4memory/utils/progress.py``.

Covers:
- Disabled-by-default: every mutator is a no-op, snapshot()/format_line() report
  disabled (this is the SFT/RL safety contract).
- Lifecycle: enable -> task_started -> task_progress -> task_done produces correct
  tasks-done / running / events-in-flight counts and a sane format_line.
- task_progress is set-with-clamp: out-of-range / regressing values are bounded,
  never exceed total, never go backwards.
- ETA is "--" until a task completes, then throughput-based.
- task_done without a prior task_started still counts (reset->no_qa path).
- Thread-safety: concurrent mutators from many threads keep counts consistent.
- Heartbeat: logs at least once on a short interval and stop() is prompt + idempotent.
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from uni_mem.utils import progress
from uni_mem.utils.progress import ProgressTracker, _fmt_dur


@pytest.fixture(autouse=True)
def _reset_singleton():
    """Each test starts from a clean, disabled module singleton."""
    progress.reset()
    yield
    progress.reset()


# -- disabled-by-default ------------------------------------------------------

def test_disabled_by_default_is_noop():
    t = ProgressTracker()
    # All mutators must short-circuit before touching state.
    t.task_started("ep_1", 10, "convA")
    t.task_progress("ep_1", 5)
    t.task_done("ep_1")
    assert t.snapshot() is None
    assert t.format_line() == "[progress] (disabled)"


def test_module_singleton_disabled_by_default():
    # Fresh process / SFT / RL never call enable(): the global must be inert.
    assert progress.snapshot() is None
    progress.task_started("ep_x", 3, "c")
    progress.task_progress("ep_x", 1)
    progress.task_done("ep_x")
    assert progress.snapshot() is None


# -- lifecycle ----------------------------------------------------------------

def test_full_lifecycle_counts():
    t = ProgressTracker()
    t.enable(total_tasks=3)
    t.task_started("ep_1", total_events=4, conversation_id="c1")
    t.task_started("ep_2", total_events=6, conversation_id="c2")

    t.task_progress("ep_1", 2)
    t.task_progress("ep_2", 3)

    snap = t.snapshot()
    assert snap["total_tasks"] == 3
    assert snap["tasks_done"] == 0
    assert snap["running"] == 2
    assert snap["events_done"] == 5      # 2 + 3
    assert snap["events_total"] == 10    # 4 + 6

    t.task_done("ep_1")
    snap = t.snapshot()
    assert snap["tasks_done"] == 1
    assert snap["running"] == 1          # only ep_2 still in flight
    assert snap["events_done"] == 3      # ep_1 no longer counted as running
    assert snap["events_total"] == 6

    line = t.format_line()
    assert "tasks 1/3 done" in line
    assert "1 running" in line
    assert "events 3/6 in-flight" in line


def test_task_done_marks_all_events_complete():
    t = ProgressTracker()
    t.enable(1)
    t.task_started("ep_1", 5, "c")
    t.task_progress("ep_1", 2)
    t.task_done("ep_1")
    snap = t.snapshot()
    assert snap["tasks_done"] == 1
    assert snap["running"] == 0


# -- clamp / monotonic --------------------------------------------------------

def test_task_progress_clamps_to_total():
    t = ProgressTracker()
    t.enable(1)
    t.task_started("ep_1", 4, "c")
    t.task_progress("ep_1", 99)          # over total
    # one running task; its done is capped at total
    snap = t.snapshot()
    assert snap["events_done"] == 4
    assert snap["events_total"] == 4


def test_task_progress_never_regresses():
    t = ProgressTracker()
    t.enable(1)
    t.task_started("ep_1", 10, "c")
    t.task_progress("ep_1", 7)
    t.task_progress("ep_1", 3)           # stale/out-of-order lower value ignored
    assert t.snapshot()["events_done"] == 7


def test_task_progress_negative_floored():
    t = ProgressTracker()
    t.enable(1)
    t.task_started("ep_1", 10, "c")
    t.task_progress("ep_1", -5)
    assert t.snapshot()["events_done"] == 0


def test_task_progress_unknown_runid_ignored():
    t = ProgressTracker()
    t.enable(1)
    t.task_progress("never_started", 3)  # no task_started -> ignored
    assert t.snapshot()["events_done"] == 0
    assert t.snapshot()["running"] == 0


# -- ETA ----------------------------------------------------------------------

def test_eta_dashes_before_any_completion():
    t = ProgressTracker()
    t.enable(5)
    t.task_started("ep_1", 4, "c")
    assert "ETA --" in t.format_line()


def test_eta_present_after_completion():
    t = ProgressTracker()
    t.enable(4)
    t.task_started("ep_1", 4, "c")
    t.task_done("ep_1")
    # one of four done -> throughput-based ETA becomes a duration string
    line = t.format_line()
    assert "ETA ~" in line
    assert "tasks 1/4 done" in line


def test_task_done_without_started_still_counts():
    # reset->no_qa path: env finishes before registering events.
    t = ProgressTracker()
    t.enable(2)
    t.task_done("ep_noqa")
    snap = t.snapshot()
    assert snap["tasks_done"] == 1
    assert snap["running"] == 0


# -- duration formatting ------------------------------------------------------

@pytest.mark.parametrize("secs,expected", [
    (0, "00:00"),
    (5, "00:05"),
    (72, "01:12"),
    (3599, "59:59"),
    (3600, "1:00:00"),
    (3661, "1:01:01"),
    (-3, "00:00"),
])
def test_fmt_dur(secs, expected):
    assert _fmt_dur(secs) == expected


# -- thread safety ------------------------------------------------------------

def test_concurrent_mutators_consistent():
    t = ProgressTracker()
    n_tasks = 64
    t.enable(n_tasks)

    def worker(i: int):
        rid = f"ep_{i}"
        t.task_started(rid, total_events=10, conversation_id=f"c{i}")
        for d in range(1, 11):
            t.task_progress(rid, d)
        t.task_done(rid)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(worker, range(n_tasks)))

    snap = t.snapshot()
    assert snap["tasks_done"] == n_tasks
    assert snap["running"] == 0


# -- detail block (per-running-task lines) ------------------------------------

def test_format_block_lists_running_tasks_with_conv():
    t = ProgressTracker()
    t.enable(5)
    t.task_started("ep_1", 10, "DIA_042")
    t.task_started("ep_2", 8, "DIA_117")
    t.task_progress("ep_1", 3)
    t.task_progress("ep_2", 5)
    block = t.format_block()
    lines = block.splitlines()
    assert lines[0].startswith("[progress] tasks 0/5 done")
    # one detail line per running task, each carrying its conversation id + events
    assert any("conv=DIA_042" in line and "events 3/10" in line for line in lines[1:])
    assert any("conv=DIA_117" in line and "events 5/8" in line for line in lines[1:])


def test_format_block_excludes_finished_tasks():
    t = ProgressTracker()
    t.enable(2)
    t.task_started("ep_1", 4, "DONE_ONE")
    t.task_started("ep_2", 4, "STILL_RUN")
    t.task_done("ep_1")
    block = t.format_block()
    assert "DONE_ONE" not in block
    assert "STILL_RUN" in block


def test_format_block_caps_detail_lines():
    t = ProgressTracker()
    t.enable(50)
    for i in range(20):
        t.task_started(f"ep_{i}", 10, f"C{i}")
    block = t.format_block(max_detail=5)
    detail = [line for line in block.splitlines()[1:] if line.strip().startswith("- conv=")]
    assert len(detail) == 5
    assert "(+15 more running)" in block


def test_format_block_no_running_is_just_summary():
    t = ProgressTracker()
    t.enable(1)
    block = t.format_block()
    assert block.splitlines()[0].startswith("[progress]")
    assert "conv=" not in block


def test_format_block_disabled():
    t = ProgressTracker()
    assert t.format_block() == "[progress] (disabled)"


# -- heartbeat ----------------------------------------------------------------

def test_heartbeat_logs_and_stops(caplog):
    progress.enable(2)
    progress.task_started("ep_1", 4, "c")
    progress.task_progress("ep_1", 2)

    logger = logging.getLogger("test.progress.hb")
    logger.setLevel(logging.INFO)
    with caplog.at_level(logging.INFO, logger="test.progress.hb"):
        stop = progress.start_heartbeat(0.05, logger)
        time.sleep(0.18)   # ~3 intervals
        stop()
    # at least one heartbeat emitted, and it carries the running-task detail line
    msgs = [r.getMessage() for r in caplog.records]
    assert any("[progress]" in m for m in msgs)
    assert any("conv=c" in m and "events 2/4" in m for m in msgs)


def test_heartbeat_stop_idempotent():
    logger = logging.getLogger("test.progress.hb2")
    progress.enable(1)
    stop = progress.start_heartbeat(0.05, logger)
    stop()
    stop()  # second call must not raise


def test_heartbeat_thread_is_daemon_and_exits():
    logger = logging.getLogger("test.progress.hb3")
    progress.enable(1)
    before = {th.name for th in threading.enumerate()}
    assert "eval-progress" not in before
    stop = progress.start_heartbeat(0.05, logger)
    assert any(th.name == "eval-progress" and th.daemon for th in threading.enumerate())
    stop()
    time.sleep(0.1)
    assert all(th.name != "eval-progress" for th in threading.enumerate())
