"""Thread-safe progress tracker + heartbeat for the parallel eval rollout.

``run_eval`` drives many tasks (conversations) concurrently via
``AgentExecutionEngine``; each task ingests dialogue chunks then answers QA
pairs over several minutes. Per-task prints from parallel workers interleave
into noise, so instead the envs feed a single shared counter and a background
daemon thread logs a consolidated summary line every ``interval`` seconds,
followed by one detail line per currently-running task (sorted longest-running
first, so a stuck conversation floats to the top):

    [progress] tasks 8/50 done | 5 running | events 312/410 in-flight | elapsed 06:12 | ETA ~18:30
      - conv=DIA_042  events 31/55 | 05:01
      - conv=DIA_117  events 12/40 | 02:13
      ...

Critical contract: the tracker is a process-global singleton that is
**disabled by default**. Every mutator short-circuits on ``if not self._enabled``
before taking the lock, so the env instrumentation is a genuine zero-cost no-op
during SFT data generation and RL training (which never call ``enable``). Only
``run_eval`` flips it on. The lock makes the mutators safe to call from the
engine's env-worker threads (both envs report ``is_multithread_safe() == True``).
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

_logger = logging.getLogger(__name__)


class ProgressTracker:
    """Aggregate per-task event progress behind a single lock.

    State per ``run_id``: ``{"total": int, "done": int, "conv": str,
    "started": float, "finished": bool}``. ``done``/``total`` count *events*
    (ingest chunks + QA pairs); ``started`` is a ``time.monotonic()`` stamp used
    for per-task elapsed in the detail lines. Mutators are idempotent
    set-with-clamp so a stray or re-ordered call from a worker thread can never
    push a counter past its total or backwards.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._enabled = False
        self._total_tasks = 0
        self._start: float | None = None
        self._tasks: dict[str, dict[str, Any]] = {}

    # -- lifecycle -------------------------------------------------------

    def enable(self, total_tasks: int) -> None:
        """Arm the tracker for a run of ``total_tasks`` tasks and start the clock."""
        with self._lock:
            self._enabled = True
            self._total_tasks = int(total_tasks)
            self._start = time.monotonic()
            self._tasks = {}

    def reset(self) -> None:
        """Disable and clear all state (safe to call between runs / in tests)."""
        with self._lock:
            self._enabled = False
            self._total_tasks = 0
            self._start = None
            self._tasks = {}

    # -- env-side mutators (no-op fast path when disabled) ---------------

    def task_started(self, run_id: str | None, total_events: int, conversation_id: str = "") -> None:
        if not self._enabled or not run_id:
            return
        with self._lock:
            if not self._enabled:
                return
            self._tasks[run_id] = {
                "total": max(0, int(total_events)),
                "done": 0,
                "conv": str(conversation_id),
                "started": time.monotonic(),
                "finished": False,
            }

    def task_progress(self, run_id: str | None, done_events: int) -> None:
        if not self._enabled or not run_id:
            return
        with self._lock:
            if not self._enabled:
                return
            t = self._tasks.get(run_id)
            if t is None:
                return
            # set-with-clamp-and-monotonic: never exceed total, never regress.
            capped = min(max(0, int(done_events)), t["total"])
            if capped > t["done"]:
                t["done"] = capped

    def task_done(self, run_id: str | None) -> None:
        if not self._enabled or not run_id:
            return
        with self._lock:
            if not self._enabled:
                return
            t = self._tasks.get(run_id)
            if t is None:
                # Finished without a prior task_started (e.g. reset->no_qa path):
                # still count it so the tasks-done tally stays accurate.
                self._tasks[run_id] = {
                    "total": 0, "done": 0, "conv": "",
                    "started": time.monotonic(), "finished": True,
                }
                return
            t["finished"] = True
            t["done"] = t["total"]

    # -- readout ---------------------------------------------------------

    def snapshot(self) -> dict[str, Any] | None:
        """Return a consistent copy of the aggregate counters, or None if disabled."""
        with self._lock:
            if not self._enabled:
                return None
            now = time.monotonic()
            tasks_done = sum(1 for t in self._tasks.values() if t["finished"])
            running = [t for t in self._tasks.values() if not t["finished"]]
            return {
                "total_tasks": self._total_tasks,
                "tasks_done": tasks_done,
                "running": len(running),
                "events_done": sum(t["done"] for t in running),
                "events_total": sum(t["total"] for t in running),
                "elapsed": (now - self._start) if self._start is not None else 0.0,
                # Per-running-task detail for the heartbeat's expanded block,
                # longest-running first so a stuck conversation surfaces at the top.
                "running_tasks": [
                    {
                        "conv": t["conv"],
                        "done": t["done"],
                        "total": t["total"],
                        "elapsed": now - t["started"],
                    }
                    for t in sorted(running, key=lambda x: x["started"])
                ],
            }

    def format_line(self) -> str:
        snap = self.snapshot()
        if snap is None:
            return "[progress] (disabled)"
        elapsed = snap["elapsed"]
        done = snap["tasks_done"]
        total = snap["total_tasks"]
        # Throughput-based ETA over completed tasks; undefined until one lands.
        if done > 0:
            # A task may complete inside the clock's display resolution (or a
            # test may freeze monotonic time).  It still establishes progress,
            # so report a finite zero-duration ETA instead of reverting to the
            # pre-progress "--" sentinel.
            rate = done / max(elapsed, 1e-9)
            remaining = max(0, total - done)
            eta = f"~{_fmt_dur(remaining / rate)}" if rate > 0 else "--"
        else:
            eta = "--"
        return (
            f"[progress] tasks {done}/{total} done | "
            f"{snap['running']} running | "
            f"events {snap['events_done']}/{snap['events_total']} in-flight | "
            f"elapsed {_fmt_dur(elapsed)} | ETA {eta}"
        )

    def format_block(self, max_detail: int = 12) -> str:
        """Summary line plus one indented detail line per running task.

        Detail lines are sorted longest-running first (a stuck conversation
        floats to the top). At most ``max_detail`` are shown; the rest collapse
        into a ``(+N more)`` line so a wide ``--parallel`` can't flood the log.
        """
        snap = self.snapshot()
        if snap is None:
            return "[progress] (disabled)"
        lines = [self.format_line()]
        running = snap["running_tasks"]
        for t in running[:max_detail]:
            conv = t["conv"] or "?"
            lines.append(
                f"    - conv={conv}  events {t['done']}/{t['total']} | {_fmt_dur(t['elapsed'])}"
            )
        extra = len(running) - max_detail
        if extra > 0:
            lines.append(f"    - (+{extra} more running)")
        return "\n".join(lines)


def _fmt_dur(seconds: float) -> str:
    """Human mm:ss, or h:mm:ss past an hour."""
    s = int(max(0.0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


#: Public alias — callers outside this module (e.g. the SFT generator's
#: episode ticker) format elapsed times the same way the heartbeat does.
fmt_duration = _fmt_dur


# ---------------------------------------------------------- module singleton

_tracker = ProgressTracker()


def enable(total_tasks: int) -> None:
    _tracker.enable(total_tasks)


def reset() -> None:
    _tracker.reset()


def task_started(run_id: str | None, total_events: int, conversation_id: str = "") -> None:
    _tracker.task_started(run_id, total_events, conversation_id)


def task_progress(run_id: str | None, done_events: int) -> None:
    _tracker.task_progress(run_id, done_events)


def task_done(run_id: str | None) -> None:
    _tracker.task_done(run_id)


def snapshot() -> dict[str, Any] | None:
    return _tracker.snapshot()


def format_line() -> str:
    return _tracker.format_line()


def format_block(max_detail: int = 12) -> str:
    return _tracker.format_block(max_detail)


# ---------------------------------------------------------- heartbeat thread


class _Heartbeat:
    """Daemon thread logging ``format_block()`` every ``interval`` seconds.

    Uses ``Event.wait(interval)`` (interruptible) rather than ``time.sleep`` so
    ``stop()`` returns promptly. Waits *before* the first log so the opening
    line carries real counts instead of an empty warm-up snapshot.
    """

    def __init__(self, interval: float, logger: logging.Logger) -> None:
        self._interval = float(interval)
        self._logger = logger
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="eval-progress", daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self._logger.info(format_block())
            except Exception:  # noqa: BLE001 — a logging hiccup must not kill the heartbeat
                pass

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """Signal the thread to exit and join briefly. Idempotent."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def start_heartbeat(interval: float, logger: logging.Logger | None = None) -> Callable[[], None]:
    """Start the background heartbeat; return a stop handle to call in a finally."""
    hb = _Heartbeat(interval, logger or _logger)
    hb.start()
    return hb.stop
