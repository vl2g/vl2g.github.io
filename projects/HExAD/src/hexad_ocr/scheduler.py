"""Dynamic work-queue scheduler: one worker per GPU group, whole answer sheets as tasks.

The parent never touches CUDA. It puts every pending sheet ID into a shared queue; each worker (one per GPU group,
spawned with its own ``CUDA_VISIBLE_DEVICES``) loads the model once and pulls the next sheet (or up to ``batch_size``
sheets) when it is free, so faster replicas take more work. A task is a sheet ID, so Side-A and Side-B always travel
together.

Worker protocol (events on ``event_q``)::

    ("ready", wid, info)          model loaded
    ("start", wid, task)          task taken
    ("done", wid, task, info)     prediction written
    ("failed", wid, task, info)   final failure inside the worker (after its own retries)
    ("fatal", wid, error)         initialisation failed (e.g. model load); worker exits
    ("crash", wid, error)         unexpected exception; worker exits
    ("exit", wid, stats)          clean exit after the stop sentinel

The parent re-queues the in-flight tasks of a worker that crashed or died (up to ``max_task_attempts`` per task),
restarts it (up to ``max_worker_restarts``), and stops cleanly on SIGTERM/SIGINT (workers finish their current task).
``backend="thread"`` runs the same protocol in threads (tests; no CUDA isolation).
"""

from __future__ import annotations

import queue as queue_mod
import signal
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

STOP = None  # sentinel


@dataclass
class PoolResult:
    status: str                               # completed | completed_with_failures | interrupted | failed
    done: list = field(default_factory=list)  # tasks with a written prediction, in completion order
    failed: dict = field(default_factory=dict)  # task -> reason (final; reported by the worker itself)
    lost: dict = field(default_factory=dict)    # task -> reason (its worker died on every attempt)
    not_run: list = field(default_factory=list)
    workers: dict = field(default_factory=dict)  # wid -> stats
    restarts: int = 0
    requeued: int = 0
    wall_s: float = 0.0
    events: list = field(default_factory=list)  # compact event log (no payloads)


def take_batch(task_q, batch_size: int, stop, poll_s: float = 0.5) -> tuple:
    """Block for one task, then take up to ``batch_size - 1`` more without waiting.

    Returns ``(tasks, saw_stop)``; ``saw_stop`` means the STOP sentinel was received (process the batch, then exit).
    """
    tasks = []
    while not tasks:
        if stop.is_set():
            return [], True
        try:
            item = task_q.get(timeout=poll_s)
        except queue_mod.Empty:
            continue
        if item is STOP:
            return [], True
        tasks.append(item)
    while len(tasks) < batch_size:
        try:
            item = task_q.get_nowait()
        except queue_mod.Empty:
            break
        if item is STOP:
            return tasks, True
        tasks.append(item)
    return tasks, False


def _worker_main(target: Callable, wid: int, gpus: list, task_q, event_q, stop, payload: Any, is_process: bool) -> None:
    if is_process:
        # The parent coordinates shutdown: Ctrl-C goes to the parent only; SIGTERM -> finish current task, then exit.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        target(wid, gpus, task_q, event_q, stop, payload)
    except BaseException as exc:  # report, never hang the parent
        event_q.put(("crash", wid, "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-6000:]))


class _Worker:
    def __init__(self, wid: int, gpus: list, handle):
        self.wid, self.gpus, self.handle = wid, gpus, handle
        self.in_flight: set = set()
        self.exited = False
        self.ready = False
        self.stats: dict = {"gpus": gpus, "done": 0, "failed": 0, "restarts": 0}

    def alive(self) -> bool:
        return self.handle.is_alive()


def run_pool(tasks: Sequence, groups: Sequence[Sequence[int]], target: Callable, payload: Any, *,
             backend: str = "process", max_task_attempts: int = 3, max_worker_restarts: int = 2,
             on_event: Optional[Callable] = None, logger=None, poll_s: float = 1.0,
             shutdown_grace_s: float = 900.0) -> PoolResult:
    started = time.time()
    if backend == "process":
        import multiprocessing as mp

        mpctx = mp.get_context("spawn")  # never fork a process that may hold CUDA/threads
        task_q, event_q, stop = mpctx.Queue(), mpctx.Queue(), mpctx.Event()

        def spawn(wid, gpus):
            proc = mpctx.Process(target=_worker_main, args=(target, wid, list(gpus), task_q, event_q, stop, payload, True),
                                 name=f"vlm-worker-{wid}", daemon=False)
            proc.start()
            return proc
    elif backend == "thread":
        task_q, event_q, stop = queue_mod.Queue(), queue_mod.Queue(), threading.Event()

        def spawn(wid, gpus):
            th = threading.Thread(target=_worker_main, args=(target, wid, list(gpus), task_q, event_q, stop, payload, False),
                                  name=f"vlm-worker-{wid}", daemon=True)
            th.start()
            return th
    else:
        raise ValueError(f"unknown backend {backend!r}")

    result = PoolResult(status="completed")
    outstanding = list(dict.fromkeys(tasks))
    if len(outstanding) != len(tasks):
        raise ValueError("duplicate tasks")
    outstanding_set = set(outstanding)
    attempts: Counter = Counter()
    for t in outstanding:
        task_q.put(t)

    interrupted = {"flag": False}
    old_handlers = {}
    if threading.current_thread() is threading.main_thread():
        def _on_signal(signum, _frame):
            interrupted["flag"] = True
            stop.set()
            if logger:
                logger.warning("stop requested; workers finish their current sheet", extra={"event": "stop", "signal": signum})
        for sig in (signal.SIGTERM, signal.SIGINT):
            old_handlers[sig] = signal.signal(sig, _on_signal)

    workers = {wid: _Worker(wid, list(g), spawn(wid, g)) for wid, g in enumerate(groups)}

    def log(kind, wid, task=None):
        result.events.append({"t": round(time.time() - started, 3), "event": kind, "worker": wid, "task": task})

    def settle_dead(w: _Worker, reason: str) -> None:
        """Re-queue (or fail) the in-flight tasks of a dead worker; maybe restart it."""
        for task in sorted(w.in_flight):
            attempts[task] += 1
            if attempts[task] < max_task_attempts and not stop.is_set():
                task_q.put(task)
                result.requeued += 1
                log("requeued", w.wid, task)
            else:
                result.lost[task] = f"worker {w.wid} died while processing ({reason}); attempts={attempts[task]}"
                outstanding_set.discard(task)
        w.in_flight.clear()
        if outstanding_set and not stop.is_set() and w.stats["restarts"] < max_worker_restarts and w.ready:
            w.stats["restarts"] += 1
            result.restarts += 1
            w.handle = spawn(w.wid, w.gpus)
            w.exited = False
            log("restarted", w.wid)
        else:
            w.exited = True

    try:
        while outstanding_set:
            try:
                ev = event_q.get(timeout=poll_s)
            except queue_mod.Empty:
                ev = None
            if ev is not None:
                kind, wid = ev[0], ev[1]
                w = workers[wid]
                if kind == "ready":
                    w.ready = True
                    w.stats["ready"] = ev[2]
                elif kind == "start":
                    w.in_flight.add(ev[2])
                elif kind in ("done", "failed"):
                    task, info = ev[2], ev[3]
                    w.in_flight.discard(task)
                    if task in outstanding_set:
                        outstanding_set.discard(task)
                        if kind == "done":
                            result.done.append(task)
                            w.stats["done"] += 1
                        else:
                            result.failed[task] = info.get("error") if isinstance(info, dict) else str(info)
                            w.stats["failed"] += 1
                elif kind in ("fatal", "crash"):
                    # Recorded only: death is decided by liveness below (a late event may belong to a previous
                    # incarnation of a restarted worker).
                    w.stats.setdefault("errors", []).append(str(ev[2])[-2000:])
                elif kind == "exit" and not w.in_flight:
                    w.stats["exit"] = ev[2]
                    w.exited = True
                elif kind == "exit":  # exited (e.g. from a ``finally``) with unfinished tasks: settled as a death
                    w.stats["exit"] = ev[2]
                log(kind, wid, ev[2] if kind in ("start", "done", "failed") else None)
                if on_event is not None:
                    on_event(ev)
            for w in workers.values():
                if not w.exited and not w.alive():
                    reason = "initialisation failed" if not w.ready else (
                        f"died (exit code {getattr(w.handle, 'exitcode', None)}): "
                        + (w.stats.get("errors") or ["no error reported"])[-1][-300:])
                    log("dead", w.wid)
                    settle_dead(w, reason)
            if all(w.exited for w in workers.values()) and outstanding_set:
                break  # nobody left to do the work
            if stop.is_set() and all(not w.in_flight for w in workers.values()):
                break
    finally:
        stop_requested = stop.is_set()
        for _ in workers:
            task_q.put(STOP)
        deadline = time.time() + shutdown_grace_s
        for w in workers.values():
            w.handle.join(timeout=max(0.0, deadline - time.time()))
        for w in workers.values():
            if w.alive() and hasattr(w.handle, "terminate"):
                w.handle.terminate()
                w.handle.join(timeout=30)
                if w.alive() and hasattr(w.handle, "kill"):
                    w.handle.kill()
                    w.handle.join(timeout=30)
        # drain late events (stats from clean exits, results that raced the stop)
        while True:
            try:
                ev = event_q.get_nowait()
            except queue_mod.Empty:
                break
            except (EOFError, OSError):
                break
            if ev[0] == "done" and ev[2] in outstanding_set:
                outstanding_set.discard(ev[2])
                result.done.append(ev[2])
                workers[ev[1]].stats["done"] += 1
            elif ev[0] == "exit":
                workers[ev[1]].stats["exit"] = ev[2]
            if on_event is not None:
                on_event(ev)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)

    result.not_run = [t for t in outstanding if t in outstanding_set and t not in result.failed and t not in result.lost]
    result.workers = {wid: w.stats for wid, w in workers.items()}
    result.wall_s = round(time.time() - started, 2)
    if interrupted["flag"] or (stop_requested and result.not_run):
        result.status = "interrupted"
    elif result.not_run:
        result.status = "failed"
    elif result.failed or result.lost:
        result.status = "completed_with_failures"
    return result
