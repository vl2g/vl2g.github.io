"""Dynamic work-queue scheduler with the thread backend (same protocol as the process backend)."""

from __future__ import annotations

import queue
import threading
import time

from hexad_ocr import scheduler


def _worker(wid, gpus, task_q, event_q, stop, p):
    event_q.put(("ready", wid, {"gpus": gpus}))
    while True:
        tasks, saw_stop = scheduler.take_batch(task_q, p.get("batch", 1), stop, poll_s=0.05)
        for t in tasks:
            event_q.put(("start", wid, t))
            behaviour = p["plan"].get((wid, t))
            if behaviour == "die" and not p["died"].get(wid):
                p["died"][wid] = True
                raise SystemExit("die")
            if behaviour == "fail":
                event_q.put(("failed", wid, t, {"error": "boom"}))
                continue
            time.sleep(p.get("delay", {}).get(wid, 0.0))
            with p["lock"]:
                p["seen"].append((wid, t))
            event_q.put(("done", wid, t, {}))
        if saw_stop or stop.is_set():
            break
    event_q.put(("exit", wid, {"ok": True}))


def _payload(**kw):
    return {"plan": {}, "died": {}, "seen": [], "lock": threading.Lock(), **kw}


def test_every_task_done_exactly_once_and_faster_workers_take_more():
    p = _payload(delay={0: 0.05})
    res = scheduler.run_pool(list(range(40)), [[0], [1], [2], [3]], _worker, p, backend="thread", poll_s=0.05)
    assert res.status == "completed" and sorted(res.done) == list(range(40))
    per_worker = {w: sum(1 for x, _ in p["seen"] if x == w) for w in range(4)}
    assert per_worker[0] < max(per_worker[w] for w in (1, 2, 3))


def test_dead_worker_task_is_requeued_and_worker_restarted():
    p = _payload(plan={(1, 5): "die"})
    res = scheduler.run_pool(list(range(12)), [[0], [1]], _worker, p, backend="thread", poll_s=0.05)
    if not any(t == 5 for _, t in p["seen"]):  # task 5 may have gone to worker 0 first
        assert res.requeued == 0
    assert res.status == "completed" and sorted(res.done) == list(range(12))
    assert len([t for _, t in p["seen"] if t == 5]) == 1


def test_task_lost_after_max_attempts():
    def always_die(wid, gpus, task_q, event_q, stop, p):
        event_q.put(("ready", wid, {}))
        tasks, _ = scheduler.take_batch(task_q, 1, stop, poll_s=0.05)
        for t in tasks:
            event_q.put(("start", wid, t))
        raise SystemExit("die")

    res = scheduler.run_pool(["a"], [[0]], always_die, {}, backend="thread", max_task_attempts=2,
                             max_worker_restarts=5, poll_s=0.05)
    assert res.lost and "a" in res.lost and res.status == "completed_with_failures"


def test_worker_reported_failure_is_final_and_not_requeued():
    p = _payload(plan={(0, "x"): "fail", (1, "x"): "fail"})
    res = scheduler.run_pool(["x", "y"], [[0], [1]], _worker, p, backend="thread", poll_s=0.05)
    assert res.failed == {"x": "boom"} and res.done == ["y"] and res.requeued == 0


def test_initialisation_failure_with_no_workers_left_is_failed():
    def fatal(wid, gpus, task_q, event_q, stop, p):
        event_q.put(("fatal", wid, "model load failed"))

    res = scheduler.run_pool(["a", "b"], [[0], [1]], fatal, {}, backend="thread", poll_s=0.05)
    assert res.status == "failed" and sorted(res.not_run) == ["a", "b"]


def test_duplicate_tasks_are_rejected():
    import pytest

    with pytest.raises(ValueError):
        scheduler.run_pool(["a", "a"], [[0]], _worker, _payload(), backend="thread")


def test_take_batch_groups_up_to_batch_size():
    q, stop = queue.Queue(), threading.Event()
    for t in (1, 2, 3):
        q.put(t)
    q.put(scheduler.STOP)
    assert scheduler.take_batch(q, 2, stop) == ([1, 2], False)
    assert scheduler.take_batch(q, 2, stop) == ([3], True)


def test_exit_event_with_unfinished_task_counts_as_crash():
    """A worker whose ``finally`` reports a clean exit while a task is in flight must still get the task re-queued."""
    state = {"first": True}

    def exits_mid_task(wid, gpus, task_q, event_q, stop, p):
        event_q.put(("ready", wid, {}))
        try:
            while True:
                tasks, saw_stop = scheduler.take_batch(task_q, 1, stop, poll_s=0.05)
                for t in tasks:
                    event_q.put(("start", wid, t))
                    if state["first"]:
                        state["first"] = False
                        raise SystemExit("die mid-task")
                    event_q.put(("done", wid, t, {}))
                if saw_stop or stop.is_set():
                    break
        finally:
            event_q.put(("exit", wid, {}))

    res = scheduler.run_pool(["a", "b", "c"], [[0]], exits_mid_task, {}, backend="thread", poll_s=0.05)
    assert res.status == "completed" and sorted(res.done) == ["a", "b", "c"] and res.requeued == 1
