from __future__ import annotations

import json
from datetime import datetime

import pytest

from hexad_ocr import run_store


def test_folders_are_unique_timestamped_and_never_reused(tmp_path):
    clock = lambda: datetime(2026, 10, 14, 12, 0, 0)  # noqa: E731 (same second for all three)
    a = run_store.create_run(tmp_path, "qwen3_vl_8b", {"kind": "inference"}, {"x": 1}, clock=clock)
    b = run_store.create_run(tmp_path, "qwen3_vl_8b", {"kind": "inference"}, {"x": 2}, clock=clock)
    c = run_store.create_run(tmp_path, "qwen3_vl_8b", {"kind": "inference"}, {"x": 3}, clock=clock)
    assert [r.path.name for r in (a, b, c)] == ["20261014_120000", "20261014_120000_2", "20261014_120000_3"]
    assert a.run_id == "qwen3_vl_8b/20261014_120000"
    for r in (a, b, c):
        assert (r.path / "run.json").is_file() and (r.path / "config_snapshot.yaml").is_file()
        assert (r.path / "predictions").is_dir() and (r.path / "logs").is_dir()
    assert "x: 1" in (a.path / "config_snapshot.yaml").read_text()


def test_open_update_and_find(tmp_path):
    run = run_store.create_run(tmp_path, "m", {"kind": "inference", "exp_id": "e"}, {})
    run.update(status="completed")
    run.add_invocation(["main.py", "run"], {"commit": "abc"}, {"stage": "infer"})
    again = run_store.open_run(run.path)
    assert again.meta["status"] == "completed" and again.meta["invocations"][0]["stage"] == "infer"
    assert run_store.latest_run(tmp_path, lambda m: m.get("exp_id") == "e").path == run.path
    assert run_store.latest_run(tmp_path, lambda m: m.get("exp_id") == "other") is None
    with pytest.raises(FileNotFoundError):
        run_store.open_run(tmp_path / "m")


def test_timestamped_dir_never_overwrites(tmp_path):
    a, b = run_store.timestamped_dir(tmp_path, "comparison"), run_store.timestamped_dir(tmp_path, "comparison")
    assert a != b and a.is_dir() and b.is_dir()
    assert json.loads(json.dumps(str(a)))
