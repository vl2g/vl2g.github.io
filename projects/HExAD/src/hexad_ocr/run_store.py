"""Run folders: one unique, never-overwritten folder per experiment run.

Layout::

    outputs/<model_name>/<YYYYMMDD_HHMMSS>/
        run.json                 identity + status + invocation history (atomically rewritten, never deleted)
        config_snapshot.yaml     exact effective configuration at creation
        predictions/             raw_predictions.jsonl (append-only), failures.jsonl
        logs/                    parent log, one log per worker, gpu_samples.jsonl
        runtime_stats.json       throughput, per-worker and per-GPU statistics (rewritten per invocation, history kept)
        eval/<post_fp8>-<eval_fp8>/   processed predictions, metrics, failed samples (one folder per evaluation setup)
        checkpoints/, merged/    training runs only

A new invocation always creates a new folder (a second within the same clock second gets a ``_2`` suffix).
Continuing an existing run requires its folder explicitly (``--resume <folder>``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from hexad_ocr.utils.io_utils import dump_json, dump_yaml

RUN_FILE = "run.json"
TERMINAL_OK = ("completed",)
STATUSES = ("created", "running", "completed", "completed_with_failures", "interrupted", "failed")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class RunFolder:
    path: Path
    meta: dict

    @property
    def run_id(self) -> str:
        """``<model_name>/<YYYYMMDD_HHMMSS>``: relative to the output root."""
        return f"{self.path.parent.name}/{self.path.name}"

    @property
    def predictions(self) -> Path:
        return self.path / "predictions"

    @property
    def raw_path(self) -> Path:
        return self.predictions / "raw_predictions.jsonl"

    @property
    def failures_path(self) -> Path:
        return self.predictions / "failures.jsonl"

    @property
    def logs(self) -> Path:
        return self.path / "logs"

    def eval_dir(self, post_fp: str, eval_fp: str) -> Path:
        return self.path / "eval" / f"{post_fp[:8]}-{eval_fp[:8]}"

    def save(self) -> None:
        self.meta["updated_at"] = _now()
        dump_json(self.meta, self.path / RUN_FILE)

    def update(self, **fields: Any) -> None:
        self.meta.update(fields)
        self.save()

    def add_invocation(self, command: list, git: dict, extra: Optional[dict] = None) -> None:
        self.meta.setdefault("invocations", []).append(
            {"ts": _now(), "pid": os.getpid(), "command": command, "git": git, **(extra or {})})
        self.save()


def create_run(output_root: Path, model_name: str, meta: dict, config_snapshot: dict,
               clock: Callable[[], datetime] = datetime.now) -> RunFolder:
    """Create ``outputs/<model_name>/<YYYYMMDD_HHMMSS>/`` atomically; never reuses an existing folder."""
    parent = Path(output_root) / model_name
    parent.mkdir(parents=True, exist_ok=True)
    stamp = clock().strftime("%Y%m%d_%H%M%S")
    for n in range(1, 1000):
        path = parent / (stamp if n == 1 else f"{stamp}_{n}")
        try:
            path.mkdir()  # atomic: fails if it exists (never overwrite)
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError(f"could not create a unique run folder under {parent}")
    for sub in ("predictions", "logs"):
        (path / sub).mkdir()
    dump_yaml(config_snapshot, path / "config_snapshot.yaml")
    run = RunFolder(path, {"run_id": f"{model_name}/{path.name}", "status": "created", "created_at": _now(), **meta})
    run.save()
    return run


def open_run(path) -> RunFolder:
    path = Path(path).resolve()
    meta_path = path / RUN_FILE
    if not meta_path.is_file():
        raise FileNotFoundError(f"{path} is not a run folder (no {RUN_FILE})")
    return RunFolder(path, json.loads(meta_path.read_text(encoding="utf-8")))


def find_runs(output_root: Path, predicate: Callable[[dict], bool] = lambda m: True) -> list:
    """All run folders (``outputs/*/*/run.json``) whose metadata satisfies ``predicate``, oldest first."""
    runs = []
    for meta_path in sorted(Path(output_root).glob(f"*/*/{RUN_FILE}")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if predicate(meta):
            runs.append(RunFolder(meta_path.parent, meta))
    return sorted(runs, key=lambda r: (r.meta.get("created_at", ""), r.path.name))


def latest_run(output_root: Path, predicate: Callable[[dict], bool]) -> Optional[RunFolder]:
    runs = find_runs(output_root, predicate)
    return runs[-1] if runs else None


def timestamped_dir(output_root: Path, name: str) -> Path:
    """``outputs/<name>/<YYYYMMDD_HHMMSS>/`` for comparison/selection/reference outputs (never overwritten)."""
    parent = Path(output_root) / name
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for n in range(1, 1000):
        path = parent / (stamp if n == 1 else f"{stamp}_{n}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise RuntimeError(f"could not create a unique folder under {parent}")
