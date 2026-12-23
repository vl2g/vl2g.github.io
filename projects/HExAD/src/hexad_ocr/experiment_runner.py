"""Experiment orchestration: run folders, 4-GPU dynamic inference, postprocessing, evaluation, selection, comparison.

Every new experiment run gets its own folder (``hexad_ocr/run_store.py``)::

    outputs/<model_name>/<YYYYMMDD_HHMMSS>/   run.json, config_snapshot.yaml, predictions/, logs/, runtime_stats.json,
                                             eval/<post_fp8>-<eval_fp8>/ (metrics), reference_train_prior/ inside eval
    outputs/comparison/<YYYYMMDD_HHMMSS>/    comparison.{csv,json,md}
    outputs/selection/<YYYYMMDD_HHMMSS>/     zero_shot_selection.json
    outputs/train_prior/<YYYYMMDD_HHMMSS>/   stand-alone no-vision reference rows
    outputs/audit/                           test_access.jsonl (append-only), test_lock.json

Inference: the parent (no CUDA) resolves a 4-GPU layout, then ``scheduler.run_pool`` starts one spawned worker per GPU
group; workers load the model once and pull whole answer sheets from a shared queue. A run is resumed only from its
folder (``--resume``); its inference fingerprint must match. Postprocessing and evaluation are CPU-only and never
re-run inference.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from hexad_ocr import evaluator, run_store, scheduler
from hexad_ocr.config import (
    ExperimentSpec,
    FullConfig,
    list_experiments,
    load_config,
    resolve_experiment,
    training_record,
    zero_shot_id,
)
from hexad_ocr.data_loader import build_dataset, build_reference, check_split_access, dataset_report, selection_tag
from hexad_ocr.inference import Prompt, load_prompt
from hexad_ocr.model_loader import ModelSource, estimate_weight_bytes, resolve_fine_tuned_source, resolve_zero_shot_source
from hexad_ocr.postprocessing import postprocess
from hexad_ocr.preprocessing import load_and_preprocess, profile_definition
from hexad_ocr.utils import gpu_utils
from hexad_ocr.utils.io_utils import append_jsonl, dump_json, dump_yaml, ensure_dir, iter_jsonl, read_csv, stable_hash, write_csv, write_jsonl

INFERENCE_CODE = ("src/hexad_ocr/preprocessing.py", "src/hexad_ocr/inference.py", "src/hexad_ocr/model_loader.py")
POSTPROCESS_CODE = ("src/hexad_ocr/postprocessing.py",)


class StaleCacheError(RuntimeError):
    pass


class IncompleteRunError(RuntimeError):
    pass


@dataclass
class RunContext:
    cfg: FullConfig
    logger: Any
    command: list
    final: bool = False
    allow_placeholder_prompt: bool = False
    unlock_test_reason: Optional[str] = None
    extra: dict = field(default_factory=dict)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def code_hash(project_root: Path, files: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for rel in files:
        digest.update(rel.encode())
        digest.update((project_root / rel).read_bytes())
    return digest.hexdigest()[:16]


def is_protected(ctx: RunContext, split: str) -> bool:
    return split in ctx.cfg.base.data.protected_splits


def git_clean_state(project_root: Path) -> tuple:
    """``(commit or None, porcelain status incl. untracked files)``; isolated so tests can substitute it."""
    def _git(*args: str) -> Optional[str]:
        try:
            return subprocess.run(["git", "-C", str(project_root), *args], capture_output=True, text=True,
                                  timeout=30, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    return _git("rev-parse", "HEAD"), _git("status", "--porcelain")


def guard_split(ctx: RunContext, split: str, stage: str, exp_id: Optional[str] = None, *,
                max_sheets: Optional[int] = None, sheet_ids: Optional[Sequence[str]] = None) -> None:
    """Test-split protection (REVIEW C4). The test split is used ONLY to compute final metrics:

    * ``--final`` is required;
    * only the complete split (no ``--max-sheets`` / ``--sheet-ids``);
    * only committed code (clean git tree, untracked files included; ``outputs/`` is git-ignored);
    * per-experiment settings lock (``check_test_lock``) where the settings are known.
    Every access is appended to ``outputs/audit/test_access.jsonl``.
    """
    from hexad_ocr.data_loader import ProtectedSplitError

    if ctx.unlock_test_reason is not None and not ctx.final:
        raise ProtectedSplitError("--unlock-test is only meaningful with --final")
    if not is_protected(ctx, split):
        return
    check_split_access([split], ctx.cfg.base.data.protected_splits, ctx.final)
    if max_sheets is not None or sheet_ids:
        raise ProtectedSplitError(f"Split '{split}' is evaluated only as a whole: --max-sheets/--sheet-ids are refused")
    commit, status = git_clean_state(ctx.cfg.project_root)
    if not commit:
        raise ProtectedSplitError("Test access requires the project to be a git repository with a commit")
    if status:
        raise ProtectedSplitError(f"Test access requires a clean git tree (commit or remove changes first):\n{status}")
    append_jsonl({"ts": now_iso(), "stage": stage, "experiment": exp_id, "split": split, "pid": os.getpid(),
                  "command": ctx.command, "git": {"commit": commit, "dirty": False},
                  "unlock_test_reason": ctx.unlock_test_reason},
                 ctx.cfg.output_root / "audit" / "test_access.jsonl")


def evaluation_hash(cfg: FullConfig) -> str:
    """Everything that changes metrics given fixed processed predictions."""
    return stable_hash({"evaluation": cfg.base.evaluation.model_dump(), "ground_truth": cfg.base.ground_truth.model_dump(),
                        "code": code_hash(cfg.project_root, ("src/hexad_ocr/evaluator.py", "src/hexad_ocr/data_loader.py"))})


def test_lock_precheck(ctx: RunContext, split: str, exp_id: str, settings: dict) -> None:
    """Read-only check BEFORE a new run folder is created: an experiment already run on a protected split may not get
    a second run (or changed settings) without ``--unlock-test``. ``check_test_lock`` records the access afterwards."""
    from hexad_ocr.data_loader import ProtectedSplitError

    path = ctx.cfg.output_root / "audit" / "test_lock.json"
    if not is_protected(ctx, split) or ctx.unlock_test_reason is not None or not path.is_file():
        return
    entry = json.loads(path.read_text(encoding="utf-8")).get(f"{exp_id}/{split}")
    if entry is not None:
        raise ProtectedSplitError(
            f"{exp_id} was already run on '{split}' (run folder {entry.get('run_dir')}, locked at {entry['locked_at']}). "
            "Test is used once, for final metrics only: resume that folder with --resume, or pass "
            "--unlock-test \"<reason>\" for a recorded re-run.")


def check_test_lock(ctx: RunContext, split: str, exp_id: str, stage: str, settings: dict,
                    run_dir: Optional[Path] = None) -> Optional[dict]:
    """One test run per experiment: the first access freezes its settings and run folder in
    ``outputs/audit/test_lock.json``.

    Same settings and same run folder later (resume, later stages) -> allowed. Different settings, or a NEW run folder
    for an experiment already run on test -> refused unless ``--unlock-test "<reason>"``; the reason is appended to the
    entry and reported in ``summary_metrics.json``. Returns the lock entry (None for unprotected splits)."""
    import fcntl

    from hexad_ocr.data_loader import ProtectedSplitError

    if not is_protected(ctx, split):
        return None
    path = ctx.cfg.output_root / "audit" / "test_lock.json"
    ensure_dir(path.parent)
    settings_hash = stable_hash(settings)
    commit, _ = git_clean_state(ctx.cfg.project_root)
    run_str = str(run_dir) if run_dir is not None else None
    with open(path.with_suffix(".lockfile"), "a+") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        try:
            lock = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            key = f"{exp_id}/{split}"
            entry = lock.get(key)
            if entry is None:
                entry = {"experiment": exp_id, "split": split, "locked_at": now_iso(), "first_stage": stage,
                         "git_commit": commit, "settings_hash": settings_hash, "settings": settings, "unlocks": [],
                         "run_dir": run_str}
                if ctx.unlock_test_reason is not None:
                    entry["unlocks"].append({"ts": now_iso(), "reason": ctx.unlock_test_reason, "stage": stage,
                                             "git_commit": commit, "note": "first access; nothing to unlock"})
            else:
                changed = sorted(k for k in set(settings) | set(entry["settings"])
                                 if settings.get(k) != entry["settings"].get(k))
                new_folder = run_str is not None and entry.get("run_dir") not in (None, run_str)
                if not changed and not new_folder:
                    return entry
                if ctx.unlock_test_reason is None:
                    what = (f"with different settings (changed: {changed})" if changed
                            else f"in another run folder ({entry.get('run_dir')}); resume that folder with --resume")
                    raise ProtectedSplitError(
                        f"{exp_id} was already run on '{split}' {what}; locked at {entry['locked_at']}, commit "
                        f"{entry['git_commit']}. Test is used once, for final metrics only. If a re-run is unavoidable, "
                        "pass --unlock-test \"<reason>\" (reported with the results).")
                entry["unlocks"].append({"ts": now_iso(), "reason": ctx.unlock_test_reason, "stage": stage,
                                         "git_commit": commit, "changed": changed,
                                         "previous_settings_hash": entry["settings_hash"],
                                         "previous_run_dir": entry.get("run_dir"), "run_dir": run_str})
                entry.update(settings_hash=settings_hash, settings=settings)
                if run_str is not None:
                    entry["run_dir"] = run_str
            lock[key] = entry
            dump_json(lock, path)
        finally:
            fcntl.flock(guard.fileno(), fcntl.LOCK_UN)
    ctx.logger.warning("test lock updated", extra={"event": "test_lock", "exp": exp_id, "split": split,
                                                   "unlocks": len(entry["unlocks"])})
    return entry


def experiment_test_settings(cfg: FullConfig, inference_fp: str) -> dict:
    return {"inference_fingerprint": inference_fp, "postprocess_fingerprint": postprocess_fingerprint(cfg),
            "evaluation_hash": evaluation_hash(cfg)}


# ------------------------------------------------------------------ identities
def model_source(cfg: FullConfig, spec: ExperimentSpec) -> ModelSource:
    if spec.kind == "zero_shot":
        return resolve_zero_shot_source(spec.entry, cfg.base.runtime.hf_cache_dir)
    return resolve_fine_tuned_source(training_record(cfg, spec.training_run), spec.entry)


def get_prompt(ctx: RunContext) -> Prompt:
    return load_prompt(ctx.cfg.project_root, ctx.cfg.base.prompt, ctx.cfg.base.data.sides, ctx.allow_placeholder_prompt)


def inference_fingerprint(cfg: FullConfig, spec: ExperimentSpec, source: ModelSource, prompt: Prompt) -> tuple:
    libs = gpu_utils.library_versions()
    payload = {
        "model": {k: source.identity[k] for k in ("kind", "hf_id", "revision", "architecture", "weights_fingerprint")},
        "prompt": {"version": prompt.version, "sha256": prompt.sha256, "template_sha256": prompt.template_sha256},
        "sides": list(cfg.base.data.sides),
        "image_input": cfg.base.image_input.model_dump(),
        "preprocessing": profile_definition(cfg.base.preprocessing, spec.preprocessing),
        "generation": cfg.base.generation.model_dump(),
        "batch_size": cfg.base.inference.batch_size,
        "dtype": cfg.base.runtime.dtype,
        "vision_dtype": cfg.base.runtime.vision_dtype,
        "attn_implementation": cfg.base.runtime.attn_implementation,
        "sdpa_enable_gqa": cfg.base.runtime.sdpa_enable_gqa,
        "code": code_hash(cfg.project_root, INFERENCE_CODE),
        "libraries": {k: libs.get(k) for k in ("torch", "transformers", "pillow", "opencv-python", "opencv-python-headless", "numpy")},
    }
    return stable_hash(payload), payload


def postprocess_fingerprint(cfg: FullConfig) -> str:
    return stable_hash({"postprocessing": cfg.base.postprocessing.model_dump(),
                        "output_schema": cfg.base.output_schema.model_dump(),
                        "code": code_hash(cfg.project_root, POSTPROCESS_CODE)})


def load_raw_records(pred_dir: Path, fingerprint: str) -> dict:
    """sheet_id -> first successful record with this fingerprint; foreign fingerprints are an error."""
    out = {}
    for line_no, rec in iter_jsonl(pred_dir / "raw_predictions.jsonl"):
        if rec is None:
            continue
        if rec.get("fingerprint") != fingerprint:
            raise StaleCacheError(f"{pred_dir}/raw_predictions.jsonl line {line_no} has a foreign fingerprint")
        if rec.get("status") == "ok":
            out.setdefault(rec["sheet_id"], rec)
    return out


# ------------------------------------------------------------------ 4-GPU layout and run folders
def gpu_inventory(cfg: FullConfig) -> list:
    """Snapshot of the 4 configured GPUs; raises unless all are present and idle. Isolated so tests can substitute it."""
    return gpu_utils.validate_gpus_idle(cfg.base.runtime, cfg.base.gpus)


def gpu_release_check(cfg: FullConfig) -> Optional[list]:
    """After an experiment: wait until every GPU is idle again (workers terminated, memory freed)."""
    return gpu_utils.wait_gpus_released(cfg.base.runtime, cfg.base.gpus)


def resolve_layout(cfg: FullConfig, source: ModelSource, purpose: str, strategy: Optional[str] = None) -> dict:
    """Validated GPU layout for one experiment on exactly the 4 configured GPUs (see ``gpu_utils.choose_layout``)."""
    g = cfg.base.gpus
    weights = estimate_weight_bytes(source, cfg.base.runtime)
    headroom = g.inference_headroom_gib * cfg.base.inference.batch_size if purpose == "inference" else g.training_headroom_gib
    snapshot = gpu_inventory(cfg)
    capacity = gpu_utils.per_gpu_capacity_gib(snapshot, g.per_gpu_reserve_gib)
    layout = gpu_utils.choose_layout(g.ids, g.groups_of_2, strategy or g.strategy, weights["gib"] + headroom, capacity)
    layout.update(purpose=purpose, weights=weights, headroom_gib=headroom, gpu_snapshot=snapshot,
                  precision={"dtype": cfg.base.runtime.dtype, "vision_dtype": cfg.base.runtime.vision_dtype,
                             "attn_implementation": cfg.base.runtime.attn_implementation,
                             "quantization": None, "cpu_offload": False})
    return layout


def selection_meta(split: str, max_sheets: Optional[int], sheet_ids: Optional[Sequence[str]]) -> dict:
    return {"split": split, "max_sheets": max_sheets, "sheet_ids": sorted(sheet_ids) if sheet_ids else None,
            "tag": selection_tag(split, max_sheets, sheet_ids)}


def _is_inference_run(meta: dict, exp_id: Optional[str] = None, tag: Optional[str] = None) -> bool:
    return (meta.get("kind") == "inference" and (exp_id is None or meta.get("exp_id") == exp_id)
            and (tag is None or (meta.get("selection") or {}).get("tag") == tag))


def open_or_create_inference_run(ctx: RunContext, spec: ExperimentSpec, split: str, max_sheets: Optional[int],
                                 sheet_ids: Optional[Sequence[str]], resume_dir: Optional[str]) -> tuple:
    """New run folder (default) or the explicitly given one; returns ``(run, fingerprint, payload, prompt)``."""
    cfg = ctx.cfg
    source, prompt = model_source(cfg, spec), get_prompt(ctx)
    fp, payload = inference_fingerprint(cfg, spec, source, prompt)
    sel = selection_meta(split, max_sheets, sheet_ids)
    if resume_dir is not None:
        run = run_store.open_run(resume_dir)
        m = run.meta
        if not _is_inference_run(m):
            raise ValueError(f"--resume {run.path} is not an inference run (kind={m.get('kind')})")
        if m["exp_id"] != spec.exp_id or m["selection"] != sel:
            raise ValueError(f"--resume {run.path} holds {m['exp_id']} on {m['selection']['tag']}, "
                             f"not {spec.exp_id} on {sel['tag']}")
        if m["fingerprint"] != fp:
            changed = sorted(k for k in payload if m["payload"].get(k) != payload[k])
            raise StaleCacheError(f"{run.path} was made with a different setup (changed: {changed}). A changed setup is "
                                  "a new experiment run: start one without --resume (old results stay untouched).")
        return run, fp, payload, prompt
    meta = {"kind": "inference", "exp_id": spec.exp_id, "model_name": spec.model_name,
            "experiment": {"kind": spec.kind, "model_key": spec.model_key, "preprocessing": spec.preprocessing,
                           "training_run": spec.training_run},
            "model": source.identity, "selection": sel, "fingerprint": fp, "payload": payload,
            "prompt": {"version": prompt.version, "sha256": prompt.sha256, "template_sha256": prompt.template_sha256,
                       "is_placeholder": prompt.is_placeholder},
            "precision": {"dtype": cfg.base.runtime.dtype, "vision_dtype": cfg.base.runtime.vision_dtype,
                          "quantization": None},
            "inference": cfg.base.inference.model_dump(), "gpus": cfg.base.gpus.model_dump(),
            "final": ctx.final, "git": gpu_utils.git_info(cfg.project_root)}
    snapshot = {**cfg.effective(), "command": ctx.command}
    run = run_store.create_run(cfg.output_root, spec.model_name, meta, snapshot)
    ctx.logger.info("run folder created", extra={"event": "run_created", "run": str(run.path), "exp": spec.exp_id})
    return run, fp, payload, prompt


def prediction_integrity(run, fp: str, selected_ids: Sequence[str]) -> dict:
    """Merge check of the shared append-only prediction file written by all workers."""
    from collections import Counter

    counts: Counter = Counter()
    foreign = corrupt = 0
    for _, rec in iter_jsonl(run.raw_path):
        if rec is None:
            corrupt += 1
        elif rec.get("fingerprint") != fp:
            foreign += 1
        elif rec.get("status") == "ok":
            counts[rec["sheet_id"]] += 1
    selected = set(selected_ids)
    return {"ok_records": sum(counts.values()), "unique_sheets": len(counts),
            "duplicate_sheets": sum(1 for v in counts.values() if v > 1),
            "duplicate_records": sum(v - 1 for v in counts.values() if v > 1),
            "foreign_fingerprint_records": foreign, "corrupt_lines": corrupt,
            "outside_selection": len(set(counts) - selected), "missing": len(selected - set(counts)),
            "selected": len(selected)}


def write_merged_predictions(run, fp: str, selected_ids: Sequence[str]) -> int:
    """``predictions/merged_predictions.jsonl``: exactly one record per sheet (the first successful one), in selection
    order. Derived from the append-only raw file (regenerated after every invocation of this run)."""
    raw = load_raw_records(run.predictions, fp)
    return write_jsonl([raw[s] for s in selected_ids if s in raw], run.predictions / "merged_predictions.jsonl")


def _append_runtime_stats(run, entry: dict) -> None:
    path = run.path / "runtime_stats.json"
    history = json.loads(path.read_text(encoding="utf-8"))["invocations"] if path.is_file() else []
    history.append(entry)
    dump_json({"latest": entry, "invocations": history}, path)


class GpuSampler:
    """Background nvidia-smi sampling (memory and utilisation per GPU) into ``logs/gpu_samples.jsonl``."""

    def __init__(self, cfg: FullConfig, path: Path, interval_s: float = 5.0):
        self.cfg, self.path, self.interval_s = cfg, path, interval_s
        self.peak_used: dict = {}
        self.util_sum: dict = {}
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="gpu-sampler", daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            rows = gpu_utils.nvidia_smi(self.cfg.base.runtime)
            if rows:
                rows = [r for r in rows if r["index"] in self.cfg.base.gpus.ids]
                self.samples += 1
                for r in rows:
                    i = str(r["index"])
                    self.peak_used[i] = max(self.peak_used.get(i, 0), r["memory_used_mib"])
                    self.util_sum[i] = self.util_sum.get(i, 0) + r["utilization_pct"]
                append_jsonl({"ts": now_iso(), "gpus": rows}, self.path)
            self._stop.wait(self.interval_s)

    def start(self) -> "GpuSampler":
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join(timeout=30)
        return {"samples": self.samples, "peak_memory_used_mib": self.peak_used,
                "mean_utilization_pct": {k: round(v / self.samples, 1) for k, v in self.util_sum.items()} if self.samples else {}}


# ------------------------------------------------------------------ inference (parent + workers)
def build_engine(ctx: RunContext, spec: ExperimentSpec, source: ModelSource, prompt: Prompt, n_gpus: int):
    """Isolated so tests can substitute a fake engine."""
    from hexad_ocr.inference import QwenVLEngine
    from hexad_ocr.model_loader import load_model

    loaded = load_model(source, spec.entry, ctx.cfg.base.runtime, ctx.cfg.base.image_input, n_gpus, ctx.logger)
    return QwenVLEngine(loaded, prompt, ctx.cfg.base)


def _is_oom(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def _release_gpu_memory() -> None:
    gc.collect()
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _record_failure(path: Path, fp: str, sheet_id: str, split: str, attempt: int, exc, *, final: bool, stage: str,
                    worker: Optional[int] = None) -> None:
    is_exc = isinstance(exc, BaseException)
    append_jsonl({"fingerprint": fp, "sheet_id": sheet_id, "split": split, "stage": stage, "attempt": attempt,
                  "final": final, "worker": worker, "error_type": type(exc).__name__ if is_exc else "WorkerFailure",
                  "error": str(exc)[:2000], "oom": _is_oom(exc) if is_exc else False,
                  "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-8000:] if is_exc else None,
                  "timestamp": now_iso()}, path)


def inference_worker(wid: int, gpus: list, task_q, event_q, stop, p: dict) -> None:
    """One model replica on ``gpus`` (physical IDs). Loads the model once, then pulls whole sheets until STOP."""
    from hexad_ocr.utils.logger import setup_logger

    if p["is_process"]:
        import faulthandler
        import signal as _signal

        faulthandler.register(_signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>` dumps all stacks

    cfg = load_config(p["config_dir"], p["project_root"])
    run = run_store.open_run(p["run_dir"])
    logger = setup_logger(f"hexad_ocr.worker{wid}", run.logs / f"worker{wid}.log.jsonl", cfg.base.project.log_level)
    ctx = RunContext(cfg, logger, p["command"], final=p["final"], allow_placeholder_prompt=p["allow_placeholder_prompt"])
    spec = resolve_experiment(cfg, p["exp_id"])
    preflight = None
    if p["is_process"]:
        gpu_utils.setup_runtime(cfg.base.runtime, gpus)  # CUDA_VISIBLE_DEVICES = this worker's GPUs, before torch
        gpu_utils.configure_torch(cfg.base.runtime, cfg.base.project.seed)
        preflight = gpu_utils.gpu_preflight(len(gpus))
    source, prompt = model_source(cfg, spec), get_prompt(ctx)
    fp, _ = inference_fingerprint(cfg, spec, source, prompt)
    if fp != p["fingerprint"]:
        event_q.put(("fatal", wid, f"inference fingerprint changed since the run started ({fp} != {p['fingerprint']})"))
        return
    sel = run.meta["selection"]
    index = build_dataset(cfg.base.data, cfg.base.ground_truth, [sel["split"]], load_ground_truth=False,
                          allow_protected=p["final"], max_sheets_per_split=sel["max_sheets"], sheet_ids=sel["sheet_ids"])
    sheets = {s.sheet_id: s for s in index.sheets}
    t0 = time.perf_counter()
    engine = build_engine(ctx, spec, source, prompt, len(gpus))
    load_s = round(time.perf_counter() - t0, 2)
    event_q.put(("ready", wid, {"gpus": gpus, "model_load_s": load_s, "preflight": preflight, "pid": os.getpid()}))
    logger.info("worker ready", extra={"event": "worker_ready", "worker": wid, "gpus": gpus, "load_s": load_s})
    rt, batch_size = cfg.base.runtime, cfg.base.inference.batch_size
    stats = {"gpus": gpus, "pid": os.getpid(), "model_load_s": load_s, "sheets": 0, "failed": 0, "generated_tokens": 0,
             "generate_s": 0.0, "batches": 0, "peak_memory_per_device_mib": {}}
    warmed = not rt.warmup
    try:
        while True:
            tasks, saw_stop = scheduler.take_batch(task_q, batch_size, stop)
            for sid in tasks:
                event_q.put(("start", wid, sid))
            prepared = []
            for sid in tasks:
                sheet = sheets.get(sid)
                try:
                    if sheet is None:
                        raise KeyError(f"sheet {sid} is not in the run's selection")
                    images, meta, load_img_s = load_and_preprocess(sheet.side_paths, cfg.base.preprocessing, spec.preprocessing)
                except Exception as exc:  # data failure: not retried
                    _record_failure(run.failures_path, fp, sid, sel["split"], 0, exc, final=True, stage="image_preparation", worker=wid)
                    stats["failed"] += 1
                    event_q.put(("failed", wid, sid, {"error": f"{type(exc).__name__}: {exc}"}))
                    continue
                prepared.append((sheet, images, meta, load_img_s))
            if prepared and not warmed:
                engine.generate(prepared[0][1], max_new_tokens=8)
                warmed = True
            outs = None
            if len(prepared) > 1:
                try:
                    outs = engine.generate_batch([x[1] for x in prepared])
                except Exception as exc:  # e.g. OOM on a large batch -> fall back to one sheet at a time
                    for sheet, *_ in prepared:
                        _record_failure(run.failures_path, fp, sheet.sheet_id, sel["split"], 0, exc, final=False,
                                        stage="batch", worker=wid)
                    exc = None
                    _release_gpu_memory()
            for k, (sheet, images, meta, load_img_s) in enumerate(prepared):
                out, attempts = (outs[k], 1) if outs else (None, 0)
                while out is None and attempts <= rt.max_retries:
                    attempts += 1
                    error = None
                    try:
                        out = engine.generate(images)
                    except Exception as exc:  # per-sample boundary: classify, record, retry
                        error = exc
                        _record_failure(run.failures_path, fp, sheet.sheet_id, sel["split"], attempts, exc,
                                        final=attempts > rt.max_retries, stage="inference", worker=wid)
                    if error is not None:
                        oom = _is_oom(error)
                        error = None  # drop the traceback before freeing memory
                        _release_gpu_memory()
                        logger.warning("sheet failed", extra={"event": "sheet_failed", "sheet_id": sheet.sheet_id,
                                                              "attempt": attempts, "oom": oom})
                        if attempts <= rt.max_retries:
                            time.sleep(rt.retry_backoff_s * attempts)
                if out is None:
                    stats["failed"] += 1
                    event_q.put(("failed", wid, sheet.sheet_id, {"error": "inference failed after retries"}))
                    continue
                image_meta = {side: {**meta[side], "model_grid_thw": grid, "model_pixels": px}
                              for (side, _), grid, px in zip(sheet.side_paths, out.image_grid_thw, out.model_pixels)}
                append_jsonl({
                    "fingerprint": fp, "exp_id": spec.exp_id, "split": sel["split"], "sheet_id": sheet.sheet_id,
                    "set_id": sheet.set_id, "status": "ok", "raw_text": out.text, "prompt_tokens": out.prompt_tokens,
                    "generated_tokens": out.generated_tokens, "hit_max_new_tokens": out.hit_max_new_tokens,
                    "inference_s": round(out.seconds, 4), "batch_size": getattr(out, "batch_size", 1),
                    "image_load_s": round(load_img_s, 4), "preprocess_s": round(sum(m["seconds"] for m in meta.values()), 4),
                    "image_meta": image_meta, "peak_memory": out.peak_memory, "attempts": attempts, "worker": wid,
                    "gpus": gpus, "run_id": run.run_id, "pid": os.getpid(), "timestamp": now_iso(),
                }, run.raw_path)
                stats["sheets"] += 1
                stats["generated_tokens"] += int(out.generated_tokens or 0)
                stats["generate_s"] += float(out.seconds or 0.0)
                for dev, m in ((out.peak_memory or {}).get("per_device") or {}).items():
                    key = str(gpus[int(dev)]) if int(dev) < len(gpus) else dev
                    stats["peak_memory_per_device_mib"][key] = max(stats["peak_memory_per_device_mib"].get(key, 0.0),
                                                                   m.get("reserved_mib", 0.0))
                event_q.put(("done", wid, sheet.sheet_id, {"s": round(out.seconds, 2), "tokens": out.generated_tokens}))
            if outs:
                stats["batches"] += 1
            if saw_stop or stop.is_set():
                break
    finally:
        engine = None
        _release_gpu_memory()
        stats["generate_s"] = round(stats["generate_s"], 2)
        event_q.put(("exit", wid, stats))


def run_inference(ctx: RunContext, spec: ExperimentSpec, split: str, *, max_sheets: Optional[int] = None,
                  sheet_ids: Optional[Sequence[str]] = None, resume_dir: Optional[str] = None,
                  strategy: Optional[str] = None) -> tuple:
    """Inference for ONE experiment on all 4 GPUs. Returns ``(run, info)``. The caller holds the GPU lock."""
    cfg, logger = ctx.cfg, ctx.logger
    guard_split(ctx, split, "infer", spec.exp_id, max_sheets=max_sheets, sheet_ids=sheet_ids)
    source = model_source(cfg, spec)
    # New run: GPUs and layout are validated BEFORE a run folder exists (a refused run leaves nothing behind).
    if resume_dir is None:
        new_fp, _ = inference_fingerprint(cfg, spec, source, get_prompt(ctx))
        test_lock_precheck(ctx, split, spec.exp_id, experiment_test_settings(cfg, new_fp))
    layout = resolve_layout(cfg, source, "inference", strategy) if resume_dir is None else None
    run, fp, _, prompt = open_or_create_inference_run(ctx, spec, split, max_sheets, sheet_ids, resume_dir)
    check_test_lock(ctx, split, spec.exp_id, "infer", experiment_test_settings(cfg, fp), run.path)
    index = build_dataset(cfg.base.data, cfg.base.ground_truth, [split], load_ground_truth=False,
                          allow_protected=ctx.final, max_sheets_per_split=max_sheets, sheet_ids=sheet_ids)
    selected = [s.sheet_id for s in index.sheets]
    done = set(load_raw_records(run.predictions, fp))
    pending = [s for s in selected if s not in done]  # failed sheets of earlier invocations are retried
    invocation = {"stage": "infer", "selected": len(selected), "already_done": len(set(selected) & done),
                  "pending": len(pending)}
    run.add_invocation(ctx.command, gpu_utils.git_info(cfg.project_root), invocation)
    logger.info("inference plan", extra={"event": "inference_plan", "exp": spec.exp_id, "run": str(run.path), **invocation})
    if not pending:
        integrity = prediction_integrity(run, fp, selected)
        write_merged_predictions(run, fp, selected)
        run.update(status="completed", integrity=integrity)
        return run, {"status": "completed", "pending": 0, "integrity": integrity}

    if layout is None:
        layout = resolve_layout(cfg, source, "inference", strategy)
    run.update(status="running", layout={k: v for k, v in layout.items() if k != "gpu_snapshot"})
    logger.info("gpu layout", extra={"event": "gpu_layout", "strategy": layout["strategy"], "groups": layout["groups"],
                                     "per_gpu_need_gib": layout["per_gpu_need_gib"]})
    payload = {"config_dir": str(cfg.config_dir), "project_root": str(cfg.project_root), "run_dir": str(run.path),
               "exp_id": spec.exp_id, "fingerprint": fp, "final": ctx.final, "command": ctx.command,
               "allow_placeholder_prompt": ctx.allow_placeholder_prompt,
               "is_process": cfg.base.inference.worker_backend == "process"}
    progress = {"done": 0}

    def on_event(ev):
        if ev[0] == "done":
            progress["done"] += 1
            logger.info("sheet done", extra={"event": "sheet_done", "sheet_id": ev[2], "worker": ev[1],
                                             "i": progress["done"], "n": len(pending), **(ev[3] or {})})
        elif ev[0] in ("fatal", "crash"):
            logger.error("worker error", extra={"event": f"worker_{ev[0]}", "worker": ev[1], "error": str(ev[2])[-1500:]})

    sampler = GpuSampler(cfg, run.logs / "gpu_samples.jsonl").start()
    started = time.time()
    try:
        result = scheduler.run_pool(pending, layout["groups"], inference_worker, payload,
                                    backend=cfg.base.inference.worker_backend,
                                    max_task_attempts=cfg.base.inference.max_task_attempts,
                                    max_worker_restarts=cfg.base.inference.max_worker_restarts,
                                    on_event=on_event, logger=logger)
    except BaseException as exc:
        run.update(status="failed", error="".join(traceback.format_exception_only(type(exc), exc)).strip())
        sampler.stop()
        raise
    gpu_stats = sampler.stop()
    for sid, reason in result.lost.items():  # worker died on every attempt (the worker could not record it)
        _record_failure(run.failures_path, fp, sid, split, 0, reason, final=True, stage="worker")
    integrity = prediction_integrity(run, fp, selected)
    write_merged_predictions(run, fp, selected)
    status = result.status
    if status == "completed" and integrity["missing"]:
        status = "completed_with_failures"
    wall = time.time() - started
    tokens = sum(w.get("exit", {}).get("generated_tokens", 0) for w in result.workers.values())
    stats = {"ts": now_iso(), "status": status, "layout": {k: v for k, v in layout.items() if k != "gpu_snapshot"},
             "gpu_snapshot_before": layout["gpu_snapshot"], "pending": len(pending), "completed": len(result.done),
             "failed": len(result.failed), "lost_with_worker": len(result.lost), "not_run": len(result.not_run),
             "requeued": result.requeued,
             "worker_restarts": result.restarts, "wall_s": round(wall, 1),
             "throughput_sheets_per_hour": round(3600 * len(result.done) / wall, 2) if wall > 0 else None,
             "throughput_generated_tokens_per_s": round(tokens / wall, 2) if wall > 0 else None,
             "workers": result.workers, "gpu_samples": gpu_stats, "batch_size": cfg.base.inference.batch_size,
             "integrity": integrity}
    _append_runtime_stats(run, stats)
    run.update(status=status, integrity=integrity, last_invocation_wall_s=round(wall, 1))
    logger.info("inference finished", extra={"event": "inference_finished", "status": status, "done": len(result.done),
                                             "failed": len(result.failed), "not_run": len(result.not_run),
                                             "wall_s": round(wall, 1), "run": str(run.path)})
    return run, {"status": status, "pending": len(pending), "integrity": integrity, "stats": stats}


# ------------------------------------------------------------- postprocessing / evaluation (CPU, from the run folder)
def _run_spec(cfg: FullConfig, run) -> tuple:
    m = run.meta
    if not _is_inference_run(m):
        raise ValueError(f"{run.path} is not an inference run")
    sel = m["selection"]
    return resolve_experiment(cfg, m["exp_id"]), sel["split"], sel["max_sheets"], sel["sheet_ids"]


def run_postprocess(ctx: RunContext, run, eval_dir: Optional[Path] = None) -> Path:
    """Fixed postprocessing of a run's predictions into a NEW ``eval/<YYYYMMDD_HHMMSS>/`` folder (never overwritten)."""
    cfg = ctx.cfg
    spec, split, max_sheets, sheet_ids = _run_spec(cfg, run)
    guard_split(ctx, split, "postprocess", spec.exp_id, max_sheets=max_sheets, sheet_ids=sheet_ids)
    fp = run.meta["fingerprint"]
    check_test_lock(ctx, split, spec.exp_id, "postprocess", experiment_test_settings(cfg, fp), run.path)
    raw = load_raw_records(run.predictions, fp)
    index = build_dataset(cfg.base.data, cfg.base.ground_truth, [split], load_ground_truth=False,
                          allow_protected=ctx.final, max_sheets_per_split=max_sheets, sheet_ids=sheet_ids)
    post_fp = postprocess_fingerprint(cfg)
    records = []
    for sheet in index.sheets:
        rec = raw.get(sheet.sheet_id)
        if rec is None:
            continue
        processed = postprocess(rec["raw_text"], cfg.base.postprocessing, cfg.base.output_schema)
        mem = rec.get("peak_memory") or {}
        records.append({
            "exp_id": spec.exp_id, "split": split, "sheet_id": sheet.sheet_id, "set_id": sheet.set_id,
            "raw_fingerprint": fp, "postprocess_fingerprint": post_fp, **processed.to_dict(),
            "hit_max_new_tokens": rec.get("hit_max_new_tokens"), "inference_s": rec.get("inference_s"),
            "preprocess_s": rec.get("preprocess_s"), "prompt_tokens": rec.get("prompt_tokens"),
            "generated_tokens": rec.get("generated_tokens"),
            "peak_allocated_mib": mem.get("total_allocated_mib"), "peak_reserved_mib": mem.get("total_reserved_mib"),
            "peak_device_reserved_mib": mem.get("max_device_reserved_mib"),
        })
    eval_dir = eval_dir or run_store.timestamped_dir(run.path, "eval")
    write_jsonl(records, eval_dir / "processed_predictions.jsonl")
    ctx.logger.info("postprocessed", extra={"event": "postprocessed", "exp": spec.exp_id, "eval_dir": str(eval_dir),
                                            "sheets": len(records), "selected": len(index.sheets)})
    return eval_dir


# ----------------------------------------------------------------- evaluation
SAMPLE_COLUMNS = [
    "exp_id", "split", "sheet_id", "set_id", "crr", "wrr", "cer", "wer", "ref_chars", "hyp_chars", "ref_words", "hyp_words",
    "char_sub", "char_del", "char_ins", "char_edits", "word_sub", "word_del", "word_ins", "word_edits",
    "empty_reference", "empty_hypothesis", "missing_prediction", "json_valid", "parse_mode", "error",
    "num_items", "num_answers_extracted", "recovery", "salvage_stopped_at_repetition", "hit_max_new_tokens",
    "prompt_tokens", "generated_tokens",
    "inference_s", "preprocess_s", "peak_allocated_mib", "peak_reserved_mib", "peak_device_reserved_mib",
    # language-prior diagnostics (evaluation-only, REVIEW C1)
    "nocopy_crr", "nocopy_wrr", "nocopy_cer", "nocopy_wer", "nocopy_char_edits", "nocopy_ref_chars", "nocopy_word_edits", "nocopy_ref_words",
    "nocopy_empty_reference", "copy_crr", "copy_wrr", "copy_cer", "copy_wer", "copy_char_edits", "copy_ref_chars", "copy_word_edits",
    "copy_ref_words", "copy_empty_reference", "copy_item_matched", "printed_copy_eligible", "printed_copy_hits",
    "printed_copy_exact_hits", "prior_eligible", "prior_hits", "prior_eligible_unanswered", "prior_hits_unanswered",
    "prior_question_mismatch",
]
REFERENCE_PRIOR_ID = "ref_train_prior"
FAILED_COLUMNS = ["sheet_id", "split", "stage", "error_type", "message"]


def run_evaluate(ctx: RunContext, run) -> dict:
    """Postprocess + evaluate a run into a NEW ``eval/<YYYYMMDD_HHMMSS>/`` folder; returns the summary."""
    cfg = ctx.cfg
    spec, split, max_sheets, sheet_ids = _run_spec(cfg, run)
    guard_split(ctx, split, "evaluate", spec.exp_id, max_sheets=max_sheets, sheet_ids=sheet_ids)
    tag = selection_tag(split, max_sheets, sheet_ids)
    fp, post_fp = run.meta["fingerprint"], postprocess_fingerprint(cfg)
    test_lock = check_test_lock(ctx, split, spec.exp_id, "evaluate", experiment_test_settings(cfg, fp), run.path)
    out_dir = run_postprocess(ctx, run)
    processed = {}
    for _, rec in iter_jsonl(out_dir / "processed_predictions.jsonl"):
        if rec is not None:
            processed[rec["sheet_id"]] = rec

    index = build_dataset(cfg.base.data, cfg.base.ground_truth, [split], load_ground_truth=True,
                          allow_protected=ctx.final, max_sheets_per_split=max_sheets, sheet_ids=sheet_ids)
    failed_rows = [{"sheet_id": i.sheet_id, "split": i.split, "stage": i.stage, "error_type": i.error_type,
                    "message": i.message} for i in index.issues]
    final_failures = _final_inference_failures(run.failures_path, fp)
    norm = cfg.base.evaluation.normalization
    prior = train_prior_table(ctx)
    diag_args = (prior["table"], cfg.base.evaluation.diagnostics, norm, cfg.base.ground_truth.empty_answer_tokens)
    rows, missing = [], []
    for sheet in index.sheets:
        rec = processed.get(sheet.sheet_id)
        ref = evaluator.normalize_for_eval(build_reference(sheet.answers, cfg.base.ground_truth.empty_answer_tokens, " "), norm)
        hyp = evaluator.normalize_for_eval(rec["hypothesis"], norm) if rec else ""
        if rec is None:
            missing.append(sheet.sheet_id)
            fail = final_failures.get(sheet.sheet_id)
            failed_rows.append({"sheet_id": sheet.sheet_id, "split": split, "stage": fail["stage"] if fail else "inference",
                                "error_type": fail["error_type"] if fail else "missing_prediction",
                                "message": fail["error"] if fail else "no raw prediction in cache (not run yet?)"})
        elif rec["recovery"] != "strict":
            kind = {"repaired": "json_repaired", "salvaged": "json_salvaged"}.get(rec["recovery"], "unrecoverable_output")
            failed_rows.append({"sheet_id": sheet.sheet_id, "split": split, "stage": "postprocessing",
                                "error_type": kind, "message": f"{rec['error']}; recovered items={rec['num_items']}"
                                                              f"; repairs={rec.get('repairs')}"})
        row = {"exp_id": spec.exp_id, "split": split, "sheet_id": sheet.sheet_id, "set_id": sheet.set_id,
               "missing_prediction": rec is None, "json_valid": bool(rec and rec["json_valid"]),
               **{k: (rec or {}).get(k) for k in ("parse_mode", "error", "num_items", "num_answers_extracted",
                                                  "recovery", "salvage_stopped_at_repetition",
                                                  "hit_max_new_tokens", "prompt_tokens", "generated_tokens",
                                                  "inference_s", "preprocess_s", "peak_allocated_mib",
                                                  "peak_reserved_mib", "peak_device_reserved_mib")},
               **evaluator.sheet_metrics(ref, hyp),
               **evaluator.sheet_diagnostics(sheet.qa, sheet.set_id, rec["items"] if rec else [],
                                             *diag_args)}
        rows.append(row)

    write_csv(failed_rows, out_dir / "failed_samples.csv", FAILED_COLUMNS)
    if missing and cfg.base.evaluation.require_complete:
        raise IncompleteRunError(f"{len(missing)}/{len(index.sheets)} selected sheets have no prediction "
                                 f"(e.g. {missing[:5]}); see {out_dir / 'failed_samples.csv'}. Finish `infer` first.")
    write_csv(rows, out_dir / "sample_metrics.csv", SAMPLE_COLUMNS)
    write_question_reports(ctx, index.sheets, {
        sid: rec["items"] for sid, rec in processed.items()
    }, out_dir)
    write_prior_reference(ctx, split, tag, index, prior, out_dir / "reference_train_prior")
    source = model_source(cfg, spec)
    summary = {
        "experiment": {"exp_id": spec.exp_id, "kind": spec.kind, "model_key": spec.model_key,
                       "preprocessing": spec.preprocessing, "training_run": spec.training_run},
        "run_tag": tag, "split": split, "final": ctx.final, "evaluated_at": now_iso(),
        "metric_definitions": evaluator.METRIC_DEFINITIONS,
        "results": evaluator.summarize(rows, cfg.base.evaluation.bootstrap),
        "coverage": {"selected": len(index.sheets), "evaluated": len(rows), "with_prediction": len(rows) - len(missing),
                     "missing_prediction": len(missing), "data_issues": dataset_report(index)},
        "model": source.identity,
        "prompt": run.meta["payload"].get("prompt"),
        "fingerprints": {"inference": fp, "postprocessing": post_fp},
        "run": {"run_id": run.run_id, "path": str(run.path), "status": run.meta.get("status"),
                "layout": run.meta.get("layout"), "integrity": run.meta.get("integrity"),
                "invocations": run.meta.get("invocations", [])},
        "runtime_stats": _latest_runtime_stats(run),
        "environment_evaluation": gpu_utils.environment_info(),
        "git": gpu_utils.git_info(cfg.project_root),
        "seed": cfg.base.project.seed,
    }
    summary["prompt_is_placeholder"] = bool(run.meta["prompt"].get("is_placeholder"))
    summary["test_lock"] = test_lock
    dump_json(summary, out_dir / "summary_metrics.json")
    dump_yaml({**cfg.effective(), "experiment": summary["experiment"], "run_tag": tag,
               "fingerprints": summary["fingerprints"], "inference_payload": run.meta["payload"],
               "command": ctx.command, "git": summary["git"]}, out_dir / "experiment_config.yaml")
    block = summary["results"].get(split, {})
    ctx.logger.info("evaluated", extra={"event": "evaluated", "exp": spec.exp_id, "tag": tag,
                                        **{k: block.get(k) for k in ("num_sheets", "macro_crr", "macro_wrr", "corpus_crr",
                                                                     "corpus_wrr", "json_validity_rate")}})
    run.meta.setdefault("evaluations", []).append(
        {"path": str(out_dir.relative_to(run.path)), "evaluated_at": summary["evaluated_at"], "final": ctx.final,
         "fingerprints": summary["fingerprints"],
         "headline": {k: block.get(k) for k in ("num_sheets", "macro_crr", "macro_wrr", "corpus_crr", "corpus_wrr")}})
    run.save()
    summary["eval_dir"] = str(out_dir)
    return summary


def write_question_reports(ctx: RunContext, sheets, predictions: dict, out_dir: Path) -> None:
    """Additive question reports; primary sheet scores and historical diagnostics stay untouched."""
    cfg = ctx.cfg
    rows = [
        row for sheet in sheets
        for row in evaluator.question_metrics(
            sheet, predictions.get(sheet.sheet_id, []), cfg.base.evaluation.normalization,
            cfg.base.ground_truth.empty_answer_tokens, cfg.base.postprocessing.empty_answer_tokens,
        )
    ]
    write_csv(rows, out_dir / "question_sample_metrics.csv", evaluator.QUESTION_SAMPLE_COLUMNS)
    summary = evaluator.summarize_questions(rows)
    write_csv([r for r in summary if r["alignment"] == "strict_position"],
              out_dir / "question_metrics.csv", evaluator.QUESTION_SUMMARY_COLUMNS)
    write_csv([r for r in summary if r["alignment"] == "question_text_matched"],
              out_dir / "question_matched_diagnostics.csv", evaluator.QUESTION_SUMMARY_COLUMNS)
    dump_json(evaluator.QUESTION_DEFINITIONS, out_dir / "question_metric_definitions.json")


def train_prior_table(ctx: RunContext) -> dict:
    """Modal answer per (set, question index) from the TRAIN split only (cached per process)."""
    if "train_prior" not in ctx.extra:
        cfg = ctx.cfg
        diag, norm = cfg.base.evaluation.diagnostics, cfg.base.evaluation.normalization
        source = build_dataset(cfg.base.data, cfg.base.ground_truth, [diag.prior_source_split], load_ground_truth=True)
        table = evaluator.build_prior_table(source.sheets, cfg.base.ground_truth.empty_answer_tokens, norm)
        ctx.extra["train_prior"] = {"table": table, "source_split": diag.prior_source_split,
                                    "source_sheets": len(source.sheets),
                                    "source_sheet_ids": {s.sheet_id for s in source.sheets},
                                    "table_hash": stable_hash(table)}
    return ctx.extra["train_prior"]


def write_prior_reference(ctx: RunContext, split: str, tag: str, index, prior: dict, out_dir: Path) -> dict:
    """No-vision reference row for this run tag: the train-prior answers scored like a model's output."""
    cfg = ctx.cfg
    norm, na = cfg.base.evaluation.normalization, cfg.base.ground_truth.empty_answer_tokens
    diag_args = (prior["table"], cfg.base.evaluation.diagnostics, norm, na)
    rows = []
    for sheet in index.sheets:
        items = evaluator.prior_items(prior["table"], sheet.set_id, len(sheet.qa))
        ref = evaluator.normalize_for_eval(build_reference(sheet.answers, na, " "), norm)
        hyp = evaluator.normalize_for_eval(" ".join(it["answer"] for it in items if it["answer"]), norm)
        rows.append({"exp_id": REFERENCE_PRIOR_ID, "split": split, "sheet_id": sheet.sheet_id, "set_id": sheet.set_id,
                     "missing_prediction": False, "json_valid": True, "recovery": "strict", "num_items": len(items),
                     "num_answers_extracted": sum(1 for it in items if it["answer"]),
                     **evaluator.sheet_metrics(ref, hyp),
                     **evaluator.sheet_diagnostics(sheet.qa, sheet.set_id, items, *diag_args)})
    test_lock = check_test_lock(ctx, split, REFERENCE_PRIOR_ID, "reference",
                                {"prior_table_hash": prior["table_hash"], "evaluation_hash": evaluation_hash(cfg)})
    write_csv(rows, out_dir / "sample_metrics.csv", SAMPLE_COLUMNS)
    write_question_reports(ctx, index.sheets, {
        sheet.sheet_id: evaluator.prior_items(prior["table"], sheet.set_id, len(sheet.qa))
        for sheet in index.sheets
    }, out_dir)
    in_sample = bool(prior["source_sheet_ids"] & {s.sheet_id for s in index.sheets})
    summary = {
        "experiment": {"exp_id": REFERENCE_PRIOR_ID, "kind": "reference", "model_key": "train_prior",
                       "preprocessing": "-", "training_run": None},
        "run_tag": tag, "split": split, "final": ctx.final, "evaluated_at": now_iso(),
        "definition": evaluator.DIAGNOSTIC_DEFINITIONS["train_prior_reference"],
        "prior": {"source_split": prior["source_split"], "source_sheets": prior["source_sheets"],
                  "entries": len(prior["table"]), "table_hash": prior["table_hash"],
                  "in_sample": in_sample},
        "metric_definitions": evaluator.METRIC_DEFINITIONS,
        "results": evaluator.summarize(rows, cfg.base.evaluation.bootstrap),
        "git": gpu_utils.git_info(cfg.project_root),
        "test_lock": test_lock,
    }
    dump_json(summary, out_dir / "summary_metrics.json")
    dump_json(prior["table"], out_dir / "prior_table.json")
    if in_sample:
        ctx.logger.warning("train prior evaluated on its own source sheets (in-sample)",
                           extra={"event": "prior_in_sample", "tag": tag})
    return summary


def _latest_runtime_stats(run) -> Optional[dict]:
    path = run.path / "runtime_stats.json"
    return json.loads(path.read_text(encoding="utf-8"))["latest"] if path.is_file() else None


def _final_inference_failures(path: Path, fp: str) -> dict:
    out = {}
    for _, rec in iter_jsonl(path):
        if rec and rec.get("fingerprint") == fp and rec.get("final"):
            out[rec["sheet_id"]] = rec
    return out


def run_reference(ctx: RunContext, split: str, *, max_sheets: Optional[int], sheet_ids: Optional[Sequence[str]]) -> tuple:
    """Stand-alone no-vision reference row into ``outputs/train_prior/<YYYYMMDD_HHMMSS>/``."""
    cfg = ctx.cfg
    guard_split(ctx, split, "reference", REFERENCE_PRIOR_ID, max_sheets=max_sheets, sheet_ids=sheet_ids)
    index = build_dataset(cfg.base.data, cfg.base.ground_truth, [split], load_ground_truth=True,
                          allow_protected=ctx.final, max_sheets_per_split=max_sheets, sheet_ids=sheet_ids)
    out_dir = run_store.timestamped_dir(cfg.output_root, "train_prior")
    summary = write_prior_reference(ctx, split, selection_tag(split, max_sheets, sheet_ids), index,
                                    train_prior_table(ctx), out_dir)
    return out_dir, summary["results"][split]


# ------------------------------------------------------------ selection / comparison
def latest_evaluated_run(cfg: FullConfig, exp_id: str, tag: str, final: bool = False) -> Optional[tuple]:
    """Most recent completed run of ``exp_id`` on selection ``tag`` with an evaluation -> ``(run, eval_dir)``."""
    def ok(m: dict) -> bool:
        return (_is_inference_run(m, exp_id, tag) and m.get("status") == "completed"
                and any(e.get("final", False) == final or not final for e in m.get("evaluations", [])))

    run = run_store.latest_run(cfg.output_root, ok)
    if run is None:
        return None
    evals = [e for e in run.meta["evaluations"] if e.get("final", False) == final or not final]
    return run, run.path / evals[-1]["path"]


def select_model(ctx: RunContext) -> dict:
    """Zero-shot model with the best validation CRR (never test) -> ``outputs/selection/<YYYYMMDD_HHMMSS>/``."""
    cfg = ctx.cfg
    sel = cfg.experiments.model_selection
    tag = sel.split  # require_full_split: only complete, uncapped validation runs
    table, missing = [], []
    for m in cfg.experiments.zero_shot.models:
        exp_id = zero_shot_id(m, sel.preprocessing)
        found = latest_evaluated_run(cfg, exp_id, tag)
        if found is None:
            missing.append(exp_id)
            continue
        run, eval_dir = found
        summary = json.loads((eval_dir / "summary_metrics.json").read_text(encoding="utf-8"))
        block = summary["results"][sel.split]
        table.append({"model_key": m, "exp_id": exp_id, "params_billion": cfg.models.models[m].params_billion,
                      "run": str(run.path), "eval_dir": str(eval_dir), sel.metric: block[sel.metric],
                      **{k: block[k] for k in ("macro_crr", "corpus_crr", "macro_wrr", "macro_cer")},
                      "json_validity_rate": block["json_validity_rate"], "num_sheets": block["num_sheets"],
                      "ci95": block["ci95"][sel.metric], "prompt_is_placeholder": summary.get("prompt_is_placeholder")})
    if missing:
        raise IncompleteRunError(f"Selection needs a completed, evaluated full-{tag} run of every zero-shot "
                                 f"{sel.preprocessing} experiment; missing {missing}")
    sign = -1 if sel.metric in evaluator.HIGHER_IS_BETTER else 1
    ranked = sorted(table, key=lambda r: (sign * r[sel.metric], r["params_billion"], r["model_key"]))
    result = {"selected_model": ranked[0]["model_key"],
              "criterion": {"split": sel.split, "run_tag": tag, "preprocessing": sel.preprocessing, "metric": sel.metric,
                            "direction": "higher is better" if sign < 0 else "lower is better",
                            "tie_breaker": "fewer parameters"},
              "ranking": ranked, "created_at": now_iso(), "git": gpu_utils.git_info(cfg.project_root)}
    out_dir = run_store.timestamped_dir(cfg.output_root, "selection")
    dump_json(result, out_dir / "zero_shot_selection.json")
    result["path"] = str(out_dir / "zero_shot_selection.json")
    ctx.logger.info("model selected", extra={"event": "model_selected", "model": result["selected_model"],
                                             sel.metric: ranked[0][sel.metric], "path": result["path"]})
    return result


def latest_selection(cfg: FullConfig) -> Optional[Path]:
    files = sorted((cfg.output_root / "selection").glob("*/zero_shot_selection.json"))
    return files[-1] if files else None


def _load_sample_rows(path: Path) -> list:
    rows = []
    for r in read_csv(path):
        row = dict(r)
        for k in ("crr", "wrr", "cer", "wer"):
            row[k] = float(r[k]) if r.get(k, "") != "" else None
        for k in ("char_edits", "ref_chars", "word_edits", "ref_words"):
            row[k] = int(r[k])
        row["empty_reference"] = r["empty_reference"] == "True"
        rows.append(row)
    return rows


def compare(ctx: RunContext, split: str, *, max_sheets: Optional[int] = None, sheet_ids: Optional[Sequence[str]] = None,
            runs: Optional[Sequence[str]] = None) -> tuple:
    """Experiment table for one selection (latest evaluated run per experiment, or explicit ``runs``) + the train-prior
    reference row + paired differences (P1 - P0, fine-tuned - zero-shot, experiment - train prior).
    Written to a new ``outputs/comparison/<YYYYMMDD_HHMMSS>/``."""
    cfg = ctx.cfg
    guard_split(ctx, split, "compare", max_sheets=max_sheets, sheet_ids=sheet_ids)
    tag = selection_tag(split, max_sheets, sheet_ids)
    specs = list_experiments(cfg)
    chosen: dict = {}
    if runs:
        for path in runs:
            run = run_store.open_run(path)
            if not run.meta.get("evaluations") or run.meta["selection"]["tag"] != tag:
                raise ValueError(f"{run.path}: not evaluated on {tag}")
            chosen[run.meta["exp_id"]] = (run, run.path / run.meta["evaluations"][-1]["path"])
    else:
        for spec in specs:
            found = latest_evaluated_run(cfg, spec.exp_id, tag, final=ctx.final and is_protected(ctx, split))
            if found is not None:
                chosen[spec.exp_id] = found
    by_id = {s.exp_id: s for s in specs}
    entries = []
    if chosen:
        first_eval = next(iter(chosen.values()))[1]
        if (first_eval / "reference_train_prior" / "summary_metrics.json").is_file():
            entries.append((REFERENCE_PRIOR_ID, "reference", "train_prior", "-", first_eval / "reference_train_prior", None))
    for exp_id, (run, eval_dir) in chosen.items():
        spec = by_id.get(exp_id)
        entries.append((exp_id, spec.kind if spec else run.meta["experiment"]["kind"],
                        spec.model_key if spec else run.meta["experiment"]["model_key"],
                        spec.preprocessing if spec else run.meta["experiment"]["preprocessing"], eval_dir, run))
    table, samples = [], {}
    for exp_id, kind, model_key, preprocessing, eval_dir, run in entries:
        summary = json.loads((eval_dir / "summary_metrics.json").read_text(encoding="utf-8"))
        block = summary["results"][split]
        samples[exp_id] = _load_sample_rows(eval_dir / "sample_metrics.csv")
        rs = (run and _latest_runtime_stats(run)) or {}
        table.append({"exp_id": exp_id, "kind": kind, "model_key": model_key, "preprocessing": preprocessing,
                      **{k: v for k, v in evaluator.headline(block).items() if k != "ci95"},
                      **{f"{k}_ci95": block["ci95"][k] for k in evaluator.RATE_KEYS},
                      **_diagnostic_columns(block),
                      "gpu_strategy": ((run and run.meta.get("layout")) or {}).get("strategy"),
                      "throughput_sheets_per_hour": rs.get("throughput_sheets_per_hour"),
                      "run_dir": str(run.path) if run else None, "eval_dir": str(eval_dir),
                      "prior_in_sample": (summary.get("prior") or {}).get("in_sample"),
                      "prompt_is_placeholder": summary.get("prompt_is_placeholder")})
    paired = []
    boot = cfg.base.evaluation.bootstrap
    for spec in specs:
        partner = spec.exp_id[:-2] + "P1"
        if spec.preprocessing == "P0" and spec.exp_id in samples and partner in samples:
            paired.append({"comparison": "P1_minus_P0", "a": spec.exp_id, "b": partner,
                           **evaluator.paired_difference(samples[spec.exp_id], samples[partner], boot)})
    for spec in specs:
        zs = zero_shot_id(spec.model_key, spec.preprocessing)
        if spec.kind == "fine_tuned" and zs in samples and spec.exp_id in samples:
            paired.append({"comparison": "fine_tuned_minus_zero_shot", "a": zs, "b": spec.exp_id,
                           **evaluator.paired_difference(samples[zs], samples[spec.exp_id], boot)})
    if REFERENCE_PRIOR_ID in samples:
        for spec in specs:
            if spec.exp_id in samples:
                paired.append({"comparison": "minus_train_prior", "a": REFERENCE_PRIOR_ID, "b": spec.exp_id,
                               **evaluator.paired_difference(samples[REFERENCE_PRIOR_ID], samples[spec.exp_id], boot)})
    out_dir = run_store.timestamped_dir(cfg.output_root, "comparison")
    columns = ["exp_id", "kind", "model_key", "preprocessing", "num_sheets",
               *[c for k in evaluator.RATE_KEYS for c in (k, f"{k}_ci95")], "json_validity_rate",
               "num_hit_max_new_tokens", "num_repaired", "num_salvaged", "num_unrecoverable", "inference_s_mean",
               "peak_gpu_mem_mib", "gpu_strategy", "throughput_sheets_per_hour", *DIAGNOSTIC_COLUMNS,
               "prior_in_sample", "prompt_is_placeholder", "run_dir", "eval_dir"]
    write_csv(table, out_dir / "comparison.csv", columns)
    result = {"run_tag": tag, "split": split, "experiments": table, "paired": paired, "created_at": now_iso()}
    dump_json(result, out_dir / "comparison.json")
    (out_dir / "comparison.md").write_text(_markdown_table(table, paired), encoding="utf-8")
    return out_dir, result


DIAGNOSTIC_COLUMNS = ["nocopy_macro_crr", "nocopy_corpus_crr", "copy_macro_crr", "copy_corpus_crr",
                      "printed_copy_rate", "printed_copy_n", "prior_answer_rate", "prior_answer_n",
                      "prior_answer_rate_unanswered", "prior_answer_rate_answered_differently"]


def _diagnostic_columns(block: dict) -> dict:
    d = block.get("diagnostics")
    if not d:
        return {k: None for k in DIAGNOSTIC_COLUMNS}
    v, pc, pa = d["views"], d["printed_copy"], d["prior_answer"]
    return {"nocopy_macro_crr": v["excluding_copy_questions"]["macro_crr"],
            "nocopy_corpus_crr": v["excluding_copy_questions"]["corpus_crr"],
            "copy_macro_crr": v["copy_questions_only"]["macro_crr"],
            "copy_corpus_crr": v["copy_questions_only"]["corpus_crr"],
            "printed_copy_rate": pc["rate"], "printed_copy_n": pc["n"],
            "prior_answer_rate": pa["rate"], "prior_answer_n": pa["n"],
            "prior_answer_rate_unanswered": pa["unanswered"]["rate"],
            "prior_answer_rate_answered_differently": pa["answered_differently"]["rate"]}


def _fmt(v: Any, pct: bool = True) -> str:
    """``pct=True``: a fraction shown as %; ``pct=False``: the value as is (CRR/WRR are already %)."""
    if v is None:
        return "-"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x, pct) for x in v) + "]"
    return f"{100 * v:.2f}" if pct else f"{v:.2f}"


def _markdown_table(table: list, paired: list) -> str:
    lines = ["| Experiment | Kind | P | Sheets | Macro CRR % (95% CI) | Macro WRR % | Corpus CRR % | Corpus WRR % | "
             "Macro CER % | JSON valid % | Repaired / salvaged / lost | Loops | s/sheet | Sheets/h | GPU layout |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        lines.append(f"| {r['exp_id']} | {r['kind']} | {r['preprocessing']} | {r['num_sheets']} | "
                     f"{_fmt(r['macro_crr'], False)} {_fmt(r['macro_crr_ci95'], False)} | {_fmt(r['macro_wrr'], False)} | "
                     f"{_fmt(r['corpus_crr'], False)} | {_fmt(r['corpus_wrr'], False)} | {_fmt(r['macro_cer'])} | "
                     f"{_fmt(r['json_validity_rate'])} | {r['num_repaired']} / {r['num_salvaged']} / {r['num_unrecoverable']} | "
                     f"{r['num_hit_max_new_tokens']} | {_fmt(r['inference_s_mean'], False)} | "
                     f"{_fmt(r['throughput_sheets_per_hour'], False)} | {r['gpu_strategy'] or '-'} |")
    lines += ["", "Language-prior diagnostics (evaluation-only; see README):", "",
              "| Experiment | Macro CRR % excl. copy Qs | Macro CRR % copy Qs only | Printed-copy rate % (n) | "
              "Prior-answer rate % (n) | on unanswered % | on answered-differently % |",
              "|---|---|---|---|---|---|---|"]
    for r in table:
        lines.append(f"| {r['exp_id']} | {_fmt(r['nocopy_macro_crr'], False)} | {_fmt(r['copy_macro_crr'], False)} | "
                     f"{_fmt(r['printed_copy_rate'])} ({r['printed_copy_n']}) | {_fmt(r['prior_answer_rate'])} "
                     f"({r['prior_answer_n']}) | {_fmt(r['prior_answer_rate_unanswered'])} | "
                     f"{_fmt(r['prior_answer_rate_answered_differently'])} |")
    if any(r.get("prior_in_sample") for r in table):
        lines += ["", "**Note: the train-prior row is in-sample on this tag (evaluated on its own train sheets).**"]
    if paired:
        lines += ["", "| Comparison | A | B | Sheets | dMacro CRR pts (95% CI) | dCorpus CRR pts (95% CI) | dMacro WRR pts |",
                  "|---|---|---|---|---|---|---|"]
        for p in paired:
            lines.append(f"| {p['comparison']} | {p['a']} | {p['b']} | {p['num_common_sheets']} | "
                         f"{_fmt(p['macro_crr']['diff'], False)} {_fmt(p['macro_crr'].get('ci'), False)} | "
                         f"{_fmt(p['corpus_crr']['diff'], False)} {_fmt(p['corpus_crr'].get('ci'), False)} | "
                         f"{_fmt(p['macro_wrr']['diff'], False)} |")
    if any(r.get("prompt_is_placeholder") for r in table):
        lines += ["", "**WARNING: placeholder prompt — numbers are smoke-test only.**"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------ sequential execution (one VLM experiment at a time)
def _refusals() -> tuple:
    from hexad_ocr.data_loader import ProtectedSplitError
    from hexad_ocr.inference import PromptError

    return (ProtectedSplitError, PromptError, StaleCacheError, gpu_utils.GpuAllocationError, ValueError, FileNotFoundError)


REFUSALS = _refusals()


def run_experiment(ctx: RunContext, spec: ExperimentSpec, split: str, *, max_sheets: Optional[int] = None,
                   sheet_ids: Optional[Sequence[str]] = None, resume_dir: Optional[str] = None,
                   strategy: Optional[str] = None, evaluate: bool = True) -> dict:
    """Inference (+ evaluation) for one experiment. Caller holds the GPU lock. Failures keep the run folder."""
    outcome = {"exp_id": spec.exp_id, "split": split, "run_dir": None, "status": "failed", "eval_dir": None}
    try:
        run, info = run_inference(ctx, spec, split, max_sheets=max_sheets, sheet_ids=sheet_ids,
                                  resume_dir=resume_dir, strategy=strategy)
        outcome.update(run_dir=str(run.path), status=info["status"])
        if evaluate:
            summary = run_evaluate(ctx, run)
            block = summary["results"][split]
            outcome.update(eval_dir=summary["eval_dir"],
                           **{k: block.get(k) for k in ("num_sheets", "macro_crr", "macro_wrr", "corpus_crr", "corpus_wrr",
                                                        "json_validity_rate")})
    except IncompleteRunError as exc:
        outcome["error"] = str(exc)
        outcome["status"] = "incomplete"
    except REFUSALS:
        raise  # configuration / protection refusals stop the whole command (exit code 2)
    except Exception as exc:  # runtime failure of one experiment: keep its run folder and logs, continue with the next
        outcome["error"] = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        ctx.logger.error("experiment failed", extra={"event": "experiment_failed", "exp": spec.exp_id,
                                                     "error": outcome["error"], "traceback": traceback.format_exc()[-4000:]})
    return outcome


def run_sequence(ctx: RunContext, jobs: Sequence[dict], *, strategy: Optional[str] = None,
                 record_path: Optional[Path] = None, stop_on_failure: bool = False) -> list:
    """Run experiments strictly one after another on the 4 GPUs. Between experiments, GPU memory must be released
    (workers are terminated by the scheduler; ``gpu_release_check`` verifies via nvidia-smi)."""
    outcomes = []
    for k, job in enumerate(jobs):
        if k > 0:
            gpu_release_check(ctx.cfg)
        ctx.logger.info("experiment start", extra={"event": "experiment_start", "i": k + 1, "n": len(jobs),
                                                   "exp": job["spec"].exp_id, "split": job["split"]})
        outcome = run_experiment(ctx, job["spec"], job["split"], max_sheets=job.get("max_sheets"),
                                 sheet_ids=job.get("sheet_ids"), resume_dir=job.get("resume_dir"), strategy=strategy,
                                 evaluate=job.get("evaluate", True))
        outcomes.append(outcome)
        if record_path is not None:
            dump_json({"updated_at": now_iso(), "jobs": [
                {"exp_id": j["spec"].exp_id, "split": j["split"], "max_sheets": j.get("max_sheets")} for j in jobs],
                "outcomes": outcomes}, record_path)
        if stop_on_failure and outcome["status"] not in ("completed",):
            break
    if jobs:
        gpu_release_check(ctx.cfg)
    return outcomes


def queue_jobs(cfg: FullConfig, items, expand) -> list:
    jobs = []
    for item in items:
        for spec in expand(cfg, [item.experiments]):
            jobs.append({"spec": spec, "split": item.split, "max_sheets": item.max_sheets})
    return jobs


def validate_data(ctx: RunContext) -> dict:
    """Train/val fully validated (GT parsed). Test: only with --final, and files only (labels never read)."""
    cfg = ctx.cfg
    dev = build_dataset(cfg.base.data, cfg.base.ground_truth, ["train", "val"], load_ground_truth=True, logger=ctx.logger)
    if ctx.final:
        guard_split(ctx, "test", "validate_data_files_only")
        test = build_dataset(cfg.base.data, cfg.base.ground_truth, ["test"], load_ground_truth=False, allow_protected=True)
        test_report = dataset_report(test)
    else:
        test, test_report = None, "not checked: the test split is touched only with --final"
    report = {"dev": dataset_report(dev), "test_files_only": test_report,
              "issues": [i.__dict__ for i in dev.issues + (test.issues if test else [])]}
    qa_counts: dict = {}
    for s in dev.sheets:
        qa_counts[len(s.qa)] = qa_counts.get(len(s.qa), 0) + 1
    report["dev_questions_per_sheet"] = qa_counts
    ids = {}
    for s in dev.sheets + (test.sheets if test else []):
        if s.sheet_id in ids and ids[s.sheet_id] != s.split:
            report.setdefault("cross_split_ids", []).append(s.sheet_id)
        ids[s.sheet_id] = s.split
    if cfg.base.data.image_manifest:
        by_hash: dict = {}
        for r in read_csv(cfg.base.data.image_manifest):
            if r["split"] in cfg.base.data.protected_splits and not ctx.final:
                continue  # test image metadata is touched only with --final
            by_hash.setdefault(r["sha256"], set()).add((r["sheet_id"], r["split"]))
        dups = {h: sorted(v) for h, v in by_hash.items() if len({x[0] for x in v}) > 1}
        report["duplicate_image_hashes_across_sheets"] = len(dups)
        report["duplicate_examples"] = list(dups.values())[:10]
    out_dir = run_store.timestamped_dir(cfg.output_root, "data_validation")
    dump_json(report, out_dir / "data_report.json")
    report["path"] = str(out_dir / "data_report.json")
    return report
