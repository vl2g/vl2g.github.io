"""Shared fixtures: a tiny synthetic HExAD dataset, a test config directory and a fake engine (no GPU)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hexad_ocr import experiment_runner as runner  # noqa: E402
from hexad_ocr.inference import GenerationOutput  # noqa: E402
from hexad_ocr.postprocessing import target_json  # noqa: E402

SPLITS = {"train": ["T1", "T2", "T3"], "val": ["V1", "V2", "V3", "V4"], "test": ["X1", "X2"]}
PRINTED_COPY = "राम घर जाता है।"
QUESTIONS = ["प्रश्न एक?", "प्रश्न दो?", f"इन वाक्यों को अपनी लिखावट में लिखिए- {PRINTED_COPY}"]


def set_of(sheet_id: str) -> str:
    for ids in SPLITS.values():
        if sheet_id in ids:
            return f"S{1 + ids.index(sheet_id) % 2}"
    raise KeyError(sheet_id)


PRIOR_Q1 = {"S1": "उत्तर T1", "S2": "उत्तर T2"}  # modal train answer of Q1 per set (S1 tie T1/T3 -> smallest)


def answers_for(sheet_id: str) -> list:
    return [f"उत्तर {sheet_id}", "na", "राम एक लड़का है"]


def make_dataset(root: Path) -> dict:
    image_root, gt_root = root / "df_model", root / "gt"
    rows = []
    width_of = {}
    for split, ids in SPLITS.items():
        (image_root / split).mkdir(parents=True)
        (gt_root / split).mkdir(parents=True)
        for k, sid in enumerate(ids):
            width = 60 + 10 * len(width_of)  # unique width identifies the sheet to the fake engine
            width_of[width] = sid
            for side in "AB":
                arr = np.full((48, width, 3), 255, np.uint8)
                arr[10:12, 5:width - 5] = 0
                Image.fromarray(arr).save(image_root / split / f"{sid}{side}.jpg", quality=95)
            gt = [{"question": q, "answer": a} for q, a in zip(QUESTIONS, answers_for(sid))]
            (gt_root / split / f"{sid}.json").write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")
            rows.append(f"{set_of(sid)},{sid},{split}")
    (image_root / "sheet_manifest.csv").write_text("set_id,sheet_id,split\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return {"image_root": image_root, "gt_root": gt_root, "width_of": width_of}


def make_fake_snapshot(cache: Path, hf_id: str, revision: str, arch: str) -> None:
    snap = cache / f"models--{hf_id.replace('/', '--')}" / "snapshots" / revision
    blobs = cache / f"models--{hf_id.replace('/', '--')}" / "blobs"
    snap.mkdir(parents=True)
    blobs.mkdir(parents=True, exist_ok=True)
    blob = blobs / (revision[:8] * 8)
    blob.write_bytes(b"weights")
    os.symlink(blob, snap / "model.safetensors")
    (snap / "config.json").write_text(json.dumps({"architectures": [arch]}))


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = make_dataset(tmp_path / "data")
    cache = tmp_path / "hf"
    make_fake_snapshot(cache, "Fake/Tiny-A", "a" * 40, "FakeA")
    make_fake_snapshot(cache, "Fake/Tiny-B", "b" * 40, "FakeB")
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    base = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
    base["project"]["output_root"] = str(tmp_path / "outputs")
    base["data"].update(image_root=str(data["image_root"]), gt_root=str(data["gt_root"]),
                        sheet_manifest=str(data["image_root"] / "sheet_manifest.csv"), image_manifest=None)
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Transcribe the sheet as JSON.\n", encoding="utf-8")
    base["prompt"]["path"] = str(prompt)
    base["prompt"]["expected_sha256"] = None  # fixture prompt; the frozen-hash guard has its own test
    base["runtime"].update(hf_cache_dir=str(cache), retry_backoff_s=0.0, warmup=False,
                           gpu_lock_path=str(tmp_path / "outputs" / ".gpu.lock"))
    base["inference"]["worker_backend"] = "thread"  # same scheduler protocol, no CUDA processes
    base["evaluation"]["bootstrap"]["n_resamples"] = 200
    models = {"models": {
        "tiny_a": {"hf_id": "Fake/Tiny-A", "revision": "a" * 40, "family": "qwen2_vl", "architecture": "FakeA",
                   "params_billion": 2.0},
        "tiny_b": {"hf_id": "Fake/Tiny-B", "revision": "b" * 40, "family": "qwen3_vl", "architecture": "FakeB",
                   "params_billion": 8.0},
    }}
    experiments = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text())
    experiments["zero_shot"]["models"] = ["tiny_a", "tiny_b"]
    training = yaml.safe_load((ROOT / "configs" / "training.yaml").read_text())
    for name, obj in (("config.yaml", base), ("models.yaml", models), ("experiments.yaml", experiments),
                      ("training.yaml", training)):
        (cfg_dir / name).write_text(yaml.safe_dump(obj, allow_unicode=True, sort_keys=False), encoding="utf-8")

    fake = FakeEngineFactory(data["width_of"], base)
    monkeypatch.setattr(runner, "build_engine", fake)
    git = {"commit": "abc1234", "status": ""}  # clean committed tree unless a test changes it
    monkeypatch.setattr(runner, "git_clean_state", lambda root: (git["commit"], git["status"]))
    from hexad_ocr.utils import gpu_utils

    monkeypatch.setattr(gpu_utils, "setup_runtime", lambda *a, **k: None)
    monkeypatch.setattr(gpu_utils, "configure_torch", lambda *a, **k: None)
    monkeypatch.setattr(gpu_utils, "gpu_preflight", lambda n: {"fake": True, "devices": n})
    monkeypatch.setattr(gpu_utils, "nvidia_smi", lambda *a, **k: None)
    gpus = {"used_mib": [0, 0, 0, 0], "release_checks": 0}
    snapshot = lambda: [{"index": i, "name": "Fake V100", "compute_cap": "7.0", "memory_used_mib": gpus["used_mib"][i],  # noqa: E731
                         "memory_total_mib": 16384, "utilization_pct": 0} for i in range(4)]

    def inventory(cfg):
        busy = [r for r in snapshot() if r["memory_used_mib"] > cfg.base.gpus.idle_memory_mib]
        if busy:
            raise gpu_utils.GpuAllocationError(f"GPUs are not free: {busy}")
        return snapshot()

    def release_check(cfg):
        gpus["release_checks"] += 1
        return snapshot()

    monkeypatch.setattr(runner, "gpu_inventory", inventory)
    monkeypatch.setattr(runner, "gpu_release_check", release_check)
    weights = {"Fake/Tiny-A": 2.0, "Fake/Tiny-B": 17.0}  # GiB: tiny_a -> 4 x 1 GPU, tiny_b -> 2 x 2 GPUs
    monkeypatch.setattr(runner, "estimate_weight_bytes", lambda source, rt: {"gib": weights[source.identity["hf_id"]]})
    return {"tmp": tmp_path, "cfg_dir": cfg_dir, "out": tmp_path / "outputs", "fake": fake, "prompt": prompt, "data": data,
            "git": git, "gpus": gpus, "weights": weights}


class _Schema:
    root_key = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())["output_schema"]["root_key"]
    question_key, answer_key = "question", "answer"


class _Post:
    unicode_form = "NFC"


class FakeEngine:
    def __init__(self, factory):
        self.f = factory

    def describe(self) -> dict:
        return {"fake": True}

    def generate_batch(self, images_per_sheet) -> list:
        self.f.batch_calls.append(len(images_per_sheet))
        outs = [self.generate(images) for images in images_per_sheet]
        for o in outs:
            o.batch_size = len(images_per_sheet)
        return outs

    def generate(self, images, max_new_tokens=None) -> GenerationOutput:
        f = self.f
        with f.lock:
            f.calls += 1
            n = f.calls
        if f.on_call is not None:
            f.on_call(n)
        sid = f.width_of.get(images[0].size[0]) or f.width_of.get(min(f.width_of, key=lambda w: abs(w - images[0].size[0])))
        if f.fail_sheets and sid in f.fail_sheets:
            raise RuntimeError(f"simulated persistent failure on {sid}")
        if f.mode in ("perfect", "copy_printed", "prior"):
            answers = answers_for(sid)
            if f.mode == "copy_printed":
                answers[2] = PRINTED_COPY
            if f.mode == "prior":
                answers[0] = PRIOR_Q1[set_of(sid)]
            text = target_json(list(zip(QUESTIONS, answers)), _Schema, _Post, ["na"])
        elif f.mode == "garbage":
            text = "I cannot read this."
        else:
            text = json.dumps({_Schema.root_key: [{"question": QUESTIONS[0], "answer": f"उत्तर {sid}"}]}, ensure_ascii=False)
        return GenerationOutput(text, 100, 20, False, 0.01, [[1, 2, 2] for _ in images], [100 for _ in images],
                                {"total_allocated_mib": 1.0, "total_reserved_mib": 2.0, "max_device_reserved_mib": 2.0})


class FakeEngineFactory:
    def __init__(self, width_of, base):
        import threading

        self.width_of = width_of
        self.calls = 0
        self.builds = 0
        self.build_gpus = []      # n_gpus per model load (one load per worker)
        self.build_exps = []      # experiment per model load, in order
        self.batch_calls = []
        self.mode = "perfect"
        self.on_call = None
        self.fail_sheets = set()
        self.lock = threading.Lock()

    def __call__(self, ctx, spec, source, prompt, n_gpus):
        with self.lock:
            self.builds += 1
            self.build_gpus.append(n_gpus)
            self.build_exps.append(spec.exp_id)
        return FakeEngine(self)


def cli(env, *args) -> int:
    import main

    return main.main(["--config-dir", str(env["cfg_dir"]), *args])


def runs(env, exp_id=None, kind="inference") -> list:
    from hexad_ocr import run_store

    return run_store.find_runs(env["out"], lambda m: m.get("kind") == kind and (exp_id is None or m.get("exp_id") == exp_id))


def latest(env, exp_id):
    found = runs(env, exp_id)
    assert found, f"no run for {exp_id}"
    return found[-1]


def latest_summary(run) -> dict:
    run = type(run)(run.path, json.loads((run.path / "run.json").read_text()))
    return json.loads((run.path / run.meta["evaluations"][-1]["path"] / "summary_metrics.json").read_text())


def raw_records(run) -> list:
    path = run.path / "predictions" / "raw_predictions.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
