"""Model resolution and loading (local weights only; loaded once per process).

* Zero-shot: the pinned snapshot ``<hf_cache>/models--<org>--<name>/snapshots/<revision>``.
  Weight identity = SHA-256s of the safetensors blobs (HF cache blob names are
  the LFS SHA-256s, so this costs no hashing).
* Fine-tuned: ``outputs/training/<run>/merged`` with the SHA-256 manifest
  written at merge time.

FP16 + SDPA (V100 has no BF16/FlashAttention-2). Models larger than one GPU
are split layer-wise with a balanced ``device_map``; every parameter must end
up on CUDA (CPU/disk offload is refused).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from hexad_ocr.utils.io_utils import stable_hash


@dataclass
class ModelSource:
    path: Path
    identity: dict  # hf_id, revision, architecture, weights fingerprint, kind


@dataclass
class LoadedModel:
    model: Any
    processor: Any
    source: ModelSource
    input_device: Any
    device_map: dict = field(default_factory=dict)
    load_seconds: float = 0.0


def snapshot_dir(hf_cache_dir: str | Path, hf_id: str, revision: str) -> Path:
    return Path(hf_cache_dir).expanduser() / f"models--{hf_id.replace('/', '--')}" / "snapshots" / revision


def _safetensors_shards(path: Path) -> list:
    index = path / "model.safetensors.index.json"
    if index.is_file():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        shards = sorted(p.name for p in path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors weights in {path}")
    missing = [s for s in shards if not (path / s).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete snapshot {path}: missing shard(s) {missing}")
    return shards


def resolve_zero_shot_source(entry, hf_cache_dir: str | Path) -> ModelSource:
    path = snapshot_dir(hf_cache_dir, entry.hf_id, entry.revision)
    if not path.is_dir():
        raise FileNotFoundError(
            f"{entry.hf_id}@{entry.revision} is not in the local HF cache ({path}). "
            "The Artifactory HF mirror rejects Qwen/* repos on this host; provide the snapshot manually."
        )
    shards = _safetensors_shards(path)
    weights = {}
    for shard in shards:
        target = os.path.realpath(path / shard)
        blob = Path(target).name
        # HF cache blobs are named by their SHA-256 (64 hex chars) for LFS files.
        weights[shard] = blob if len(blob) == 64 else sha256_file(path / shard)
    config = json.loads((path / "config.json").read_text())
    return ModelSource(path, {
        "kind": "zero_shot",
        "hf_id": entry.hf_id,
        "revision": entry.revision,
        "architecture": (config.get("architectures") or [None])[0],
        "weights_sha256": weights,
        "weights_fingerprint": stable_hash(weights),
    })


def resolve_fine_tuned_source(record: dict, entry) -> ModelSource:
    path = Path(record["merged_model_dir"])
    manifest = json.loads((path / "weights_manifest.json").read_text())
    for shard, meta in manifest["files"].items():
        actual = (path / shard).stat().st_size
        if actual != meta["bytes"]:
            raise ValueError(f"Merged weights changed since training: {shard} has {actual} bytes, expected {meta['bytes']}")
    weights = {k: v["sha256"] for k, v in manifest["files"].items()}
    return ModelSource(path, {
        "kind": "fine_tuned",
        "hf_id": entry.hf_id,
        "revision": entry.revision,
        "training_run": record["run_id"],
        "architecture": entry.architecture,
        "weights_sha256": weights,
        "weights_fingerprint": stable_hash(weights),
    })


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
_RUN_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}


def safetensors_tensors(path: Path) -> dict:
    """``{name: (dtype, numel)}`` from a safetensors file header (the 8-byte length + JSON; no tensor data read)."""
    import struct

    with open(path, "rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length))
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        numel = 1
        for dim in meta["shape"]:
            numel *= int(dim)
        out[name] = (meta["dtype"], numel)
    return out


def estimate_weight_bytes(source: ModelSource, runtime_cfg) -> dict:
    """Weight memory of one replica in the run dtypes: LM in ``runtime.dtype``, vision encoder in ``vision_dtype``.

    Vision tensors are those whose name contains ``visual`` (all Qwen-VL checkpoints here). Integer/bool buffers keep
    their stored width. Used for the GPU layout decision, never to change precision."""
    lm_bytes, vision_bytes = _RUN_BYTES[runtime_cfg.dtype], _RUN_BYTES[runtime_cfg.vision_dtype]
    totals = {"lm_params": 0, "vision_params": 0, "bytes": 0}
    for shard in _safetensors_shards(source.path):
        for name, (dtype, numel) in safetensors_tensors(source.path / shard).items():
            is_float = dtype in ("F64", "F32", "F16", "BF16")
            vision = "visual" in name
            totals["vision_params" if vision else "lm_params"] += numel
            width = (vision_bytes if vision else lm_bytes) if is_float else _DTYPE_BYTES.get(dtype, 4)
            totals["bytes"] += numel * width
    totals["gib"] = round(totals["bytes"] / 1024 ** 3, 3)
    return totals


def load_processor(path: Path, image_input_cfg):
    from transformers import AutoProcessor

    # use_fast=True for every model: Qwen3-VL ships the fast processor, Qwen2/2.5-VL checkpoints name the slow one
    # (transformers 4.57 would switch silently); one explicit choice keeps the internal resize identical.
    return AutoProcessor.from_pretrained(
        str(path), min_pixels=image_input_cfg.min_pixels, max_pixels=image_input_cfg.max_pixels, use_fast=True
    )


def build_device_map_kwargs(n_gpus: int, memory_limit_gib: float) -> dict:
    if n_gpus == 1:
        return {"device_map": {"": 0}}
    return {"device_map": "balanced", "max_memory": {i: f"{memory_limit_gib}GiB" for i in range(n_gpus)}}


def vision_module(model):
    """The vision encoder (incl. merger) of a Qwen-VL model; transformers 4.57 exposes it as ``model.model.visual``."""
    inner = getattr(model, "model", None)
    visual = getattr(inner, "visual", None) if inner is not None else None
    if visual is None:
        visual = getattr(model, "visual", None)
    if visual is None:
        raise RuntimeError(f"{type(model).__name__}: vision encoder not found (expected .model.visual)")
    return visual


def apply_precision_policy(model, runtime_cfg) -> None:
    """Language model in ``dtype``, vision encoder in ``vision_dtype`` (FP32: Qwen2.5-VL vision MLP activations
    exceed the FP16 range on real pages -> non-finite logits -> '!!!!' output)."""
    import torch

    vision_dtype = getattr(torch, runtime_cfg.vision_dtype)
    vision_module(model).to(vision_dtype)


def check_precision(model, runtime_cfg) -> None:
    import torch

    dtype, vision_dtype = getattr(torch, runtime_cfg.dtype), getattr(torch, runtime_cfg.vision_dtype)
    vision_ids = {id(p) for p in vision_module(model).parameters()}
    wrong = sorted({f"{n}:{p.dtype}" for n, p in model.named_parameters() if p.is_floating_point() and
                    p.dtype != (vision_dtype if id(p) in vision_ids else dtype)})
    if wrong:
        raise RuntimeError(f"Unexpected parameter dtypes (first: {wrong[:3]}); expected LM {dtype}, vision {vision_dtype}")


def configure_sdpa(runtime_cfg) -> None:
    """Choose how transformers feeds grouped-query attention to SDPA (language model only; vision has no GQA).

    transformers 4.57 passes ``enable_gqa=True`` when there is no attention mask (always, at batch size 1).
    On sm_70 only the math kernel supports that: an O(n^2) FP32 score matrix (+12 GiB, 8x slower at 5k tokens,
    measured). With ``sdpa_enable_gqa: false`` K/V heads are repeated and the memory-efficient kernel runs;
    both agree with an FP32 reference to FP16 rounding (max error 9.7e-4). Isolated, version-guarded patch."""
    import transformers
    from transformers.integrations import sdpa_attention

    if not hasattr(sdpa_attention, "use_gqa_in_sdpa"):
        raise RuntimeError(f"transformers {transformers.__version__}: sdpa_attention.use_gqa_in_sdpa not found; "
                           "revisit configure_sdpa")
    original = getattr(sdpa_attention, "_head_original_use_gqa_in_sdpa", sdpa_attention.use_gqa_in_sdpa)
    sdpa_attention._head_original_use_gqa_in_sdpa = original
    sdpa_attention.use_gqa_in_sdpa = original if runtime_cfg.sdpa_enable_gqa else (lambda attention_mask, key: False)


def load_model(source: ModelSource, entry, runtime_cfg, image_input_cfg, n_gpus: int, logger=None) -> LoadedModel:
    import torch
    from transformers import AutoModelForImageTextToText

    configure_sdpa(runtime_cfg)
    start = time.perf_counter()
    dtype = getattr(torch, runtime_cfg.dtype)
    model = AutoModelForImageTextToText.from_pretrained(
        str(source.path),
        dtype=dtype,
        attn_implementation=runtime_cfg.attn_implementation,
        low_cpu_mem_usage=True,
        **build_device_map_kwargs(n_gpus, runtime_cfg.gpu_memory_limit_gib),
    )
    model.eval()
    arch = type(model).__name__
    if arch != entry.architecture:
        raise RuntimeError(f"Loaded {arch}, expected {entry.architecture} for {entry.hf_id}")
    bad = sorted({str(p.device) for p in model.parameters() if p.device.type != "cuda"})
    if bad:
        raise RuntimeError(f"Parameters placed on {bad}; CPU/disk offload is not allowed (the GPU layout gives each replica enough GPUs)")
    apply_precision_policy(model, runtime_cfg)
    check_precision(model, runtime_cfg)
    device_map = dict(getattr(model, "hf_device_map", {}) or {})
    processor = load_processor(source.path, image_input_cfg)
    loaded = LoadedModel(model, processor, source, model.get_input_embeddings().weight.device, device_map,
                         time.perf_counter() - start)
    if logger is not None:
        logger.info("model loaded", extra={"event": "model_loaded", "architecture": arch, "path": str(source.path),
                                           "seconds": round(loaded.load_seconds, 1),
                                           "devices": sorted({str(v) for v in device_map.values()}) or ["cuda:0"]})
    return loaded
