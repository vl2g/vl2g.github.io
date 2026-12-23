"""GPU runtime setup, preflight, environment capture and peak-memory tracking.

Host specifics (4x V100, see ML_ENGINEERING_PROMPT.md section 16): the driver
libraries live off the loader path, so ``libcuda``/``ptxjitcompiler`` are
preloaded with ``ctypes`` *before* torch is imported; ``nvidia-smi`` is not on
PATH. ``setup_runtime`` must run before the first ``import torch`` in the
process because ``CUDA_VISIBLE_DEVICES`` is read once at CUDA initialisation.
"""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Optional, Sequence

PACKAGES = ("torch", "torchvision", "transformers", "accelerate", "peft", "tokenizers", "safetensors",
            "pillow", "opencv-python", "opencv-python-headless", "numpy", "pydantic", "rapidfuzz", "pyyaml")


def setup_runtime(runtime_cfg, visible_devices: Optional[Sequence[int]]) -> None:
    """Environment variables, CUDA device visibility and driver-library preload (call before importing torch)."""
    if visible_devices is not None:
        wanted = ",".join(str(int(d)) for d in visible_devices)
        if "torch" in sys.modules and os.environ.get("CUDA_VISIBLE_DEVICES") != wanted:
            raise RuntimeError("setup_runtime must run before torch is imported (CUDA_VISIBLE_DEVICES is read once)")
        os.environ["CUDA_VISIBLE_DEVICES"] = wanted
    for key, value in runtime_cfg.environment.items():
        os.environ[key] = value
    extra = ",".join(runtime_cfg.no_proxy_append)
    if extra:
        merged = ",".join(x for x in (os.environ.get("NO_PROXY", ""), extra) if x)
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = merged
    lib_dir = Path(runtime_cfg.driver_lib_dir)
    for lib in runtime_cfg.preload_driver_libs:
        path = lib_dir / lib
        if path.exists():
            ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)


def configure_torch(runtime_cfg, seed: int) -> None:
    import random

    import numpy as np
    import torch

    torch.set_num_threads(int(runtime_cfg.cpu_threads))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if runtime_cfg.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False  # no TF32 on Volta anyway; explicit for other hosts
    torch.backends.cudnn.allow_tf32 = False


def nvidia_smi(runtime_cfg) -> Optional[list]:
    """Per-GPU index/name/compute capability/memory/utilisation (physical indices), or None if unavailable."""
    fields = "index,name,compute_cap,memory.used,memory.total,utilization.gpu"
    # nvidia-smi needs libnvidia-ml from the driver dir, which is not on the loader path on this host. Adding the
    # driver dir to the SUBPROCESS environment only is safe (it breaks OpenCV only inside this Python process).
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(x for x in (runtime_cfg.driver_lib_dir, env.get("LD_LIBRARY_PATH", "")) if x)
    try:
        out = subprocess.run([runtime_cfg.nvidia_smi, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True, env=env).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in out.strip().splitlines():
        idx, name, cc, used, total, util = [x.strip() for x in line.split(",")]
        rows.append({"index": int(idx), "name": name, "compute_cap": cc, "memory_used_mib": int(used),
                     "memory_total_mib": int(total), "utilization_pct": int(util)})
    return rows


def gpu_preflight(expected_devices: int) -> dict:
    """Assert CUDA is usable on every visible device and kernels exist for its architecture. Fails loudly."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available (driver libraries not loaded?). Refusing to run on CPU.")
    count = torch.cuda.device_count()
    if count != expected_devices:
        raise RuntimeError(f"Expected {expected_devices} visible GPU(s), found {count} "
                           f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")
    arch_list = torch.cuda.get_arch_list()
    devices = []
    for i in range(count):
        major, minor = torch.cuda.get_device_capability(i)
        if f"sm_{major}{minor}" not in arch_list:
            raise RuntimeError(f"torch build has no kernels for sm_{major}{minor} (arch list {arch_list})")
        x = torch.ones(256, 256, device=f"cuda:{i}", dtype=torch.float16)
        if float((x @ x)[0, 0]) != 256.0:
            raise RuntimeError(f"FP16 matmul sanity check failed on cuda:{i}")
        free, total = torch.cuda.mem_get_info(i)
        devices.append({"local_index": i, "name": torch.cuda.get_device_name(i), "capability": f"{major}.{minor}",
                        "free_mib": free // 2**20, "total_mib": total // 2**20})
    return {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "devices": devices,
            "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "arch_list": arch_list}


def reset_peak_memory() -> None:
    import torch

    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def peak_memory() -> dict:
    """Peak allocated/reserved MiB per visible device since the last reset (PyTorch allocator view)."""
    import torch

    per = {}
    for i in range(torch.cuda.device_count()):
        per[str(i)] = {"allocated_mib": round(torch.cuda.max_memory_allocated(i) / 2**20, 1),
                       "reserved_mib": round(torch.cuda.max_memory_reserved(i) / 2**20, 1)}
    return {
        "per_device": per,
        "total_allocated_mib": round(sum(v["allocated_mib"] for v in per.values()), 1),
        "total_reserved_mib": round(sum(v["reserved_mib"] for v in per.values()), 1),
        "max_device_reserved_mib": max((v["reserved_mib"] for v in per.values()), default=0.0),
    }


def _version(pkg: str) -> Optional[str]:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def library_versions() -> dict:
    return {p: v for p in PACKAGES if (v := _version(p)) is not None}


def environment_info(runtime_cfg=None) -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "executable": sys.executable,
        "packages": library_versions(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        info["nvidia_driver"] = Path("/proc/driver/nvidia/version").read_text().splitlines()[0]
    except OSError:
        info["nvidia_driver"] = None
    if "torch" in sys.modules:
        import torch

        info["torch_cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    if runtime_cfg is not None:
        info["nvidia_smi"] = nvidia_smi(runtime_cfg)
    return info


def git_info(project_root: Path) -> dict:
    def _git(*args: str) -> Optional[str]:
        try:
            return subprocess.run(["git", "-C", str(project_root), *args], capture_output=True, text=True,
                                  timeout=30, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


# ------------------------------------------------------------------ 4-GPU layout (one experiment uses all 4 GPUs)
class GpuAllocationError(RuntimeError):
    """The requested GPU layout is impossible or the GPUs are not available. Never falls back silently."""


GIB = 1024 ** 3


def choose_layout(gpu_ids: Sequence[int], groups_of_2: Sequence[Sequence[int]], strategy: str,
                  replica_need_gib: float, per_gpu_capacity_gib: float) -> dict:
    """Pure layout decision for ONE experiment on exactly 4 GPUs.

    ``replica_need_gib`` = weights (in their run dtypes) + headroom for one replica. A replica split layer-wise over
    ``g`` GPUs needs ``replica_need_gib / g`` per GPU. ``auto`` picks the smallest ``g`` in (1, 2, 4) that fits and
    runs ``4 / g`` replicas (data parallelism preferred); ``data_parallel`` requires ``g = 1``; ``model_parallel``
    forces one replica over all 4 GPUs. Raises if nothing fits (no quantisation, no CPU offload).
    """
    ids = list(gpu_ids)
    if len(ids) != 4 or len(set(ids)) != 4:
        raise GpuAllocationError(f"exactly 4 distinct GPUs are required, got {ids}")
    fits = {g: replica_need_gib / g <= per_gpu_capacity_gib for g in (1, 2, 4)}
    if strategy == "data_parallel":
        candidates = [1]
    elif strategy == "model_parallel":
        candidates = [4]
    elif strategy == "auto":
        candidates = [1, 2, 4]
    else:
        raise GpuAllocationError(f"unknown GPU strategy {strategy!r}")
    chosen = next((g for g in candidates if fits[g]), None)
    if chosen is None:
        raise GpuAllocationError(
            f"strategy {strategy!r}: one replica needs {replica_need_gib:.1f} GiB, i.e. "
            + ", ".join(f"{replica_need_gib / g:.1f} GiB/GPU on {g} GPU(s)" for g in candidates)
            + f" > {per_gpu_capacity_gib:.1f} GiB available per GPU. Quantisation and CPU offload are never enabled.")
    if chosen == 1:
        groups = [[i] for i in ids]
    elif chosen == 2:
        groups = [list(p) for p in groups_of_2]
    else:
        groups = [ids]
    name = {1: "data_parallel", 2: "hybrid_data_model_parallel", 4: "model_parallel"}[chosen]
    return {"strategy_requested": strategy, "strategy": name, "gpus_per_replica": chosen, "replicas": len(groups),
            "groups": groups, "replica_need_gib": round(replica_need_gib, 2),
            "per_gpu_need_gib": round(replica_need_gib / chosen, 2), "per_gpu_capacity_gib": round(per_gpu_capacity_gib, 2)}


def gpu_snapshot(runtime_cfg, gpu_ids: Sequence[int]) -> list:
    """nvidia-smi rows for the requested physical GPUs; raises if any is missing or nvidia-smi fails."""
    rows = nvidia_smi(runtime_cfg)
    if rows is None:
        raise GpuAllocationError(f"nvidia-smi failed ({runtime_cfg.nvidia_smi}); cannot validate GPU allocation")
    by_index = {r["index"]: r for r in rows}
    missing = [i for i in gpu_ids if i not in by_index]
    if missing:
        raise GpuAllocationError(f"GPU(s) {missing} not present (found {sorted(by_index)})")
    return [by_index[i] for i in gpu_ids]


def validate_gpus_idle(runtime_cfg, gpus_cfg) -> list:
    """Before an experiment: all 4 GPUs present and idle (memory.used <= idle threshold). Returns the snapshot."""
    snap = gpu_snapshot(runtime_cfg, gpus_cfg.ids)
    busy = [f"GPU {r['index']}: {r['memory_used_mib']} MiB used" for r in snap if r["memory_used_mib"] > gpus_cfg.idle_memory_mib]
    if busy:
        raise GpuAllocationError("GPUs are not free (another job?): " + "; ".join(busy)
                                 + ". Only one VLM experiment may use the 4 GPUs at a time.")
    return snap


def per_gpu_capacity_gib(snapshot: Sequence[dict], reserve_gib: float) -> float:
    return min(r["memory_total_mib"] for r in snapshot) / 1024.0 - reserve_gib


def wait_gpus_released(runtime_cfg, gpus_cfg, timeout_s: Optional[float] = None, poll_s: float = 2.0) -> list:
    """After an experiment: block until every GPU is back under the idle threshold, else raise."""
    import time

    deadline = time.time() + (gpus_cfg.release_timeout_s if timeout_s is None else timeout_s)
    while True:
        snap = gpu_snapshot(runtime_cfg, gpus_cfg.ids)
        if all(r["memory_used_mib"] <= gpus_cfg.idle_memory_mib for r in snap):
            return snap
        if time.time() > deadline:
            raise GpuAllocationError("GPU memory was not released after the experiment: "
                                     + ", ".join(f"GPU {r['index']} {r['memory_used_mib']} MiB" for r in snap))
        time.sleep(poll_s)


# ------------------------------------------------------------------ exclusive experiment lock
class ExperimentLockError(RuntimeError):
    """Another VLM experiment (inference or training) holds the GPUs."""


class ExperimentLock:
    """Exclusive, non-blocking ``flock`` on ``runtime.gpu_lock_path``: one VLM experiment at a time.

    Held by the parent for the whole experiment (or queue); worker processes never take it. The OS releases the
    lock when the holder dies, so a crashed run never leaves a stale lock. Holder details are written into the file.
    """

    def __init__(self, path, description: str):
        self.path = Path(path)
        self.description = description
        self._handle = None

    def __enter__(self):
        import fcntl
        import json
        import time

        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            holder = handle.read().strip()
            handle.close()
            raise ExperimentLockError(f"Another VLM experiment is running (lock {self.path}): {holder or 'unknown holder'}")
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({"pid": os.getpid(), "since": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "what": self.description}))
        handle.flush()
        self._handle = handle
        return self

    def __exit__(self, *exc):
        import fcntl

        if self._handle is not None:
            self._handle.seek(0)
            self._handle.truncate()
            self._handle.flush()
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
            self._handle = None
        return False
