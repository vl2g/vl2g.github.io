"""External image preprocessing: P0 (none) vs P1 (fixed deskew -> denoise -> contrast).

This is the ONLY ablation in the study. P1 is defined once in config and frozen;
its parameters are reused verbatim from the PaddleOCR "enhanced" profile and are
never tuned. Both profiles decode the JPEG with the same decoder (PIL), so P0 and
P1 differ only by the P1 steps. The model's own resize (``image_input``) runs
afterwards in both cases. Images are processed in memory; source files are never
written.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

STEP_ORDER = ("deskew", "denoise", "contrast")


@dataclass
class PreprocessResult:
    image: Image.Image
    applied: list = field(default_factory=list)
    deskew_angle_deg: Optional[float] = None
    original_wh: tuple = (0, 0)
    processed_wh: tuple = (0, 0)
    seconds: float = 0.0

    def meta(self) -> dict:
        return {
            "applied": list(self.applied),
            "deskew_angle_deg": self.deskew_angle_deg,
            "original_wh": list(self.original_wh),
            "processed_wh": list(self.processed_wh),
            "seconds": round(self.seconds, 4),
        }


def load_rgb(path: str | Path) -> Image.Image:
    """Decode a page as 8-bit RGB (no EXIF transpose: no HExAD image carries a rotation tag)."""
    with Image.open(path) as im:
        return im.convert("RGB")


def enabled_steps(profile) -> list:
    return [s for s in STEP_ORDER if getattr(profile, s)]


def profile_definition(pre_cfg, profile_name: str) -> dict:
    """Everything that defines a profile's output (enabled steps and their parameters) for fingerprints."""
    profile = pre_cfg.profiles[profile_name]
    steps = enabled_steps(profile)
    return {"profile": profile_name, "steps": steps, "params": {s: getattr(pre_cfg, s).model_dump() for s in steps}}


def preprocess(image: Image.Image, pre_cfg, profile_name: str) -> PreprocessResult:
    """Apply the named profile; P0 returns the decoded image object unchanged."""
    start = time.perf_counter()
    profile = pre_cfg.profiles[profile_name]
    result = PreprocessResult(image=image, original_wh=image.size)
    steps = enabled_steps(profile)
    if steps:
        arr = np.asarray(image, dtype=np.uint8).copy()
        for step in steps:
            if step == "deskew":
                angle = estimate_skew_angle(arr, pre_cfg.deskew)
                result.deskew_angle_deg = round(angle, 3)
                if abs(angle) >= pre_cfg.deskew.min_angle_deg:
                    arr = rotate_bound(arr, angle)
                    result.applied.append("deskew")
            elif step == "denoise":
                arr = cv2.medianBlur(arr, int(pre_cfg.denoise.median_ksize))
                result.applied.append("denoise")
            elif step == "contrast":
                arr = clahe_rgb(arr, pre_cfg.contrast.clip_limit, pre_cfg.contrast.tile_grid_size)
                result.applied.append("contrast")
        result.image = Image.fromarray(arr)
    result.processed_wh = result.image.size
    result.seconds = time.perf_counter() - start
    return result


def _binarize_small(rgb: np.ndarray, work_long_side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(1.0, float(work_long_side) / max(h, w))
    small = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def _projection_score(binary: np.ndarray, angle: float) -> float:
    h, w = binary.shape
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(binary, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return float(np.var(rotated.sum(axis=1, dtype=np.float64)))


def estimate_skew_angle(rgb: np.ndarray, cfg) -> float:
    """Rotation (degrees, CCW positive) maximising the horizontal projection-profile variance.

    Printed lines and ruled answer boxes give sharp row-sum peaks when horizontal.
    Coarse search over [-max, max], then a fine search around the best coarse
    angle; ties prefer the smaller rotation (deterministic).
    """
    binary = _binarize_small(rgb, int(cfg.work_long_side))
    max_angle, coarse, fine = float(cfg.max_angle_deg), float(cfg.coarse_step_deg), float(cfg.fine_step_deg)
    candidates = np.arange(-max_angle, max_angle + 1e-9, coarse)
    best = max(candidates, key=lambda a: (_projection_score(binary, a), -abs(a)))
    refined = np.arange(best - coarse, best + coarse + 1e-9, fine)
    best = max(refined, key=lambda a: (_projection_score(binary, a), -abs(a)))
    return float(np.clip(best, -max_angle, max_angle))


def rotate_bound(rgb: np.ndarray, angle: float) -> np.ndarray:
    """Rotate without cropping (canvas grows), replicating the border."""
    h, w = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    matrix[0, 2] += new_w / 2.0 - w / 2.0
    matrix[1, 2] += new_h / 2.0 - h / 2.0
    return cv2.warpAffine(rgb, matrix, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def clahe_rgb(rgb: np.ndarray, clip_limit: float, tile: int) -> np.ndarray:
    """CLAHE on the L channel of LAB; chroma (ink colour) preserved."""
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile), int(tile)))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def load_and_preprocess(side_paths, pre_cfg, profile_name: str) -> tuple:
    """Decode and preprocess every side of a sheet -> ``([PIL images], {side: meta}, load_seconds)``."""
    images, meta = [], {}
    t0 = time.perf_counter()
    decoded = [(side, load_rgb(path)) for side, path in side_paths]
    load_s = time.perf_counter() - t0
    for side, img in decoded:
        res = preprocess(img, pre_cfg, profile_name)
        images.append(res.image)
        meta[side] = res.meta()
    return images, meta, load_s
