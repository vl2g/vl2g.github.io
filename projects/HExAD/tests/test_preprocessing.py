from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from hexad_ocr.config import load_config
from hexad_ocr.preprocessing import estimate_skew_angle, preprocess, profile_definition, rotate_bound


@pytest.fixture
def pre_cfg():
    from hexad_ocr.cli import PROJECT_ROOT

    return load_config(PROJECT_ROOT / "configs", PROJECT_ROOT).base.preprocessing


def _page(h=600, w=450) -> np.ndarray:
    arr = np.full((h, w, 3), 245, np.uint8)
    for y in range(60, h - 60, 40):
        arr[y:y + 3, 40:w - 40] = 20
    return arr


def test_p0_is_identity(pre_cfg):
    img = Image.fromarray(_page())
    res = preprocess(img, pre_cfg, "P0")
    assert res.image is img and res.applied == [] and res.deskew_angle_deg is None


def test_p1_applies_fixed_steps_deterministically_without_touching_input(pre_cfg):
    arr = rotate_bound(_page(), 3.0)
    img = Image.fromarray(arr)
    before = np.asarray(img).copy()
    r1, r2 = preprocess(img, pre_cfg, "P1"), preprocess(img, pre_cfg, "P1")
    assert r1.applied == ["deskew", "denoise", "contrast"]
    assert np.array_equal(np.asarray(r1.image), np.asarray(r2.image))
    assert np.array_equal(np.asarray(img), before)
    assert r1.image.mode == "RGB"


@pytest.mark.parametrize("angle", [-4.0, -1.5, 2.0, 5.0])
def test_deskew_recovers_known_rotation(pre_cfg, angle):
    est = estimate_skew_angle(rotate_bound(_page(), angle), pre_cfg.deskew)
    assert est == pytest.approx(-angle, abs=0.15)


def test_profile_definition_lists_only_enabled_steps(pre_cfg):
    assert profile_definition(pre_cfg, "P0") == {"profile": "P0", "steps": [], "params": {}}
    p1 = profile_definition(pre_cfg, "P1")
    assert p1["steps"] == ["deskew", "denoise", "contrast"] and set(p1["params"]) == set(p1["steps"])
