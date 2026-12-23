from __future__ import annotations

import pytest

from hexad_ocr.config import load_config
from hexad_ocr.data_loader import ProtectedSplitError, build_dataset, build_reference, pair_side_images, select_sheets
from tests.conftest import SPLITS


def _cfg(env):
    from hexad_ocr.cli import PROJECT_ROOT

    return load_config(env["cfg_dir"], PROJECT_ROOT)


def test_pairing_groups_sides_and_reports_unmatched():
    pairs, unmatched = pair_side_images(["M1A.jpg", "M1B.jpg", "M2A.jpg", "notes.txt", "M3C.jpg"], ["A", "B"], [".jpg"])
    assert pairs == {"M1": {"A": "M1A.jpg", "B": "M1B.jpg"}, "M2": {"A": "M2A.jpg"}}
    assert unmatched == ["M3C.jpg", "notes.txt"]


def test_missing_side_is_an_issue_and_sheet_excluded(env):
    cfg = _cfg(env)
    (env["data"]["image_root"] / "val" / "V2B.jpg").unlink()
    index = build_dataset(cfg.base.data, cfg.base.ground_truth, ["val"], load_ground_truth=True)
    assert "V2" not in {s.sheet_id for s in index.sheets}
    assert [(i.sheet_id, i.error_type) for i in index.issues] == [("V2", "missing_image")]


def test_side_order_follows_config(env):
    cfg = _cfg(env)
    sheet = build_dataset(cfg.base.data, cfg.base.ground_truth, ["val"], load_ground_truth=False).sheets[0]
    assert [s for s, _ in sheet.side_paths] == ["A", "B"]
    assert sheet.side_paths[0][1].name.endswith("A.jpg")


def test_test_split_is_protected(env):
    cfg = _cfg(env)
    with pytest.raises(ProtectedSplitError):
        build_dataset(cfg.base.data, cfg.base.ground_truth, ["test"], load_ground_truth=False)
    index = build_dataset(cfg.base.data, cfg.base.ground_truth, ["test"], load_ground_truth=False, allow_protected=True)
    assert len(index.sheets) == len(SPLITS["test"])


def test_ground_truth_not_loaded_for_inference(env):
    cfg = _cfg(env)
    sheet = build_dataset(cfg.base.data, cfg.base.ground_truth, ["val"], load_ground_truth=False).sheets[0]
    assert sheet.qa is None
    with pytest.raises(RuntimeError):
        _ = sheet.answers


def test_seeded_cap_is_deterministic_and_canonical(env):
    cfg = _cfg(env)
    index = build_dataset(cfg.base.data, cfg.base.ground_truth, ["val"], load_ground_truth=False)
    a = [s.sheet_id for s in select_sheets(index.sheets, 2, None, 42)]
    b = [s.sheet_id for s in select_sheets(list(reversed(index.sheets)), 2, None, 42)]
    assert a == b and a == sorted(a) and len(a) == 2


def test_reference_drops_unanswered_and_keeps_order():
    assert build_reference(["क", "na", " NA ", "ख ग"], ["na"], " ") == "क ख ग"
    assert build_reference(["na", "na"], ["na"], " ") == ""
