from __future__ import annotations

import pytest
from pydantic import ValidationError

from hexad_ocr.config import list_experiments, load_config


def _load(overrides=None):
    from hexad_ocr.cli import PROJECT_ROOT

    return load_config(PROJECT_ROOT / "configs", PROJECT_ROOT, overrides)


def test_shipped_configs_validate_and_expand_matrix():
    cfg = _load()
    ids = [s.exp_id for s in list_experiments(cfg) if s.kind == "zero_shot"]
    assert len(ids) == 2 * len(cfg.experiments.zero_shot.models)
    assert "zs_qwen3_vl_8b_P0" in ids and "zs_qwen3_vl_8b_P1" in ids


def test_shipped_prompt_is_final_and_matches_frozen_hash():
    from hexad_ocr.cli import PROJECT_ROOT
    from hexad_ocr.inference import load_prompt

    cfg = _load()
    prompt = load_prompt(PROJECT_ROOT, cfg.base.prompt, cfg.base.data.sides, allow_placeholder=False)
    assert not prompt.is_placeholder and prompt.sha256 == cfg.base.prompt.expected_sha256
    assert f'"{cfg.base.output_schema.root_key}"' in prompt.text  # prompt states the parsed schema


@pytest.mark.parametrize("overrides", [
    {"base": {"generation": {"do_sample": True}}},
    {"base": {"generation": {"num_beams": 4}}},
    {"base": {"preprocessing": {"profiles": {"P0": {"deskew": True, "denoise": False, "contrast": False}}}}},
    {"base": {"preprocessing": {"profiles": {"P2": {"deskew": True, "denoise": False, "contrast": False}}}}},
    {"base": {"postprocessing": {"spell_check": True}}},
    {"experiments": {"model_selection": {"split": "test"}}},
    {"training": {"val_split": "test"}},
    {"experiments": {"zero_shot": {"models": ["qwen3_vl_32b"]}}},
])
def test_protocol_violations_fail_at_load(overrides):
    with pytest.raises((ValidationError, ValueError)):
        _load(overrides)
