from __future__ import annotations

import json
import unicodedata

import pytest

from hexad_ocr.config import load_config
from hexad_ocr.data_loader import build_reference
from hexad_ocr.evaluator import normalize_for_eval
from hexad_ocr.postprocessing import postprocess, target_json


@pytest.fixture(scope="module")
def cfg():
    from hexad_ocr.cli import PROJECT_ROOT

    return load_config(PROJECT_ROOT / "configs", PROJECT_ROOT).base


def _run(cfg, text):
    return postprocess(text, cfg.postprocessing, cfg.output_schema)


ROOT = "answers"  # configs/config.yaml output_schema.root_key


def _doc(*answers):
    return json.dumps({ROOT: [{"question": f"q{i}", "answer": a} for i, a in enumerate(answers)]}, ensure_ascii=False)


def test_schema_root_matches_config(cfg):
    assert cfg.output_schema.root_key == ROOT


def test_direct_fenced_and_embedded_json(cfg):
    assert _run(cfg, _doc("क")).parse_mode == "direct"
    assert _run(cfg, "```json\n" + _doc("क") + "\n```").parse_mode == "code_fence"
    res = _run(cfg, "Here you go: " + _doc("क") + " Done.")
    assert res.parse_mode == "outer_braces" and res.hypothesis == "क"


@pytest.mark.parametrize("text, fragment", [
    ("", "json_parse"),
    ("no json here", "json_parse"),
    ('{"questions": []}', "lacks 'answers'"),
    ('{"answers": {"q": "a"}}', "expected array"),
    ('{"answers": [{"question": "q"}]}', "lacks"),
    ('{"answers": [{"question": "q", "answer": ["a"]}]}', "non-scalar"),
])
def test_unrecoverable_outputs_follow_failure_policy(cfg, text, fragment):
    res = _run(cfg, text)
    assert not res.json_valid and res.recovery == "unrecoverable" and res.hypothesis == "" and fragment in res.error


def test_strict_output_is_untouched(cfg):
    res = _run(cfg, _doc("क", "ख"))
    assert res.recovery == "strict" and res.json_valid and res.repairs == [] and res.hypothesis == "क ख"


@pytest.mark.parametrize("broken, fix", [
    ('{"answers": [{"question": "q", "answer": "पंक्ति एक\nपंक्ति दो"}]}', "control_character_escaped"),
    ('{"answers": [{"question": "q", "answer": "खाती"\n "is": "है।"}]}', "missing_comma_inserted"),
    ('{"answers": [{"question": "q", "answer": "खाती"} {"question": "r", "answer": "पीता"}]}', "missing_comma_inserted"),
    ('{"answers": [{"question": "q", "answer": "खाती",},]}', "trailing_comma_removed"),
])
def test_repair_fixes_syntax_only(cfg, broken, fix):
    res = _run(cfg, broken)
    assert res.recovery == "repaired" and not res.json_valid and fix in res.repairs
    assert res.hypothesis.startswith("पंक्ति एक पंक्ति दो") or "खाती" in res.hypothesis


def test_repair_never_changes_value_text(cfg):
    from hexad_ocr.postprocessing import repair_json_text

    text = '{"a": "x,} ] \\" y" "b": "{not, json]"}'
    repaired, fixes = repair_json_text(text)
    assert fixes == ["missing_comma_inserted"]
    assert json.loads(repaired) == {"a": 'x,} ] " y', "b": "{not, json]"}


def test_salvage_keeps_complete_items_of_a_truncated_loop(cfg):
    looped = '```json\n{"answers": [{"question": "q1", "answer": "क"}, {"question": "q2", "answer": "{ख}"}, ' \
             '{"question": "q3", "answer": "ग ग ग ग ग ग ग'
    res = _run(cfg, looped)
    assert res.recovery == "salvaged" and res.num_items == 2 and res.hypothesis == "क {ख}"
    assert not res.salvage_stopped_at_repetition


def test_salvage_stops_at_repeated_items(cfg):
    item = '{"question": "q", "answer": "पीता"}'
    res = _run(cfg, '{"answers": [' + ", ".join([item] * 5) + ', {"question": "r", "answer": "x"')
    assert res.recovery == "salvaged" and res.num_items == 2 and res.salvage_stopped_at_repetition


def test_salvage_skips_one_bad_item_and_keeps_the_rest(cfg):
    res = _run(cfg, '{"answers": [{"question": "q", "answer": "क"}, {"question": "r", "answer": ["x"]}, '
                    '{"question": "s", "answer": "ग"}]}')
    assert res.recovery == "salvaged" and [it["answer"] for it in res.items] == ["क", "ग"]


def test_salvage_accepts_a_bare_item_list(cfg):
    res = _run(cfg, '[{"question": "q", "answer": "a"}]')
    assert res.recovery == "salvaged" and res.hypothesis == "a" and "root is list" in res.error


def test_scalars_null_and_extra_keys(cfg):
    res = _run(cfg, json.dumps({ROOT: [{"question": "q", "answer": 25, "side": "A"},
                                              {"question": "q2", "answer": None}], "note": 1}))
    assert res.json_valid and res.hypothesis == "25"
    assert res.ignored_keys == ["item.side", "note"]


def test_nfc_whitespace_na_and_order(cfg):
    decomposed = unicodedata.normalize("NFD", "क़ लड़का")
    res = _run(cfg, _doc("  दो\n  तीन ", "NA", "", decomposed, "एक"))
    assert [it["index"] for it in res.items] == [0, 1, 2, 3, 4]
    assert res.hypothesis == "दो तीन " + unicodedata.normalize("NFC", decomposed) + " एक"
    assert res.num_answers_extracted == 3


def test_no_correction_of_any_kind(cfg):
    misspelt = "रामा एक लडका हे"
    assert _run(cfg, _doc(misspelt)).hypothesis == misspelt


def test_training_target_round_trips_to_reference(cfg):
    qa = [("प्रश्न?", "  उत्तर\u200d एक "), ("दूसरा?", "na"), ("तीसरा?", unicodedata.normalize("NFD", "क़"))]
    res = _run(cfg, target_json(qa, cfg.output_schema, cfg.postprocessing, cfg.ground_truth.empty_answer_tokens))
    ref = build_reference([a for _, a in qa], cfg.ground_truth.empty_answer_tokens, " ")
    norm = cfg.evaluation.normalization
    assert normalize_for_eval(res.hypothesis, norm) == normalize_for_eval(ref, norm)
