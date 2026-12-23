"""Synthetic-only tests for the standalone sample-method evaluator."""

import json
import unicodedata

import pytest
from rapidfuzz.distance import Levenshtein

from evaluate_sample_q_and_a import evaluate_prediction_file, load_predictions, normalize, score, sheet_text
from hexad_ocr.config import load_config
from tests.conftest import ROOT


def test_normalization_matches_sample_intent_and_keeps_newlines():
    decomposed = unicodedata.normalize("NFD", "क़")
    assert normalize(f"  क\u200b\t  {decomposed} \ufeff\n  उत्तर  ") == "क क़\nउत्तर"
    assert normalize(0) == ""


def test_sheet_text_uses_ordered_question_answer_pairs_including_empty_fields():
    assert sheet_text([
        {"question": " Q1  ", "answer": " A1 "},
        {"question": "Q2", "answer": ""},
    ]) == "Q1\nA1\nQ2\n"
    with pytest.raises(ValueError, match="must be an object"):
        sheet_text([None])


def test_metric_calculation_matches_reference_method_and_does_not_floor():
    ref, pred = "a b", "a b extra"
    char_edits = Levenshtein.distance(list(ref), list(pred))
    word_edits = Levenshtein.distance(ref.split(), pred.split())
    result = score(ref, pred)
    assert result["char_edits"] == char_edits
    assert result["word_edits"] == word_edits
    assert result["CER"] == char_edits / len(ref)
    assert result["WER"] == word_edits / len(ref.split())
    assert result["CRR"] == 1 - result["CER"] < 0
    assert result["WRR"] == 1 - result["WER"] == 0.5
    empty_reference = score("", "extra")
    assert empty_reference["CER"] == 5 and empty_reference["WER"] == 1
    assert empty_reference["CRR"] == -4 and empty_reference["WRR"] == 0


def test_predictions_support_reference_json_list_and_benchmark_raw_jsonl(tmp_path):
    json_path = tmp_path / "predictions.json"
    json_path.write_text(json.dumps([
        {"sheet_id": "A", "answers": [{"question": "q", "answer": "a"}]},
    ]), encoding="utf-8")
    predictions, meta = load_predictions(json_path)
    assert predictions["A"]["answers"] == [{"question": "q", "answer": "a"}]
    assert meta["prediction_sheets"] == 1 and meta["split"] == "unspecified"

    jsonl_path = tmp_path / "raw_predictions.jsonl"
    jsonl_path.write_text(json.dumps({
        "sheet_id": "A", "split": "test", "exp_id": "model_P0", "fingerprint": "fp",
        "status": "ok", "raw_text": '{"answers":[{"question":"q","answer":"a"}]}',
    }) + "\n", encoding="utf-8")
    predictions, meta = load_predictions(jsonl_path)
    assert predictions["A"]["answers"] == [{"question": "q", "answer": "a"}]
    assert meta["experiment"] == "model_P0" and meta["split"] == "test"


def test_benchmark_raw_text_uses_fixed_repair_and_unrecoverable_policy(tmp_path, env):
    cfg = load_config(env["cfg_dir"], ROOT)
    path = tmp_path / "raw.jsonl"
    records = [
        {"sheet_id": "A", "split": "test", "status": "ok",
         "raw_text": '{"answers":[{"question":"q1","answer":"a1"} {"question":"q2","answer":"a2"}]}'},
        {"sheet_id": "B", "split": "test", "status": "ok", "raw_text": "not JSON"},
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    predictions, _ = load_predictions(path, cfg.base.postprocessing, cfg.base.output_schema)
    assert [(item["question"], item["answer"]) for item in predictions["A"]["answers"]] == [
        ("q1", "a1"), ("q2", "a2"),
    ]
    assert predictions["B"]["answers"] == []


def test_prediction_duplicates_mixed_split_and_bad_json_are_rejected(tmp_path):
    path = tmp_path / "pred.json"
    item = {"sheet_id": "A", "answers": []}
    path.write_text(json.dumps([item, item]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_predictions(path)
    path.write_text("\n".join(json.dumps({**item, "sheet_id": sid, "split": split})
                             for sid, split in (("A", "test"), ("B", "val"))))
    with pytest.raises(ValueError, match="mixed splits"):
        load_predictions(path)
    path.write_text('{"sheet_id":"A","split":"test","raw_text":"not JSON"}\n')
    with pytest.raises(ValueError, match="valid answers list"):
        load_predictions(path)


def test_matched_sheet_metrics_and_unmatched_id_reporting(tmp_path):
    gt_dir = tmp_path / "test"
    gt_dir.mkdir()
    (gt_dir / "A.json").write_text(json.dumps([
        {"question": "Q1", "answer": "उत्तर"},
    ], ensure_ascii=False), encoding="utf-8")
    prediction_path = tmp_path / "predictions.json"
    prediction_path.write_text(json.dumps([
        {"sheet_id": "A", "answers": [{"question": "Q1", "answer": "उत्तर"}]},
        {"sheet_id": "EXTRA", "answers": []},
    ], ensure_ascii=False), encoding="utf-8")
    rows, summary = evaluate_prediction_file(prediction_path, gt_dir, "synthetic")
    assert len(rows) == 1 and rows[0]["exact_match"] == 1
    assert summary["matched_sheets_evaluated"] == 1
    assert summary["unmatched_prediction_ids"] == ["EXTRA"]
    assert summary["unmatched_ground_truth_ids_ignored"] == []
    assert summary["macro_CRR"] == summary["macro_WRR"] == 1.0
