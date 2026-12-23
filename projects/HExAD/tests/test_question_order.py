"""Question order tests use synthetic annotations only."""

import csv
from types import SimpleNamespace

from hexad_ocr import evaluator
from hexad_ocr.config import load_config
from tests.conftest import ROOT, cli, latest


def score(qa, predictions, cfg, set_id="S1", split="val"):
    sheet = SimpleNamespace(sheet_id="example", set_id=set_id, split=split, qa=qa)
    items = [{"question": q, "answer": a} for q, a in predictions]
    return evaluator.question_metrics(
        sheet, items, cfg.base.evaluation.normalization,
        cfg.base.ground_truth.empty_answer_tokens, cfg.base.postprocessing.empty_answer_tokens,
    )


def test_reordering_penalized_strictly_but_diagnostic_gets_credit(env):
    cfg = load_config(env["cfg_dir"], ROOT)
    qa = [("first", "a"), ("second", "b")]
    rows = score(qa, qa[::-1], cfg)
    summary = evaluator.summarize_questions(rows)
    strict = [r for r in summary if r["alignment"] == "strict_position"]
    matched = [r for r in summary if r["alignment"] == "question_text_matched"]
    assert all(r["pair_exact_accuracy"] == 0 for r in strict)
    assert all(r["macro_crr"] == 0 for r in strict if r["category"] == "Handwritten")
    assert all(r["macro_crr"] == 100 and r["pair_exact_accuracy"] == 1 for r in matched)
    assert all(r["position_accuracy"] == 0 for r in matched)
    # Sheet-level scoring remains sequence-sensitive and is not replaced by the diagnostic.
    assert evaluator.sheet_metrics("a b", "b a")["crr"] < 100


def test_omission_does_not_shift_strict_reference_numbers(env):
    cfg = load_config(env["cfg_dir"], ROOT)
    qa = [("one", "a"), ("two", "b"), ("three", "c")]
    rows = score(qa, [qa[0], qa[2]], cfg)
    strict = [r for r in rows if r["alignment"] == "strict_position" and r["category"] == "Handwritten"]
    assert [r["question_number"] for r in strict] == [1, 2, 3]
    assert [r["crr"] for r in strict] == [100, 0, 0]
    matched = [r for r in rows if r["alignment"] == "question_text_matched" and r["category"] == "Handwritten"]
    assert [r["crr"] for r in matched] == [100, 0, 100]
    assert all(r["count_mismatch"] for r in rows)


def test_duplicates_one_to_one_no_fuzzy_or_answer_based_matching(env):
    cfg = load_config(env["cfg_dir"], ROOT)
    rows = score([("same", "a"), ("same", "b"), ("other", "c")],
                 [("same", "b"), ("same", "a"), ("othe", "c")], cfg)
    matched = [r for r in rows if r["alignment"] == "question_text_matched" and r["category"] == "Handwritten"]
    assert [r["prediction_position"] for r in matched] == [1, 2, None, 3]
    assert all(not r["pair_exact"] for r in matched)
    assert matched[-1]["question_number"] is None and matched[-1]["char_ins"] == 1


def test_no_set_or_split_pooling_and_printed_labels_not_invented(env):
    cfg = load_config(env["cfg_dir"], ROOT)
    rows = []
    for split in ("val", "test"):
        for set_id in ("S1", "S2", "S3", "S4"):
            rows.extend(score([("numbered math item", "a")], [("numbered math item", "a")], cfg, set_id, split))
    summary = evaluator.summarize_questions(rows)
    assert len(summary) == 2 * 4 * 2 * 2
    assert all(r["question_number"] == r["intended_question_label"] == 1 for r in summary)
    assert all(r["printed_label"] is None for r in summary)
    assert all(r["num_sheets"] == 1 and r["macro_crr"] == 100 for r in summary)


def test_unrecoverable_empty_answers_and_insertions(env):
    cfg = load_config(env["cfg_dir"], ROOT)
    rows = score([("one", "na"), ("two", "a")], [], cfg)
    strict = [r for r in rows if r["alignment"] == "strict_position" and r["category"] == "Handwritten"]
    assert strict[0]["crr"] is None and strict[1]["crr"] == 0
    rows = score([("one", "a")], [("one", "a"), ("extra", "b")], cfg)
    strict = [r for r in rows if r["alignment"] == "strict_position" and r["category"] == "Handwritten"]
    assert sum(r["char_edits"] for r in strict) == 1
    assert strict[-1]["question_number"] is None


def test_question_aggregation_floors_and_empty_reference_conventions(env):
    cfg = load_config(env["cfg_dir"], ROOT)
    rows = []
    for qa, prediction in (
        ([("q", "a")], [("q", "a")]),
        ([("q", "a")], [("q", "b b b")]),
        ([("q", "na")], [("q", "insert")]),
    ):
        rows.extend(score(qa, prediction, cfg))
    result = next(r for r in evaluator.summarize_questions(rows)
                  if r["alignment"] == "strict_position" and r["category"] == "Handwritten")
    assert result["macro_crr"] == result["macro_wrr"] == 50
    assert result["corpus_crr"] == result["corpus_wrr"] == 0
    assert result["num_reference_items"] == 3


def test_baseline_and_reference_emit_additive_question_reports(env):
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 0
    run = latest(env, "zs_tiny_a_P0")
    out = run.path / run.meta["evaluations"][-1]["path"]
    for directory in (out, out / "reference_train_prior"):
        for filename in ("question_sample_metrics.csv", "question_metrics.csv",
                         "question_matched_diagnostics.csv", "question_metric_definitions.json"):
            assert (directory / filename).is_file()
    with (out / "question_metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {r["alignment"] for r in rows} == {"strict_position"}
    assert all(float(r["macro_crr"]) == 100 for r in rows if r["macro_crr"])
    with (out / "sample_metrics.csv").open() as f:
        assert all(float(r["crr"]) == 100 for r in csv.DictReader(f))
