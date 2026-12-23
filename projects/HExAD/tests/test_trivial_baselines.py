"""Synthetic baseline tests; no real TEST labels or image reads."""

import json
import logging
from dataclasses import replace

import pytest

import evaluate_trivial_baselines as baseline
from hexad_ocr.config import load_config
from hexad_ocr.data_loader import AnswerSheet
from tests.conftest import ROOT
from hexad_ocr.utils.io_utils import iter_jsonl


def setup(env):
    cfg = load_config(env["cfg_dir"], ROOT)
    settings = baseline.BaselineConfig(
        seed=42, expected_train_sheets=3, expected_test_sheets=2,
        expected_sets=["S1", "S2"], excluded_train_sheet_ids=[],
    )
    ctx = baseline.RunContext(cfg, logging.getLogger("test"), [], final=True)
    return cfg, settings, ctx


def test_majority_and_whole_sheet_random_are_train_only_and_seeded(env):
    cfg, settings, _ = setup(env)
    train_members, targets = baseline.load_membership(cfg, settings)
    train = baseline.load_annotations(cfg, train_members, "train")
    predictions, table = baseline.generate_predictions(cfg, train, targets, settings.seed)
    repeated, repeated_table = baseline.generate_predictions(cfg, train[::-1], targets[::-1], settings.seed)
    assert predictions == repeated and table == repeated_table
    train_by_id = {s.sheet_id: s for s in train}
    for rec in predictions["random_training_sheet"]:
        source = train_by_id[rec["source_train_sheet_id"]]
        assert source.set_id == rec["set_id"]
        # All question slots come from a single source, not independent draws.
        expected = baseline.postprocess(
            baseline.target_json(source.qa, cfg.base.output_schema, cfg.base.postprocessing,
                                 cfg.base.ground_truth.empty_answer_tokens),
            cfg.base.postprocessing, cfg.base.output_schema,
        )
        assert rec["items"] == expected.items
    with pytest.raises(ValueError, match="TRAIN"):
        baseline.generate_predictions(cfg, [replace(train[0], split="test")], targets, 42)
    with pytest.raises(ValueError, match="TEST"):
        baseline.generate_predictions(cfg, train, [{**targets[0], "split": "val"}], 42)


def test_majority_per_set_question_ties_and_unanswered(env):
    cfg, _, _ = setup(env)
    def sheet(sid, set_id, qa):
        return AnswerSheet(sid, "train", set_id, (), ROOT / "unused", tuple(qa))
    train = [
        sheet("a", "S1", [("q1", " Delhi\n"), ("q2", "na")]),
        sheet("b", "S1", [("q1", "Delhi"), ("q2", "NA")]),
        sheet("c", "S1", [("q1", "Other"), ("q2", "one")]),
        sheet("d", "S2", [("q1", "z"), ("q2", "b")]),
        sheet("e", "S2", [("q1", "a"), ("q2", "c")]),
    ]
    targets = [{"sheet_id": sid, "split": "test", "set_id": set_id}
               for sid, set_id in (("x", "S1"), ("y", "S1"), ("z", "S2"))]
    predictions, table = baseline.generate_predictions(cfg, train, targets, 42)
    majority = predictions["question_majority"]
    assert table["S1|0"]["answer"] == "Delhi" and table["S1|0"]["count"] == 2
    assert table["S1|1"]["answer"] == ""
    assert table["S2|0"]["answer"] == "a"  # Lexicographically smallest normalized tie.
    assert majority[0]["items"] == majority[1]["items"]
    assert majority[2]["items"][0]["answer"] == "a"
    assert all(r["source_train_sheet_id"] is None for r in majority)


def test_predictions_persist_before_test_gt_and_images_never_loaded(env, monkeypatch):
    cfg, settings, ctx = setup(env)
    real_load = baseline.load_annotations
    seen = []

    def checked_load(config, members, split):
        seen.append(split)
        if split == "test":
            outputs = list((cfg.output_root / "trivial_baselines").iterdir())
            assert len(outputs) == 1
            for name in baseline.BASELINES:
                records = list(iter_jsonl(outputs[-1] / name / "predictions.jsonl"))
                assert len(records) == 2
                assert {r["sheet_id"] for _, r in records} == {"X1", "X2"}
        return real_load(config, members, split)

    monkeypatch.setattr(baseline, "load_annotations", checked_load)
    from PIL import Image
    monkeypatch.setattr(Image, "open", lambda *a, **k: pytest.fail("Image was opened"))
    out = baseline.run_baselines(ctx, settings)
    assert seen == ["train", "test"]
    assert json.loads((out / "run.json").read_text())["status"] == "completed"
    comparison = json.loads((out / "comparison.json").read_text())
    assert len(comparison["results"]) == 2
    for name in baseline.BASELINES:
        for filename in ("sample_metrics.csv", "summary_metrics.json", "question_metrics.csv",
                         "question_sample_metrics.csv", "question_matched_diagnostics.csv"):
            assert (out / name / filename).is_file()
        summary = json.loads((out / name / "summary_metrics.json").read_text())
        assert set(summary["results"]) == set(baseline.RATE_KEYS)
        assert summary["num_sheets"] == 2 and summary["handwritten_only"]
    monkeypatch.setattr(baseline, "load_annotations", real_load)
    again = baseline.run_baselines(ctx, settings)
    assert out != again
    assert (out / "comparison.csv").read_bytes() == (again / "comparison.csv").read_bytes()


def test_test_gt_never_affects_predictions(env, monkeypatch):
    cfg, settings, ctx = setup(env)
    first = baseline.run_baselines(ctx, settings)
    # Changing evaluation targets cannot change either prediction generator.
    for path in (env["data"]["gt_root"] / "test").glob("*.json"):
        payload = json.loads(path.read_text())
        for item in payload:
            item["answer"] = "completely different target"
            item["question"] = "different printed question"
        path.write_text(json.dumps(payload))
    second = baseline.run_baselines(ctx, settings)
    for name in baseline.BASELINES:
        assert (first / name / "predictions.jsonl").read_bytes() == (second / name / "predictions.jsonl").read_bytes()
    assert (first / "comparison.csv").read_bytes() != (second / "comparison.csv").read_bytes()


def test_guards_and_seed_change_lock(env, monkeypatch):
    cfg, settings, ctx = setup(env)
    real_load = baseline.load_annotations
    monkeypatch.setattr(baseline, "load_annotations", lambda *a: pytest.fail("Annotations accessed before guard"))
    ctx.final = False
    with pytest.raises(PermissionError):
        baseline.run_baselines(ctx, settings)
    ctx.final = True
    env["git"]["status"] = " M evaluator.py"
    with pytest.raises(PermissionError, match="clean git"):
        baseline.run_baselines(ctx, settings)
    env["git"]["status"] = ""
    monkeypatch.setattr(baseline, "load_annotations", real_load)
    baseline.run_baselines(ctx, settings)
    with pytest.raises(PermissionError, match="different settings"):
        baseline.run_baselines(ctx, settings.model_copy(update={"seed": 43}))


def test_counts_and_explicit_exclusions_fail_loudly(env):
    cfg, settings, _ = setup(env)
    with pytest.raises(ValueError, match="counts"):
        baseline.load_membership(cfg, settings.model_copy(update={"expected_train_sheets": 1894}))
    with pytest.raises(ValueError, match="not TRAIN"):
        baseline.load_membership(cfg, settings.model_copy(update={"excluded_train_sheet_ids": ["X1"]}))
    with pytest.raises(ValueError, match="sets"):
        baseline.load_membership(cfg, settings.model_copy(update={"expected_sets": ["S1"]}))
    train, test = baseline.load_membership(cfg, settings)
    annotations = baseline.load_annotations(cfg, train, "train")
    with pytest.raises(ValueError, match="Inconsistent"):
        baseline.generate_predictions(cfg, [
            replace(s, qa=s.qa[:1]) if s.sheet_id == "T1" else s for s in annotations
        ], test, 42)


def test_sheet_metrics_use_existing_normalization_floor_and_order(env):
    cfg, _, _ = setup(env)
    target = AnswerSheet("x", "test", "S1", (), ROOT / "unused", (("q", "a b"),))
    rec = {"baseline": "random_training_sheet", "split": "test", "sheet_id": "x", "set_id": "S1",
           "source_train_sheet_id": "T1", "hypothesis": "b a"}
    rows, summary = baseline.score_predictions(cfg, [rec], [target])
    expected = baseline.evaluator.sheet_metrics("a b", "b a")
    assert rows[0]["crr"] == expected["crr"] < 100
    assert rows[0]["wrr"] == expected["wrr"] == 0
    assert summary["macro_crr"] == summary["corpus_crr"] == expected["crr"]
    with pytest.raises(ValueError, match="membership"):
        baseline.score_predictions(cfg, [], [target])
