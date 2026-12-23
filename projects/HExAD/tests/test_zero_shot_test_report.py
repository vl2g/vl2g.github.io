"""Synthetic-only tests: never access real TEST labels or invoke a VLM."""

import json

import pytest
import yaml

import evaluate_zero_shot_test as report
from hexad_ocr.config import load_config
from hexad_ocr.run_store import create_run, open_run
from tests.conftest import ROOT, QUESTIONS, SPLITS, answers_for, set_of
from hexad_ocr.utils.io_utils import write_csv, write_jsonl


@pytest.fixture(autouse=True)
def report_image_manifest(env):
    path = env["tmp"] / "image_manifest.csv"
    write_csv([
        {"sheet_id": sid, "set_id": set_of(sid), "side": side, "split": split}
        for split, ids in SPLITS.items() for sid in ids for side in "AB"
    ], path, ("sheet_id", "set_id", "side", "split"))
    config_path = env["cfg_dir"] / "config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["data"]["image_manifest"] = str(path)
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True))


def make_run(env, split="test", profile="P0", text=None):
    cfg = load_config(env["cfg_dir"], ROOT)
    exp_id = f"zs_tiny_a_{profile}"
    run = create_run(env["out"], "tiny_a", {
        "kind": "inference", "exp_id": exp_id, "final": split == "test",
        "experiment": {"kind": "zero_shot", "preprocessing": profile, "training_run": None},
        "model": {"kind": "zero_shot", "hf_id": "Fake/Tiny-A"},
        "selection": {"split": split, "max_sheets": None, "sheet_ids": None}, "fingerprint": "fixed",
    }, cfg.effective())
    records = [{
        "split": split, "sheet_id": sid, "exp_id": exp_id, "fingerprint": "fixed", "status": "ok",
        "raw_text": text if text is not None else json.dumps({
            "answers": [{"question": q, "answer": a} for q, a in zip(QUESTIONS, answers_for(sid))]
        }, ensure_ascii=False),
    } for sid in SPLITS[split]]
    write_jsonl(records, run.raw_path)
    return cfg, run, records


def test_discovery_excludes_train_validation_and_fine_tuned(env):
    _, test, _ = make_run(env)
    make_run(env, "val")
    make_run(env, "train")
    _, ft, _ = make_run(env, profile="P1")
    ft.meta["experiment"]["kind"] = "fine_tuned"
    ft.save()
    assert [r.path for r in report.discover_runs(env["out"])] == [test.path]
    with pytest.raises(ValueError, match="zero-shot TEST"):
        report.discover_runs(env["out"], [ft.path])


def test_predictions_reject_missing_foreign_duplicate_and_partial(env):
    _, run, records = make_run(env)
    expected = set(SPLITS["test"])
    assert set(report.load_test_predictions(run, expected)) == expected
    variants = [
        (records[:1], RuntimeError),
        (records + [records[0]], ValueError),
        ([{**records[0], "split": "val"}, records[1]], ValueError),
        ([{**records[0], "fingerprint": "foreign"}, records[1]], ValueError),
        ([{**records[0], "sheet_id": "V1"}, records[1]], ValueError),
    ]
    for payload, error in variants:
        write_jsonl(payload, run.raw_path)
        with pytest.raises(error):
            report.load_test_predictions(run, expected)
    run.raw_path.write_bytes(b'{"incomplete":')
    with pytest.raises(ValueError, match="tail"):
        report.load_test_predictions(run, expected)


def test_category_text_order_normalization_and_empty_answers(env):
    cfg, _, _ = make_run(env)
    texts = report.category_texts([("Q\u200b  1", "na"), ("Q 2", " A\n B ")], ["na"], cfg)
    assert texts == {"Printed": "Q 1 Q 2", "Handwritten": "A B", "Overall": "Q 1 Q 2 A B"}


def test_full_report_only_four_metrics_and_perfect_parity(env, monkeypatch):
    cfg, run, _ = make_run(env)
    ctx = report.RunContext(cfg, report.logging.getLogger("test"), [], final=True)
    original_bytes = run.raw_path.read_bytes()
    original_run = run.path.joinpath("run.json").read_bytes()
    calls = []
    real_build = report.build_dataset

    def test_only(*args, **kwargs):
        calls.append(args[2])
        assert args[2] == ["test"]
        return real_build(*args, **kwargs)

    monkeypatch.setattr(report, "build_dataset", test_only)
    out = report.evaluate(cfg, [run], ctx)
    summary = json.loads((out / "zero_shot_test_metrics.json").read_text())
    assert summary["split"] == "test" and summary["num_sheets"] == 2 and calls == [["test"]]
    assert summary["metrics"] == list(report.METRICS)
    assert [r["category"] for r in summary["results"]] == list(report.CATEGORIES)
    for row in summary["results"]:
        assert all(row[key] == 100.0 for key in report.METRICS)
        assert set(row) == set(report.COLUMNS)
    assert run.raw_path.read_bytes() == original_bytes
    assert run.path.joinpath("run.json").read_bytes() == original_run
    assert (out / "zero_shot_test_metrics.csv").is_file()
    assert (out / "zero_shot_test_metrics.md").is_file()
    assert (out / "zero_shot_test_question_metrics.csv").is_file()
    assert (out / "zero_shot_test_question_matched_diagnostics.csv").is_file()
    assert report.evaluate(cfg, [run], ctx) != out  # Never overwrite an earlier report.


def test_protection_blocks_label_access(env, monkeypatch):
    cfg, run, _ = make_run(env)
    monkeypatch.setattr(report, "build_dataset", lambda *a, **k: pytest.fail("labels accessed"))
    ctx = report.RunContext(cfg, report.logging.getLogger("test"), [])
    with pytest.raises(PermissionError):
        report.evaluate(cfg, [run], ctx)
    ctx.final = True
    env["git"]["status"] = "?? new.py"
    with pytest.raises(PermissionError, match="clean git"):
        report.evaluate(cfg, [run], ctx)


def test_unrecoverable_and_repaired_outputs_follow_existing_parser(env):
    cfg, run, records = make_run(env, text="not JSON")
    index = report.build_dataset(cfg.base.data, cfg.base.ground_truth, ["test"],
                                load_ground_truth=True, allow_protected=True)
    rows = report.score_run(cfg, run, {r["sheet_id"]: r for r in records}, index.sheets)
    assert all(row[key] == 0.0 for row in rows for key in report.METRICS)
    cfg, run, records = make_run(env)
    for rec in records:
        rec["raw_text"] = rec["raw_text"].replace('}, {', '} {')  # Fixed missing-comma repair.
    rows = report.score_run(cfg, run, {r["sheet_id"]: r for r in records}, index.sheets)
    assert all(row[key] == 100.0 for row in rows for key in report.METRICS)


def test_macro_floors_per_sheet_not_after_averaging(env):
    cfg, run, _ = make_run(env)
    from types import SimpleNamespace
    sheets = [SimpleNamespace(sheet_id="X1", qa=(("q", "a"),)),
              SimpleNamespace(sheet_id="X2", qa=(("q", "a"),))]
    records = {
        "X1": {"raw_text": '{"answers":[{"question":"q","answer":"a"}]}'},
        "X2": {"raw_text": '{"answers":[{"question":"q","answer":"x x x"}]}'},
    }
    handwritten = report.score_run(cfg, run, records, sheets)[1]
    assert handwritten["macro_crr"] == 50.0 and handwritten["macro_wrr"] == 50.0
    assert handwritten["corpus_crr"] == 0.0 and handwritten["corpus_wrr"] == 0.0


def test_duplicate_experiments_and_snapshot_drift_rejected(env):
    cfg, run, _ = make_run(env)
    make_run(env)
    with pytest.raises(ValueError, match="Multiple TEST runs"):
        report.discover_runs(env["out"])
    run = open_run(run.path)
    changed = cfg.base.postprocessing.model_copy(update={"salvage_items": False})
    cfg.base = cfg.base.model_copy(update={"postprocessing": changed})
    with pytest.raises(ValueError, match="postprocessing differs"):
        report.verify_snapshot(cfg, run)


def test_empty_reference_excluded_from_macro_but_insertions_count_in_corpus(env):
    from types import SimpleNamespace

    cfg, run, _ = make_run(env)
    sheets = [SimpleNamespace(sheet_id="X1", qa=(("", "na"),)),
              SimpleNamespace(sheet_id="X2", qa=(("q", "a"),))]
    records = {
        "X1": {"raw_text": '{"answers":[{"question":"","answer":"b"}]}'},
        "X2": {"raw_text": '{"answers":[{"question":"q","answer":"a"}]}'},
    }
    handwritten = report.score_run(cfg, run, records, sheets)[1]
    assert handwritten["macro_crr"] == handwritten["macro_wrr"] == 100.0
    assert handwritten["corpus_crr"] == handwritten["corpus_wrr"] == 0.0


def test_categories_remain_separate_and_salvage_preserves_duplicates(env):
    from types import SimpleNamespace

    cfg, run, _ = make_run(env)
    sheets = [SimpleNamespace(sheet_id="X1", qa=(("q", "a"), ("q", "a")))]
    # Two complete repeated items survive the existing salvage policy; the third is truncated.
    raw = '{"answers":[{"question":"x","answer":"a"},{"question":"x","answer":"a"},{"question":'
    rows = report.score_run(cfg, run, {"X1": {"raw_text": raw}}, sheets)
    assert rows[0]["macro_crr"] < 100.0
    assert rows[1]["macro_crr"] == rows[1]["macro_wrr"] == 100.0
    assert rows[2]["macro_crr"] < 100.0


def test_profiles_kept_separate_and_changed_report_inputs_locked(env):
    cfg, p0, records = make_run(env)
    _, p1, _ = make_run(env, profile="P1")
    ctx = report.RunContext(cfg, report.logging.getLogger("test"), [], final=True)
    out = report.evaluate(cfg, [p0, p1], ctx)
    rows = json.loads((out / "zero_shot_test_metrics.json").read_text())["results"]
    assert len(rows) == 6
    assert {r["preprocessing"] for r in rows} == {"P0", "P1"}
    records[0]["raw_text"] = "invalid"
    write_jsonl(records, p0.raw_path)
    with pytest.raises(PermissionError, match="different settings"):
        report.evaluate(cfg, [p0], ctx)


def test_no_test_predictions_does_not_access_labels(env, monkeypatch):
    cfg, _, _ = make_run(env, split="val")
    monkeypatch.setattr(report, "build_dataset", lambda *a, **k: pytest.fail("labels accessed"))
    ctx = report.RunContext(cfg, report.logging.getLogger("test"), [], final=True)
    with pytest.raises(ValueError, match="No zero-shot TEST"):
        report.evaluate(cfg, report.discover_runs(env["out"]), ctx)


def test_standalone_strict_and_matched_outputs_diverge_on_reorder(env):
    import csv

    cfg, run, records = make_run(env)
    for rec in records:
        payload = json.loads(rec["raw_text"])
        payload["answers"].reverse()
        rec["raw_text"] = json.dumps(payload, ensure_ascii=False)
    write_jsonl(records, run.raw_path)
    ctx = report.RunContext(cfg, report.logging.getLogger("test"), [], final=True)
    out = report.evaluate(cfg, [run], ctx)
    with (out / "zero_shot_test_question_metrics.csv").open() as f:
        strict = list(csv.DictReader(f))
    with (out / "zero_shot_test_question_matched_diagnostics.csv").open() as f:
        matched = list(csv.DictReader(f))
    assert {r["alignment"] for r in strict} == {"strict_position"}
    assert {r["alignment"] for r in matched} == {"question_text_matched"}
    assert any(float(r["pair_exact_accuracy"]) == 0 for r in strict)
    assert all(float(r["pair_exact_accuracy"]) == 1 for r in matched)
    assert all(float(r["position_accuracy"]) == 0 for r in matched if r["question_number"] != "2")
    assert all(r["printed_label"] == "" for r in strict)
