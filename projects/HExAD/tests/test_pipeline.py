"""End-to-end CLI tests with a fake engine (no GPU): run folders, resume, failures, evaluation, selection, comparison."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import signal

import yaml

from tests.conftest import SPLITS, cli, latest, latest_summary, raw_records, runs


def _set(env, section, key, value):
    data = yaml.safe_load((env["cfg_dir"] / "config.yaml").read_text())
    data[section][key] = value
    (env["cfg_dir"] / "config.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))


def _val(env, exp="zs_tiny_a_P0"):
    return latest_summary(latest(env, exp))["results"]["val"]


def test_run_creates_timestamped_folder_with_all_outputs(env):
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 0
    run = latest(env, "zs_tiny_a_P0")
    assert run.path.parent == env["out"] / "tiny_a" and len(run.path.name) == len("20261014_120000")
    m = json.loads((run.path / "run.json").read_text())
    assert m["status"] == "completed" and m["model"]["revision"] == "a" * 40 and m["prompt"]["sha256"]
    assert m["layout"]["strategy"] == "data_parallel" and m["precision"]["quantization"] is None
    assert m["invocations"][0]["git"] and m["integrity"]["duplicate_records"] == 0
    for rel in ("config_snapshot.yaml", "runtime_stats.json", "predictions/raw_predictions.jsonl",
                "predictions/merged_predictions.jsonl", "logs/worker0.log.jsonl"):
        assert (run.path / rel).is_file(), rel
    eval_dir = run.path / m["evaluations"][0]["path"]
    for name in ("processed_predictions.jsonl", "sample_metrics.csv", "summary_metrics.json", "failed_samples.csv",
                 "experiment_config.yaml", "reference_train_prior/summary_metrics.json"):
        assert (eval_dir / name).is_file(), name
    rows = list(csv.DictReader(open(eval_dir / "sample_metrics.csv")))
    assert {r["crr"] for r in rows} == {"100.0"} and {r["wrr"] for r in rows} == {"100.0"}  # per-sheet CRR/WRR saved
    block = _val(env)
    assert block["num_sheets"] == len(SPLITS["val"]) and block["macro_crr"] == 100 and block["corpus_wrr"] == 100
    assert block["macro_cer"] == 0  # CER/WER kept as secondary
    stats = json.loads((run.path / "runtime_stats.json").read_text())["latest"]
    assert stats["completed"] == len(SPLITS["val"]) and stats["throughput_sheets_per_hour"] > 0


def test_every_new_run_gets_a_new_folder_and_old_results_are_untouched(env):
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 0
    first = latest(env, "zs_tiny_a_P0")
    digest = hashlib.sha256((first.path / "predictions" / "raw_predictions.jsonl").read_bytes()).hexdigest()
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 0
    assert len(runs(env, "zs_tiny_a_P0")) == 2
    assert hashlib.sha256((first.path / "predictions" / "raw_predictions.jsonl").read_bytes()).hexdigest() == digest
    assert cli(env, "evaluate", "--run", str(first.path)) == 0  # re-evaluation -> another eval folder, none replaced
    assert len(list((first.path / "eval").iterdir())) == 2


def test_resume_skips_completed_and_retries_failed(env):
    env["fake"].fail_sheets = {"V2"}
    assert cli(env, "infer", "--experiments", "zs_tiny_a_P0") == 1
    run = latest(env, "zs_tiny_a_P0")
    assert json.loads((run.path / "run.json").read_text())["status"] == "completed_with_failures"
    assert sorted(r["sheet_id"] for r in raw_records(run)) == ["V1", "V3", "V4"]
    env["fake"].fail_sheets, calls = set(), env["fake"].calls
    assert cli(env, "run", "--resume", str(run.path)) == 0
    assert env["fake"].calls == calls + 1  # only the failed sheet
    assert sorted(r["sheet_id"] for r in raw_records(run)) == ["V1", "V2", "V3", "V4"]
    assert len(runs(env, "zs_tiny_a_P0")) == 1
    builds = env["fake"].builds
    assert cli(env, "infer", "--resume", str(run.path)) == 0  # nothing pending -> no model load
    assert env["fake"].builds == builds


def test_resume_refuses_a_changed_setup_or_another_experiment(env):
    assert cli(env, "infer", "--experiments", "zs_tiny_a_P0", "--max-sheets", "2") == 0
    run = latest(env, "zs_tiny_a_P0")
    assert cli(env, "infer", "--resume", str(run.path), "--experiments", "zs_tiny_b_P0") == 2
    _set(env, "generation", "max_new_tokens", 1024)
    assert cli(env, "infer", "--resume", str(run.path)) == 2
    assert cli(env, "infer", "--experiments", "zs_tiny_a_P0", "--max-sheets", "2") == 0  # new setup = new run
    assert len(runs(env, "zs_tiny_a_P0")) == 2


def test_downstream_changes_never_rerun_inference(env):
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 0
    calls = env["fake"].calls
    _set(env, "postprocessing", "answer_separator", "  ")
    assert cli(env, "postprocess", "--experiments", "zs_tiny_a_P0") == 0
    assert cli(env, "evaluate", "--experiments", "zs_tiny_a_P0") == 0
    assert env["fake"].calls == calls


def test_p0_and_p1_are_separate_runs_with_different_fingerprints(env):
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", "zs_tiny_a_P1") == 0
    p0, p1 = latest(env, "zs_tiny_a_P0").meta, latest(env, "zs_tiny_a_P1").meta
    assert p0["fingerprint"] != p1["fingerprint"]
    assert p1["payload"]["preprocessing"]["steps"] == ["deskew", "denoise", "contrast"]
    assert all(r["image_meta"]["A"]["applied"] for r in raw_records(latest(env, "zs_tiny_a_P1")))


def test_placeholder_prompt_and_hash_mismatch_are_refused(env):
    env["prompt"].write_text("[PLACEHOLDER] draft", encoding="utf-8")
    assert cli(env, "infer", "--experiments", "zs_tiny_a_P0") == 2
    assert not runs(env)
    assert cli(env, "infer", "--experiments", "zs_tiny_a_P0", "--allow-placeholder-prompt") == 0
    env["prompt"].write_text("final prompt", encoding="utf-8")
    _set(env, "prompt", "expected_sha256", "0" * 64)
    assert cli(env, "infer", "--experiments", "zs_tiny_a_P0") == 2


def test_retry_then_success_and_oom_is_classified(env):
    class OutOfMemoryError(RuntimeError):
        pass

    def fail_first(n):
        if n == 1:
            raise OutOfMemoryError("CUDA out of memory (simulated)")

    env["fake"].on_call = fail_first
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", "--max-sheets", "2") == 0
    run = latest(env, "zs_tiny_a_P0")
    failures = [json.loads(line) for line in (run.path / "predictions" / "failures.jsonl").read_text().splitlines()]
    assert len(failures) == 1 and failures[0]["oom"] and not failures[0]["final"]
    assert sorted(r["attempts"] for r in raw_records(run)) == [1, 2]


def test_persistent_failure_is_reported_and_evaluation_refuses_incomplete(env):
    env["fake"].fail_sheets = {"V1"}
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 2
    run = latest(env, "zs_tiny_a_P0")
    eval_dir = next((run.path / "eval").iterdir())
    rows = list(csv.DictReader(open(eval_dir / "failed_samples.csv")))
    assert [(r["sheet_id"], r["stage"], r["error_type"]) for r in rows] == [("V1", "inference", "RuntimeError")]


def test_unrecoverable_output_scores_zero_crr(env):
    env["fake"].mode = "garbage"
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 0
    block = _val(env)
    assert block["json_validity_rate"] == 0 and block["macro_crr"] == 0 and block["macro_cer"] == 1.0
    assert block["output_recovery"]["unrecoverable"] == len(SPLITS["val"])


def test_sigterm_stops_cleanly_and_resume_completes(env):
    env["fake"].on_call = lambda n: os.kill(os.getpid(), signal.SIGTERM) if n == 1 else None
    assert cli(env, "infer", "--experiments", "zs_tiny_a_P0") == 1
    run = latest(env, "zs_tiny_a_P0")
    assert json.loads((run.path / "run.json").read_text())["status"] == "interrupted"
    env["fake"].on_call = None
    assert cli(env, "run", "--resume", str(run.path)) == 0
    assert sorted(r["sheet_id"] for r in raw_records(run)) == sorted(SPLITS["val"])


def test_corrupt_image_is_a_data_failure(env):
    (env["data"]["image_root"] / "val" / "V1A.jpg").write_bytes(b"not a jpeg")
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 2  # incomplete -> evaluation refused
    run = latest(env, "zs_tiny_a_P0")
    assert sorted(r["sheet_id"] for r in raw_records(run)) == ["V2", "V3", "V4"]
    rows = list(csv.DictReader(open(next((run.path / "eval").iterdir()) / "failed_samples.csv")))
    assert [(r["sheet_id"], r["stage"]) for r in rows] == [("V1", "image_preparation")]


def test_selection_uses_validation_crr_and_compare_reports_pairs(env):
    assert cli(env, "run", "--experiments", "zs_tiny_b_P0") == 0
    env["fake"].mode = "partial"
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", "zs_tiny_a_P1") == 0
    assert cli(env, "select-model") == 0
    sel = json.loads(next((env["out"] / "selection").glob("*/zero_shot_selection.json")).read_text())
    assert sel["selected_model"] == "tiny_b" and sel["criterion"]["metric"] == "macro_crr"
    assert cli(env, "compare", "--split", "val") == 0
    comp = json.loads(next((env["out"] / "comparison").glob("*/comparison.json")).read_text())
    assert {p["comparison"] for p in comp["paired"]} == {"P1_minus_P0", "minus_train_prior"}
    assert [r["exp_id"] for r in comp["experiments"]][0] == "ref_train_prior" and len(comp["experiments"]) == 4
    assert all(r["run_dir"] for r in comp["experiments"][1:])
    assert cli(env, "compare", "--split", "val") == 0  # never overwritten: a second timestamped folder
    assert len(list((env["out"] / "comparison").iterdir())) == 2


def test_selection_refuses_capped_runs(env):
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", "zs_tiny_b_P0", "--max-sheets", "2") == 0
    assert cli(env, "select-model") == 2


def test_reference_command_needs_no_inference_and_guards_test(env):
    assert cli(env, "reference", "--split", "val") == 0
    ref = json.loads(next((env["out"] / "train_prior").glob("*/summary_metrics.json")).read_text())
    assert ref["prior"]["in_sample"] is False and env["fake"].builds == 0
    assert cli(env, "reference", "--split", "test") == 2


def test_language_prior_diagnostics(env):
    for mode in ("perfect", "copy_printed", "prior"):
        env["fake"].mode = mode
        assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 0
        d = _val(env)["diagnostics"]
        if mode == "perfect":
            assert d["printed_copy"]["rate"] == 0 and d["prior_answer"]["rate"] == 0
        if mode == "copy_printed":
            assert d["printed_copy"]["rate"] == 1.0 and d["views"]["excluding_copy_questions"]["macro_crr"] == 100
        if mode == "prior":
            assert d["prior_answer"]["rate"] == 1.0


def test_jsonl_partial_tail_is_repaired(tmp_path):
    from hexad_ocr.utils.io_utils import append_jsonl, iter_jsonl

    path = tmp_path / "x.jsonl"
    append_jsonl({"a": 1}, path)
    with open(path, "ab") as handle:
        handle.write('{"b": "क'.encode("utf-8")[:-1])
    assert [r for _, r in iter_jsonl(path)] == [{"a": 1}]
    append_jsonl({"c": 2}, path)
    assert [r for _, r in iter_jsonl(path)] == [{"a": 1}, {"c": 2}]
