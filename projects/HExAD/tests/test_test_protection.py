"""Test-split protection (REVIEW C4): test is used ONLY to compute final metrics."""

from __future__ import annotations

import json

import yaml

from tests.conftest import SPLITS, cli, latest, runs

FINAL = ("--split", "test", "--final")


def _set(env, section, key, value):
    data = yaml.safe_load((env["cfg_dir"] / "config.yaml").read_text())
    data[section][key] = value
    (env["cfg_dir"] / "config.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))


def _lock(env):
    return json.loads((env["out"] / "audit" / "test_lock.json").read_text())


def test_test_requires_final_and_is_audited(env):
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", "--split", "test") == 2
    assert not runs(env)
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", *FINAL) == 0
    audit = [json.loads(x) for x in (env["out"] / "audit" / "test_access.jsonl").read_text().splitlines()]
    assert {a["stage"] for a in audit} >= {"infer", "postprocess", "evaluate"}


def test_test_subsets_are_refused(env):
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", *FINAL, "--max-sheets", "1") == 2
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", *FINAL, "--sheet-ids", "X1") == 2
    assert cli(env, "reference", "--split", "test", "--final", "--max-sheets", "1") == 2
    assert cli(env, "compare", "--split", "test", "--final", "--max-sheets", "5") == 2
    assert not runs(env) and env["fake"].calls == 0


def test_test_needs_clean_committed_tree(env):
    env["git"]["status"] = " M src/inference.py"
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", *FINAL) == 2
    env["git"].update(status="", commit=None)
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", *FINAL) == 2
    assert env["fake"].calls == 0


def test_test_lock_allows_resume_but_refuses_new_folders_and_changes(env):
    env["fake"].fail_sheets = {"X1"}
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", *FINAL) == 2  # incomplete: X1 failed
    run = latest(env, "zs_tiny_a_P0")
    entry = _lock(env)["zs_tiny_a_P0/test"]
    assert entry["run_dir"] == str(run.path) and entry["unlocks"] == []
    env["fake"].fail_sheets = set()
    assert cli(env, "run", "--resume", str(run.path), "--final") == 0          # same folder, same settings
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", *FINAL) == 2       # a second test run (new folder)
    _set(env, "generation", "max_new_tokens", 1024)
    assert cli(env, "run", "--resume", str(run.path), "--final") == 2          # changed setup
    assert len(runs(env, "zs_tiny_a_P0")) == 1


def test_evaluation_only_changes_on_test_are_locked_too(env):
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", *FINAL) == 0
    _set(env, "postprocessing", "salvage_items", False)
    assert cli(env, "evaluate", "--experiments", "zs_tiny_a_P0", *FINAL) == 2


def test_unlock_reruns_and_reports_the_reason(env):
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", *FINAL) == 0
    first = latest(env, "zs_tiny_a_P0")
    reason = "GPU node failure corrupted the first run"
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", *FINAL, "--unlock-test", reason) == 0
    entry = _lock(env)["zs_tiny_a_P0/test"]
    assert [u["reason"] for u in entry["unlocks"]] == [reason] and entry["unlocks"][0]["previous_run_dir"] == str(first.path)
    summary = json.loads((latest(env, "zs_tiny_a_P0").path / latest(env, "zs_tiny_a_P0").meta["evaluations"][-1]["path"]
                          / "summary_metrics.json").read_text())
    assert summary["test_lock"]["unlocks"][0]["reason"] == reason
    assert (first.path / "run.json").is_file()  # the first run is kept


def test_unlock_without_final_is_refused(env):
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", "--unlock-test", "x") == 2


def test_validate_data_never_touches_test_without_final(env):
    assert cli(env, "validate-data") == 0
    report = json.loads(next((env["out"] / "data_validation").glob("*/data_report.json")).read_text())
    assert isinstance(report["test_files_only"], str) and not (env["out"] / "audit" / "test_access.jsonl").exists()
    assert cli(env, "validate-data", "--final") == 0
    reports = sorted((env["out"] / "data_validation").glob("*/data_report.json"))
    assert json.loads(reports[-1].read_text())["test_files_only"]["valid_sheets_per_split"] == {"test": len(SPLITS["test"])}
