"""4-GPU layout, exclusive experiment lock, sequential execution, dynamic scheduling and prediction integrity."""

from __future__ import annotations

import json
import threading
import time

import pytest
import yaml

from tests.conftest import SPLITS, cli, latest, raw_records, runs
from hexad_ocr.utils.gpu_utils import ExperimentLock, ExperimentLockError, GpuAllocationError, choose_layout

IDS, PAIRS = [0, 1, 2, 3], [[0, 1], [2, 3]]


# ---------------------------------------------------------------- layout decision (pure)
@pytest.mark.parametrize("need, strategy, expected", [
    (9.0, "auto", (4, 1, "data_parallel")),
    (20.0, "auto", (2, 2, "hybrid_data_model_parallel")),
    (40.0, "auto", (1, 4, "model_parallel")),
    (9.0, "model_parallel", (1, 4, "model_parallel")),
    (9.0, "data_parallel", (4, 1, "data_parallel")),
])
def test_choose_layout(need, strategy, expected):
    lay = choose_layout(IDS, PAIRS, strategy, need, 15.25)
    assert (lay["replicas"], lay["gpus_per_replica"], lay["strategy"]) == expected
    assert sorted(g for grp in lay["groups"] for g in grp) == IDS  # always all 4 GPUs, each exactly once


def test_layout_uses_nvlink_pairs_and_refuses_impossible_or_wrong_gpu_count():
    assert choose_layout(IDS, PAIRS, "auto", 20.0, 15.25)["groups"] == PAIRS
    with pytest.raises(GpuAllocationError):
        choose_layout(IDS, PAIRS, "data_parallel", 20.0, 15.25)  # never quantise or offload instead
    with pytest.raises(GpuAllocationError):
        choose_layout(IDS, PAIRS, "auto", 70.0, 15.25)
    with pytest.raises(GpuAllocationError):
        choose_layout([0, 1, 2], PAIRS, "auto", 5.0, 15.25)


def test_config_requires_exactly_four_gpus():
    from pydantic import ValidationError

    from hexad_ocr.cli import PROJECT_ROOT
    from hexad_ocr.config import load_config

    for ids in ([0, 1, 2], [0, 1, 2, 2], [0, 1, 2, 3, 4]):
        with pytest.raises((ValidationError, ValueError)):
            load_config(PROJECT_ROOT / "configs", PROJECT_ROOT, {"base": {"gpus": {"ids": ids}}})


# ---------------------------------------------------------------- allocation in real runs
def test_small_model_runs_four_single_gpu_workers(env):
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 0
    m = latest(env, "zs_tiny_a_P0").meta
    assert m["layout"]["groups"] == [[0], [1], [2], [3]] and env["fake"].build_gpus == [1, 1, 1, 1]


def test_large_model_runs_two_replicas_on_nvlink_pairs(env):
    assert cli(env, "run", "--experiments", "zs_tiny_b_P0") == 0
    m = latest(env, "zs_tiny_b_P0").meta
    assert m["layout"]["strategy"] == "hybrid_data_model_parallel" and m["layout"]["groups"] == PAIRS
    assert env["fake"].build_gpus == [2, 2]


def test_strategy_override_and_refusal(env):
    assert cli(env, "infer", "--experiments", "zs_tiny_a_P0", "--gpu-strategy", "model_parallel") == 0
    assert latest(env, "zs_tiny_a_P0").meta["layout"]["groups"] == [IDS] and env["fake"].build_gpus == [4]
    assert cli(env, "infer", "--experiments", "zs_tiny_b_P0", "--gpu-strategy", "data_parallel") == 2
    assert not runs(env, "zs_tiny_b_P0")  # refused before any run folder was created


def test_busy_gpus_are_refused_before_a_run_folder_exists(env):
    env["gpus"]["used_mib"][2] = 5000
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 2
    assert not runs(env) and env["fake"].builds == 0


# ---------------------------------------------------------------- exclusive lock and sequential execution
def test_lock_blocks_a_second_gpu_command_and_is_released(env):
    lock = env["out"] / ".gpu.lock"
    with ExperimentLock(lock, "another experiment"):
        assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 2
        assert cli(env, "train", "--base-model", "tiny_a") == 2
        assert not runs(env) and env["fake"].builds == 0
        assert cli(env, "validate-data") == 0  # CPU-only commands do not take the GPU lock
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 0
    with ExperimentLock(lock, "free again"):
        pass


def test_lock_is_exclusive_between_holders(tmp_path):
    path = tmp_path / ".gpu.lock"
    with ExperimentLock(path, "first"):
        with pytest.raises(ExperimentLockError, match="first"):
            with ExperimentLock(path, "second"):
                pass


def test_experiments_run_one_after_another_with_gpu_release_checks(env):
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0", "zs_tiny_b_P0", "zs_tiny_a_P1") == 0
    order = env["fake"].build_exps
    first_change = [order[i] for i in range(len(order)) if i == 0 or order[i] != order[i - 1]]
    assert first_change == ["zs_tiny_a_P0", "zs_tiny_b_P0", "zs_tiny_a_P1"]  # never interleaved
    assert env["gpus"]["release_checks"] == 3  # between experiments + after the last
    a0, b0 = latest(env, "zs_tiny_a_P0").meta, latest(env, "zs_tiny_b_P0").meta
    assert a0["updated_at"] <= b0["created_at"]


def test_run_queue_executes_sequentially_and_records_progress(env):
    data = yaml.safe_load((env["cfg_dir"] / "experiments.yaml").read_text())
    data["queue"] = [{"experiments": "zs_tiny_a_P0", "split": "val", "max_sheets": 2},
                     {"experiments": "zs_tiny_b_P1", "split": "val", "max_sheets": 2}]
    (env["cfg_dir"] / "experiments.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    assert cli(env, "run-queue") == 0
    record = json.loads(next((env["out"] / "queue").glob("*/queue.json")).read_text())
    assert [o["exp_id"] for o in record["outcomes"]] == ["zs_tiny_a_P0", "zs_tiny_b_P1"]
    assert all(o["status"] == "completed" and o["run_dir"] for o in record["outcomes"])


def test_queue_must_not_contain_test(env):
    data = yaml.safe_load((env["cfg_dir"] / "experiments.yaml").read_text())
    data["queue"] = [{"experiments": "zs_tiny_a_P0", "split": "test"}]
    (env["cfg_dir"] / "experiments.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(ValueError, match="protected"):
        cli(env, "run-queue")


# ---------------------------------------------------------------- dynamic scheduling and integrity
def test_sheets_are_distributed_dynamically_and_merged_without_duplicates(env):
    def slow_on_worker_zero(n):
        if threading.current_thread().name == "vlm-worker-0":
            time.sleep(0.3)

    env["fake"].on_call = slow_on_worker_zero
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 0
    run = latest(env, "zs_tiny_a_P0")
    recs = raw_records(run)
    assert sorted(r["sheet_id"] for r in recs) == sorted(SPLITS["val"])  # each sheet exactly once
    assert all(set(r["image_meta"]) == {"A", "B"} for r in recs)        # Side-A and Side-B together
    assert len({r["worker"] for r in recs}) >= 2                         # work spread across replicas
    merged = [json.loads(x) for x in (run.path / "predictions" / "merged_predictions.jsonl").read_text().splitlines()]
    assert [r["sheet_id"] for r in merged] == sorted(SPLITS["val"])


def test_crashed_worker_task_is_requeued_and_restarted(env):
    def crash_once(n):
        if n == 1:
            raise SystemExit("simulated worker death")  # not an Exception: kills the worker loop

    env["fake"].on_call = crash_once
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 0
    run = latest(env, "zs_tiny_a_P0")
    stats = json.loads((run.path / "runtime_stats.json").read_text())["latest"]
    assert stats["requeued"] == 1 and stats["worker_restarts"] == 1
    assert sorted(r["sheet_id"] for r in raw_records(run)) == sorted(SPLITS["val"])


def test_merge_removes_duplicate_records(env):
    from hexad_ocr import experiment_runner as runner
    from hexad_ocr.run_store import open_run
    from hexad_ocr.utils.io_utils import append_jsonl

    assert cli(env, "infer", "--experiments", "zs_tiny_a_P0") == 0
    run = open_run(latest(env, "zs_tiny_a_P0").path)
    dup = raw_records(run)[0]
    append_jsonl({**dup, "raw_text": "late duplicate"}, run.raw_path)  # e.g. a worker died after writing
    integrity = runner.prediction_integrity(run, run.meta["fingerprint"], SPLITS["val"])
    assert integrity["duplicate_records"] == 1 and integrity["unique_sheets"] == len(SPLITS["val"])
    runner.write_merged_predictions(run, run.meta["fingerprint"], SPLITS["val"])
    merged = [json.loads(x) for x in (run.path / "predictions" / "merged_predictions.jsonl").read_text().splitlines()]
    assert len(merged) == len(SPLITS["val"]) and "late duplicate" not in {r["raw_text"] for r in merged}


def test_batched_inference_is_fingerprinted(env):
    data = yaml.safe_load((env["cfg_dir"] / "config.yaml").read_text())
    data["inference"]["batch_size"] = 2
    (env["cfg_dir"] / "config.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    data["gpus"]["strategy"] = "model_parallel"  # one worker -> deterministic batches of 2
    (env["cfg_dir"] / "config.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    assert cli(env, "run", "--experiments", "zs_tiny_a_P0") == 0
    run = latest(env, "zs_tiny_a_P0")
    assert env["fake"].batch_calls == [2, 2] and {r["batch_size"] for r in raw_records(run)} == {2}
    assert run.meta["payload"]["batch_size"] == 2
