"""TRAIN-only majority and random whole-sheet baselines, evaluated on complete TEST.

Predictions are saved before TEST annotations are read. No image files are opened.
Primary scores use handwritten answers only. Supplemental question reports use
strict positions and separate exact-question-matched diagnostics, as for Qwen.
Printed question text comes from TRAIN, not OCR, and is not a recognition result.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pydantic import BaseModel, ConfigDict, Field

from hexad_ocr import evaluator
from hexad_ocr.config import FullConfig, load_config
from hexad_ocr.data_loader import AnswerSheet, build_reference, load_qa
from hexad_ocr.experiment_runner import (
    RunContext, check_test_lock, code_hash, evaluation_hash, guard_split, now_iso,
    postprocess_fingerprint, write_question_reports,
)
from hexad_ocr.postprocessing import postprocess, target_json
from hexad_ocr.run_store import timestamped_dir
from hexad_ocr.utils.io_utils import dump_json, dump_yaml, load_yaml, read_csv, sha256_file, stable_hash, write_csv, write_jsonl

BASELINES = ("question_majority", "random_training_sheet")
RATE_KEYS = ("macro_crr", "macro_wrr", "corpus_crr", "corpus_wrr")
SAMPLE_COLUMNS = (
    "baseline", "split", "sheet_id", "set_id", "source_train_sheet_id", "crr", "wrr",
    "ref_chars", "hyp_chars", "ref_words", "hyp_words", "char_edits", "word_edits",
    "empty_reference", "empty_hypothesis",
)


class BaselineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    seed: int
    expected_train_sheets: int = Field(gt=0)
    expected_test_sheets: int = Field(gt=0)
    expected_sets: list[str] = Field(min_length=1)
    excluded_train_sheet_ids: list[str]


def load_membership(cfg: FullConfig, settings: BaselineConfig) -> tuple[list[dict], list[dict]]:
    """Only manifest metadata is accessed here; duplicate IDs or leakage are fatal."""
    if not cfg.base.data.sheet_manifest:
        raise ValueError("A sheet manifest is required")
    rows = read_csv(cfg.path(cfg.base.data.sheet_manifest))
    seen = set()
    for row in rows:
        sid = row["sheet_id"]
        if not sid or sid in seen:
            raise ValueError(f"Duplicate/empty sheet ID in manifest: {sid!r}")
        seen.add(sid)
        if row["split"] not in ("train", "val", "test"):
            raise ValueError(f"Unknown manifest split: {row['split']}")
    excluded = set(settings.excluded_train_sheet_ids)
    train_ids = {r["sheet_id"] for r in rows if r["split"] == "train"}
    if not excluded <= train_ids:
        raise ValueError(f"Excluded IDs are not TRAIN members: {sorted(excluded - train_ids)}")
    train = sorted([r for r in rows if r["split"] == "train" and r["sheet_id"] not in excluded],
                   key=lambda r: r["sheet_id"])
    test = sorted([r for r in rows if r["split"] == "test"], key=lambda r: r["sheet_id"])
    if len(train) != settings.expected_train_sheets or len(test) != settings.expected_test_sheets:
        raise ValueError(f"Manifest counts differ from baseline config: train={len(train)}, test={len(test)}")
    expected_sets = set(settings.expected_sets)
    if len(expected_sets) != len(settings.expected_sets):
        raise ValueError("expected_sets must be unique")
    for split, selected in (("train", train), ("test", test)):
        if {r["set_id"] for r in selected} != expected_sets:
            raise ValueError(f"{split} sets differ from expected_sets")
    for sid in sorted(excluded):
        logging.getLogger("trivial_baselines").warning("Explicitly excluding TRAIN sheet %s", sid)
    return train, test


def load_annotations(cfg: FullConfig, members: Sequence[dict], split: str) -> list[AnswerSheet]:
    """Annotation-only loader; does not enumerate, decode, or inspect any images."""
    sheets = []
    for row in members:
        if row["split"] != split:
            raise ValueError(f"Refusing {row['split']} annotation in {split} loader")
        path = cfg.path(cfg.base.data.gt_root) / split / f"{row['sheet_id']}.json"
        qa = load_qa(path, cfg.base.ground_truth.question_key, cfg.base.ground_truth.answer_key)
        if not qa:
            raise ValueError(f"Empty annotation: {path}")
        sheets.append(AnswerSheet(row["sheet_id"], split, row["set_id"], (), path, qa))
    return sheets


def generate_predictions(
    cfg: FullConfig, train: Sequence[AnswerSheet], targets: Sequence[dict], seed: int,
) -> tuple[dict, dict]:
    """No target answers/questions or image inputs are accepted by this function."""
    if not train or any(s.split != "train" for s in train):
        raise ValueError("Baseline source must contain TRAIN sheets only")
    by_set = defaultdict(list)
    for sheet in sorted(train, key=lambda s: s.sheet_id):
        by_set[sheet.set_id].append(sheet)
    lengths = {}
    for set_id, sheets in by_set.items():
        counts = {len(s.qa) for s in sheets}
        if len(counts) != 1:
            raise ValueError(f"Inconsistent TRAIN question counts in {set_id}: {sorted(counts)}")
        lengths[set_id] = counts.pop()
    table = evaluator.build_prior_table(
        train, cfg.base.ground_truth.empty_answer_tokens, cfg.base.evaluation.normalization
    )
    rng = random.Random(seed)
    result = {name: [] for name in BASELINES}
    for row in sorted(targets, key=lambda r: r["sheet_id"]):
        if row["split"] != "test":
            raise ValueError("Targets must be TEST membership records only")
        sid, set_id = row["sheet_id"], row["set_id"]
        if set_id not in by_set:
            raise ValueError(f"No TRAIN source for TEST set {set_id}")
        chosen = rng.choice(by_set[set_id])
        majority = evaluator.prior_items(table, set_id, lengths[set_id])
        qa_by_baseline = {
            "question_majority": tuple((it["question"], it["answer"]) for it in majority),
            "random_training_sheet": chosen.qa,
        }
        for name, qa in qa_by_baseline.items():
            raw = target_json(qa, cfg.base.output_schema, cfg.base.postprocessing,
                              cfg.base.ground_truth.empty_answer_tokens)
            processed = postprocess(raw, cfg.base.postprocessing, cfg.base.output_schema)
            if not processed.json_valid:
                raise ValueError(f"Generated baseline failed schema validation: {name}/{sid}")
            result[name].append({
                "baseline": name, "split": "test", "sheet_id": sid, "set_id": set_id,
                "source_train_sheet_id": chosen.sheet_id if name == "random_training_sheet" else None,
                "raw_text": raw, "items": processed.items, "hypothesis": processed.hypothesis,
            })
    return result, table


def score_predictions(cfg: FullConfig, predictions: Sequence[dict], sheets: Sequence[AnswerSheet]) -> tuple[list, dict]:
    by_id = {r["sheet_id"]: r for r in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {s.sheet_id for s in sheets}:
        raise ValueError("Prediction/TEST membership mismatch or duplicate predictions")
    rows = []
    for sheet in sheets:
        rec = by_id[sheet.sheet_id]
        if sheet.split != "test" or rec["split"] != "test" or rec["set_id"] != sheet.set_id:
            raise ValueError(f"Prediction split/set mismatch for {sheet.sheet_id}")
        ref = evaluator.normalize_for_eval(
            build_reference(sheet.answers, cfg.base.ground_truth.empty_answer_tokens, " "),
            cfg.base.evaluation.normalization,
        )
        hyp = evaluator.normalize_for_eval(rec["hypothesis"], cfg.base.evaluation.normalization)
        rows.append({
            **{key: rec[key] for key in ("baseline", "split", "sheet_id", "set_id", "source_train_sheet_id")},
            **evaluator.sheet_metrics(ref, hyp), "json_valid": True,
        })
    return rows, evaluator.summarize(rows, cfg.base.evaluation.bootstrap)["test"]


def run_baselines(ctx: RunContext, settings: BaselineConfig) -> Path:
    cfg = ctx.cfg
    # Always require --final, even if a custom config accidentally removes test protection.
    from hexad_ocr.data_loader import check_split_access
    check_split_access(["test"], ["test"], ctx.final)
    guard_split(ctx, "test", "trivial_baselines")
    train_members, test_members = load_membership(cfg, settings)
    train = load_annotations(cfg, train_members, "train")
    predictions, table = generate_predictions(cfg, train, test_members, settings.seed)
    generation = {
        "settings": settings.model_dump(), "train_members": train_members, "test_members": test_members,
        "train_annotation_sha256": {s.sheet_id: sha256_file(s.gt_path) for s in train},
        "lookup_hash": stable_hash(table), "evaluation_hash": evaluation_hash(cfg),
        "postprocessing_hash": postprocess_fingerprint(cfg),
        "baseline_code": code_hash(cfg.project_root, ("scripts/evaluate_trivial_baselines.py",)),
    }
    locks = {
        name: check_test_lock(ctx, "test", f"trivial_{name}_v1", "trivial_baselines",
                              {**generation, "prediction_hash": stable_hash(records)})
        for name, records in predictions.items()
    }
    out = timestamped_dir(cfg.output_root, "trivial_baselines")
    dump_yaml({**cfg.effective(), "trivial_baselines": settings.model_dump()}, out / "config_snapshot.yaml")
    run_record = {"status": "predictions_saved", "created_at": now_iso(), "generation": generation,
                  "test_locks": locks, "command": ctx.command}
    dump_json(run_record, out / "run.json")
    dump_json(table, out / "majority_lookup.json")
    write_csv([
        {"set_id": key.rsplit("|", 1)[0], "question_number": int(key.rsplit("|", 1)[1]) + 1, **entry}
        for key, entry in table.items()
    ], out / "majority_lookup.csv", ("set_id", "question_number", "question", "answer", "count", "n"))
    for name, records in predictions.items():
        write_jsonl(records, out / name / "predictions.jsonl")
    # This is deliberately after both prediction files are fully persisted.
    test = load_annotations(cfg, test_members, "test")
    comparison = []
    for name, records in predictions.items():
        directory = out / name
        rows, summary = score_predictions(cfg, records, test)
        write_csv(rows, directory / "sample_metrics.csv", SAMPLE_COLUMNS)
        write_question_reports(ctx, test, {r["sheet_id"]: r["items"] for r in records}, directory)
        rates = {key: summary[key] for key in RATE_KEYS}
        comparison.append({"baseline": name, "num_sheets": len(test), **rates})
        dump_json({
            "baseline": name, "split": "test", "num_sheets": len(test), "handwritten_only": True,
            "results": rates, "by_set": summary["by_set"], "test_lock": locks[name],
            "metric_definitions": evaluator.METRIC_DEFINITIONS,
            "printed_diagnostic_warning": "Questions supplied from TRAIN annotations; not image OCR.",
        }, directory / "summary_metrics.json")
    write_csv(comparison, out / "comparison.csv", ("baseline", "num_sheets", *RATE_KEYS))
    dump_json({"split": "test", "results": comparison}, out / "comparison.json")
    dump_json({**run_record, "status": "completed", "completed_at": now_iso()}, out / "run.json")
    print("Baseline | Macro CRR | Macro WRR | Corpus CRR | Corpus WRR")
    for row in comparison:
        print(row["baseline"] + " | " + " | ".join(
            "N/A" if row[key] is None else f"{row[key]:.4f}" for key in RATE_KEYS))
    print(f"Saved: {out}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=ROOT / "configs")
    parser.add_argument("--baseline-config", type=Path, default=ROOT / "configs/trivial_baselines.yaml")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--unlock-test", help="Audited reason for changing locked baseline settings")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        cfg = load_config(args.config_dir, ROOT)
        settings = BaselineConfig(**load_yaml(args.baseline_config))
        ctx = RunContext(
            cfg, logging.getLogger("trivial_baselines"),
            [str(Path(__file__)), *(argv if argv is not None else sys.argv[1:])],
            final=args.final, unlock_test_reason=args.unlock_test,
        )
        run_baselines(ctx, settings)
    except (ValueError, OSError, RuntimeError) as exc:
        logging.getLogger("trivial_baselines").error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
