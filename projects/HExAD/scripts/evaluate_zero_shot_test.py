"""Evaluate cached zero-shot TEST predictions; never load a model or run inference.

Also writes zero_shot_test_question_metrics.csv: Printed/Handwritten macro and
corpus recognition rates by model, profile, set and 1-based item position.
Primary question assignment is positional: a skipped middle item shifts
subsequent predictions. Exact-question-matched scores are a separate diagnostic.
Coverage columns explicitly flag count mismatches.
Extra trailing predictions have empty references and retain insertion penalties;
their macro rates are undefined. No historical report is overwritten.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from dataclasses import replace
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hexad_ocr import evaluator
from hexad_ocr.config import FullConfig, load_config
from hexad_ocr.data_loader import build_dataset, build_reference
from hexad_ocr.experiment_runner import (
    IncompleteRunError,
    RunContext,
    check_test_lock,
    code_hash,
    experiment_test_settings,
    guard_split,
    now_iso,
)
from hexad_ocr.postprocessing import is_empty_answer, postprocess
from hexad_ocr.run_store import RunFolder, open_run, timestamped_dir
from hexad_ocr.utils.io_utils import dump_json, iter_jsonl, load_yaml, read_csv, sha256_file, write_csv

METRICS = ("macro_crr", "macro_wrr", "corpus_crr", "corpus_wrr")
CATEGORIES = ("Printed", "Handwritten", "Overall")
COLUMNS = ("model", "preprocessing", "experiment", "run", "category", *METRICS)
QUESTION_COLUMNS = (
    "model", "preprocessing", "experiment", "run", "answer_sheet_set", "question_number",
    "category", *METRICS, "num_sheets", "num_reference_items", "num_prediction_items",
    "num_missing_items", "num_extra_items", "num_count_mismatch_sheets", "assignment",
)


def load_sheet_sets(cfg: FullConfig, selected: set[str]) -> dict[str, str]:
    """Use only selected TEST sheet rows; require consistent A/B set membership."""
    manifest = cfg.base.data.image_manifest
    if not manifest:
        raise ValueError("Question-level evaluation requires data.image_manifest")
    rows = read_csv(cfg.path(manifest))
    mapping: dict[str, str] = {}
    sides: dict[str, set[str]] = {}
    for row in rows:
        sid = row["sheet_id"]
        if sid not in selected:
            continue
        set_id = row["set_id"].strip()
        side = row["side"]
        if row["split"] != "test" or not set_id or side not in cfg.base.data.sides:
            raise ValueError(f"Invalid TEST image manifest mapping for {sid}: {row}")
        if sid in mapping and mapping[sid] != set_id:
            raise ValueError(f"Conflicting answer sheet sets for {sid}")
        if side in sides.setdefault(sid, set()):
            raise ValueError(f"Duplicate image manifest side {side} for {sid}")
        sides[sid].add(side)
        mapping[sid] = set_id
    missing = selected - mapping.keys()
    incomplete = [sid for sid, found in sides.items() if found != set(cfg.base.data.sides)]
    if missing or incomplete:
        raise ValueError(f"Incomplete image manifest mapping: missing={sorted(missing)}, unpaired={incomplete}")
    return mapping


def discover_runs(output_root: Path, explicit: Sequence[Path] = ()) -> list[RunFolder]:
    """Discover final zero-shot runs from metadata, not directory-name guesses."""
    paths = list(explicit) if explicit else [
        p.parent for p in sorted(output_root.glob("*/*/run.json"))
    ]
    runs = []
    for path in paths:
        run = open_run(path)
        m = run.meta
        eligible = (
            m.get("kind") == "inference"
            and m.get("experiment", {}).get("kind") == "zero_shot"
            and m.get("selection", {}).get("split") == "test"
        )
        if not eligible:
            if explicit:
                raise ValueError(f"{path}: expected a zero-shot TEST inference run")
            continue
        sel = m["selection"]
        if not m.get("final") or sel.get("max_sheets") is not None or sel.get("sheet_ids"):
            raise ValueError(f"{path}: only full-split --final TEST runs are eligible")
        if m["experiment"].get("training_run") or m.get("model", {}).get("kind") != "zero_shot":
            raise ValueError(f"{path}: model metadata does not describe pretrained zero-shot weights")
        runs.append(run)
    ids = [r.meta["exp_id"] for r in runs]
    if len(ids) != len(set(ids)):
        raise ValueError("Multiple TEST runs for one experiment; select source folders explicitly with --runs")
    return runs


def expected_test_ids(cfg: FullConfig) -> set[str]:
    """Read only split membership; ground truth is not opened during preflight."""
    manifest = cfg.base.data.sheet_manifest
    if not manifest:
        raise ValueError("A sheet_manifest is required to verify complete TEST coverage")
    rows = read_csv(cfg.path(manifest))
    ids = [r["sheet_id"] for r in rows if r["split"] == "test"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("TEST manifest is empty or contains duplicate sheet IDs")
    other = {r["sheet_id"] for r in rows if r["split"] != "test"}
    if set(ids) & other:
        raise ValueError("TEST sheet IDs also occur in another partition")
    return set(ids)


def load_test_predictions(run: RunFolder, expected: set[str]) -> dict:
    """Require complete, unambiguous, matching predictions before opening labels."""
    path = run.raw_path
    if not path.is_file():
        raise FileNotFoundError(path)
    records = {}
    with path.open("rb") as handle:
        handle.seek(0, 2)
        if handle.tell():
            handle.seek(-1, 2)
            if handle.read(1) != b"\n":
                raise ValueError(f"{path}: interrupted JSONL tail; finish/resume the source run first")
    for line, rec in iter_jsonl(path):
        if rec is None:
            raise ValueError(f"{path}:{line}: corrupt prediction record")
        if (rec.get("split") != "test" or rec.get("exp_id") != run.meta["exp_id"]
                or rec.get("fingerprint") != run.meta["fingerprint"]):
            raise ValueError(f"{path}:{line}: split, experiment or fingerprint mismatch")
        sid = rec.get("sheet_id")
        if sid not in expected:
            raise ValueError(f"{path}:{line}: sheet outside the TEST manifest: {sid}")
        if rec.get("status") != "ok":
            continue
        if not isinstance(rec.get("raw_text"), str):
            raise ValueError(f"{path}:{line}: raw_text must be a string")
        if sid in records:
            raise ValueError(f"{path}:{line}: duplicate successful prediction for {sid}")
        records[sid] = rec
    missing = expected - records.keys()
    if missing:
        raise IncompleteRunError(f"{run.path}: {len(missing)} TEST predictions missing; no subset scoring")
    return records


def verify_snapshot(cfg: FullConfig, run: RunFolder) -> None:
    """Prevent reinterpreting cached predictions under a changed evaluation protocol."""
    saved = load_yaml(run.path / "config_snapshot.yaml")["config"]
    current = cfg.base.model_dump()
    for section in ("data", "ground_truth", "postprocessing", "output_schema", "evaluation"):
        if saved[section] != current[section]:
            raise ValueError(f"{run.path}: {section} differs from its frozen configuration snapshot")


def category_texts(qa: Sequence[tuple[str, str]], empty_tokens: Sequence[str], cfg: FullConfig) -> dict:
    """Preserve document order and duplicates; no GT-based alignment or language filtering."""
    separator = cfg.base.postprocessing.answer_separator
    questions = separator.join(q for q, _ in qa)
    answers = build_reference([a for _, a in qa], empty_tokens, separator)
    # Interleave each printed question with its answer in the original item order.
    combined = separator.join(
        text for q, a in qa
        for text in (q, "" if is_empty_answer(a, empty_tokens) else a)
        if text.strip()
    )
    norm = cfg.base.evaluation.normalization
    return {
        category: evaluator.normalize_for_eval(text, norm)
        for category, text in zip(CATEGORIES, (questions, answers, combined))
    }


def score_run(cfg: FullConfig, run: RunFolder, records: dict, sheets: Sequence) -> list[dict]:
    """Use the existing sheet metrics and aggregate implementation unchanged."""
    rows = {category: [] for category in CATEGORIES}
    for sheet in sheets:
        processed = postprocess(
            records[sheet.sheet_id]["raw_text"], cfg.base.postprocessing, cfg.base.output_schema
        )
        reference = category_texts(sheet.qa, cfg.base.ground_truth.empty_answer_tokens, cfg)
        hypothesis = category_texts(
            [(item["question"], item["answer"]) for item in processed.items],
            cfg.base.postprocessing.empty_answer_tokens, cfg,
        )
        for category in CATEGORIES:
            rows[category].append({
                **evaluator.sheet_metrics(reference[category], hypothesis[category]),
                "json_valid": processed.json_valid,
            })
    result = []
    for category in CATEGORIES:
        aggregate = evaluator.aggregate(rows[category], cfg.base.evaluation.bootstrap)
        result.append({
            "model": run.meta["model"]["hf_id"],
            "preprocessing": run.meta["experiment"]["preprocessing"],
            "experiment": run.meta["exp_id"], "run": run.run_id, "category": category,
            **{key: aggregate[key] for key in METRICS},
        })
    return result


def score_questions(
    cfg: FullConfig, run: RunFolder, records: dict, sheets: Sequence, sheet_sets: dict[str, str],
) -> list[dict]:
    """Aggregate strict-position scores and separate exact-question diagnostics.

    Missing items are empty hypotheses. Unanswered reference/prediction tokens
    use the same asymmetric GT/postprocessing token lists as sheet evaluation.
    """
    rows = []
    for sheet in sheets:
        if sheet.split != "test":
            raise ValueError(f"Question scoring refuses non-TEST sheet {sheet.sheet_id}")
        set_id = sheet_sets[sheet.sheet_id]
        if sheet.set_id is not None and sheet.set_id != set_id:
            raise ValueError(f"Sheet/image manifest set mismatch for {sheet.sheet_id}")
        processed = postprocess(
            records[sheet.sheet_id]["raw_text"], cfg.base.postprocessing, cfg.base.output_schema
        )
        if len(sheet.qa) != len(processed.items):
            logging.getLogger("zero_shot_test").warning(
                "Positional question count mismatch: run=%s sheet=%s set=%s reference=%d prediction=%d",
                run.run_id, sheet.sheet_id, set_id, len(sheet.qa), len(processed.items),
            )
        rows.extend(evaluator.question_metrics(
            replace(sheet, set_id=set_id), processed.items, cfg.base.evaluation.normalization,
            cfg.base.ground_truth.empty_answer_tokens, cfg.base.postprocessing.empty_answer_tokens,
        ))
    results = []
    for row in evaluator.summarize_questions(rows):
        results.append({
            "model": run.meta["model"]["hf_id"],
            "preprocessing": run.meta["experiment"]["preprocessing"],
            "experiment": run.meta["exp_id"], "run": run.run_id,
            **row,
            "assignment": evaluator.QUESTION_DEFINITIONS[row["alignment"]],
        })
    return results


def results_table(rows: Sequence[dict]) -> str:
    headings = ("Model", "Profile", "Run", "Category", "Macro CRR", "Macro WRR", "Corpus CRR", "Corpus WRR")
    lines = ["| " + " | ".join(headings) + " |", "|" + "|".join("---" for _ in headings) + "|"]
    for row in rows:
        values = [str(row[k]) for k in ("model", "preprocessing", "run", "category")]
        values += ["N/A" if row[k] is None else f"{row[k]:.4f}" for k in METRICS]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def evaluate(cfg: FullConfig, runs: Sequence[RunFolder], ctx: RunContext) -> Path:
    if not runs:
        raise ValueError("No zero-shot TEST prediction runs found; validation/train predictions cannot be substituted")
    expected = expected_test_ids(cfg)
    cached = []
    for run in runs:
        verify_snapshot(cfg, run)
        cached.append(load_test_predictions(run, expected))
    sheet_sets = load_sheet_sets(cfg, expected)
    locks = []
    for run in runs:
        guard_split(ctx, "test", "zero_shot_qa_report", run.meta["exp_id"])
        settings = experiment_test_settings(cfg, run.meta["fingerprint"])
        # Preserve the original inference/evaluation lock; the supplemental report gets its own code lock.
        source_lock = check_test_lock(ctx, "test", run.meta["exp_id"], "zero_shot_qa_report", settings, run.path)
        report_lock = check_test_lock(
            ctx, "test", run.meta["exp_id"] + "__qa_report_v1", "zero_shot_qa_report",
            {**settings, "report_code": code_hash(cfg.project_root, ("scripts/evaluate_zero_shot_test.py",)),
             "categories": list(CATEGORIES), "overall_order": "question_then_answer_per_item",
             "prediction_sha256": sha256_file(run.raw_path)}, run.path,
        )
        check_test_lock(
             ctx, "test", run.meta["exp_id"] + "__question_report_v1", "zero_shot_question_report",
             {**settings, "report_code": code_hash(cfg.project_root, ("scripts/evaluate_zero_shot_test.py",)),
              "sheet_sets": sheet_sets, "assignment": "1-based item position within set",
              "categories": ["Printed", "Handwritten"],
              "prediction_sha256": sha256_file(run.raw_path)}, run.path,
        )
        locks.append({"run": str(run.path), "source": source_lock, "report": report_lock})
    index = build_dataset(
        cfg.base.data, cfg.base.ground_truth, ["test"], load_ground_truth=True, allow_protected=True
    )
    if index.issues or {s.sheet_id for s in index.sheets} != expected:
        raise ValueError(f"TEST dataset incomplete or invalid: {index.issues}")
    rows = [
        row for run, records in zip(runs, cached)
        for row in score_run(cfg, run, records, index.sheets)
    ]
    question_rows = [
        row for run, records in zip(runs, cached)
        for row in score_questions(cfg, run, records, index.sheets, sheet_sets)
    ]
    out = timestamped_dir(cfg.output_root, "comparison")
    question_columns = (*QUESTION_COLUMNS, "alignment", "intended_question_label", "printed_label",
                        "printed_label_status", "question_exact_accuracy", "answer_exact_accuracy",
                        "pair_exact_accuracy", "position_accuracy")
    write_csv([r for r in question_rows if r["alignment"] == "strict_position"],
              out / "zero_shot_test_question_metrics.csv", question_columns)
    write_csv([r for r in question_rows if r["alignment"] == "question_text_matched"],
              out / "zero_shot_test_question_matched_diagnostics.csv", question_columns)
    dump_json(evaluator.QUESTION_DEFINITIONS, out / "question_metric_definitions.json")
    write_csv(rows, out / "zero_shot_test_metrics.csv", COLUMNS)
    dump_json({
        "split": "test", "evaluated_at": now_iso(), "num_sheets": len(expected), "unit": "Side-A + Side-B",
        "metrics": list(METRICS), "units": "percent; higher is better",
        "definitions": {
            "recognition_rate": "100 * max(0, 1 - edit_distance/reference_length)",
            "macro": "mean of floored per-sheet rates; empty references excluded",
            "corpus": "floor after summing edits and reference lengths; empty-reference insertions included",
            "Printed": "questions only, in item order",
            "Handwritten": "answers only, in item order; configured empty-answer tokens excluded",
            "Overall": "question then answer per item, joined in item order",
            "language": "Hindi task labels; all scripts, numbers and symbols retained, not language-filtered",
            "failure": "existing fixed repair/salvage; unrecoverable output is empty in all categories",
        },
        "config": cfg.effective(), "test_locks": locks,
        "source_runs": [{
            "path": str(run.path), "experiment": run.meta["exp_id"], "model": run.meta["model"],
            "prompt": run.meta.get("prompt"), "inference_fingerprint": run.meta["fingerprint"],
            "prediction_sha256": sha256_file(run.raw_path),
        } for run in runs],
        "results": rows,
    }, out / "zero_shot_test_metrics.json")
    table = results_table(rows)
    (out / "zero_shot_test_metrics.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"\nSaved reports: {out}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=ROOT / "configs")
    parser.add_argument("--runs", type=Path, nargs="+", help="Explicit TEST run folders; otherwise discover all")
    parser.add_argument("--final", action="store_true", help="Authorize final TEST evaluation (required)")
    parser.add_argument("--unlock-test", help="Audited reason for changing a previously locked evaluation")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config_dir, ROOT)
        runs = discover_runs(cfg.output_root, args.runs or ())
        ctx = RunContext(
            cfg, logging.getLogger("zero_shot_test"), [str(Path(__file__)), *(argv if argv is not None else sys.argv[1:])],
            final=args.final, unlock_test_reason=args.unlock_test,
        )
        evaluate(cfg, runs, ctx)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
