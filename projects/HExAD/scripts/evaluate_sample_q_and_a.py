#!/usr/bin/env python3
"""Standalone sample-style TEST evaluator for ordered question-and-answer OCR.

Accepts either the sample JSON format (a list of {sheet_id, answers}) or the
benchmark's saved raw-prediction JSONL. Scores question and answer text together,
in emitted order, with the sample's non-zero-floored CRR/WRR methodology.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rapidfuzz.distance import Levenshtein

_WS = re.compile(r"[ \t]+")
_LINE_WS = re.compile(r"\s*\n\s*")

SUMMARY_COLUMNS = (
    "model", "experiment", "prediction_file", "prediction_sheets", "ground_truth_files",
    "matched_sheets_evaluated", "macro_CRR", "macro_WRR", "corpus_CRR", "corpus_WRR",
)
SHEET_COLUMNS = (
    "model", "sheet_id", "gt_questions", "pred_questions", "CER", "WER", "CRR", "WRR",
    "exact_match", "char_edits", "ref_chars", "word_edits", "ref_words", "ground_truth", "prediction",
)


def normalize(text: Any) -> str:
    """Apply the sample's intended normalization, preserving line breaks.

    The supplied sample's two regexes contain stray Markdown asterisks and are
    invalid as written. This implements their unambiguous intent: collapse
    horizontal space/tab runs, then trim whitespace around line breaks.
    """
    value = unicodedata.normalize("NFC", str(text or ""))
    value = value.replace("\u200b", "").replace("\ufeff", "")
    value = _WS.sub(" ", value)
    value = _LINE_WS.sub("\n", value)
    return value.strip()


def sheet_text(items: Sequence[Mapping[str, Any]]) -> str:
    """Join normalized question and answer fields in their listed sequence."""
    parts = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"Q&A item {index} must be an object")
        parts.append(normalize(item.get("question", "")))
        parts.append(normalize(item.get("answer", "")))
    return "\n".join(parts)


def score(reference: str, prediction: str) -> dict[str, Any]:
    """Match the sample: Levenshtein over code points/tokens, denominator max(N,1)."""
    ref_chars, pred_chars = list(reference), list(prediction)
    ref_words, pred_words = reference.split(), prediction.split()
    char_edits = Levenshtein.distance(ref_chars, pred_chars)
    word_edits = Levenshtein.distance(ref_words, pred_words)
    cer = char_edits / max(len(ref_chars), 1)
    wer = word_edits / max(len(ref_words), 1)
    return {
        "char_edits": char_edits,
        "ref_chars": len(ref_chars),
        "word_edits": word_edits,
        "ref_words": len(ref_words),
        "CER": cer,
        "WER": wer,
        "exact_match": int(reference == prediction),
        "CRR": 1.0 - cer,
        "WRR": 1.0 - wer,
    }


def _decode_prediction(
    row: Mapping[str, Any], path: Path, line: int | None = None, post_cfg=None, schema_cfg=None,
) -> list:
    where = f"{path}:{line}" if line is not None else str(path)
    if "answers" in row:
        items = row["answers"]
    elif isinstance(row.get("items"), list):
        items = row["items"]
    elif isinstance(row.get("raw_text"), str):
        try:
            payload = json.loads(row["raw_text"])
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("answers"), list):
            items = payload["answers"]
        elif post_cfg is not None and schema_cfg is not None:
            from hexad_ocr.postprocessing import postprocess

            items = postprocess(row["raw_text"], post_cfg, schema_cfg).items
        else:
            raise ValueError(f"{where}: raw_text does not contain a valid answers list")
    else:
        raise ValueError(f"{where}: expected 'answers', 'items', or a JSON 'raw_text' field")
    if not isinstance(items, list):
        raise ValueError(f"{where}: expected a list of question-answer objects")
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"{where}: answer item {index} is not an object")
    return items


def load_predictions(path: Path, post_cfg=None, schema_cfg=None) -> tuple[dict[str, dict], dict[str, Any]]:
    """Load one JSON list/object or newline-delimited prediction records."""
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file does not exist: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        records = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL record: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: JSONL record must be an object")
            records.append((record, line_number))
    else:
        if isinstance(payload, list):
            records = [(row, None) for row in payload]
        elif isinstance(payload, dict):
            if isinstance(payload.get("predictions"), list):
                records = [(row, None) for row in payload["predictions"]]
            else:
                records = [(payload, None)]
        else:
            raise ValueError(f"{path}: expected a JSON list or object")

    predictions: dict[str, dict] = {}
    source_experiments = set()
    source_splits = set()
    fingerprints = set()
    for row, line in records:
        where = f"{path}:{line}" if line is not None else str(path)
        if not isinstance(row, Mapping):
            raise ValueError(f"{where}: prediction record must be an object")
        sid = str(row.get("sheet_id", "")).strip()
        if not sid:
            raise ValueError(f"{where}: prediction record has no sheet_id")
        if sid in predictions:
            raise ValueError(f"{where}: duplicate prediction ID {sid}")
        if "split" in row:
            source_splits.add(row["split"])
        if row.get("exp_id"):
            source_experiments.add(row["exp_id"])
        if row.get("fingerprint"):
            fingerprints.add(row["fingerprint"])
        if row.get("status", "ok") != "ok":
            raise ValueError(f"{where}: prediction status is {row.get('status')!r}, expected 'ok'")
        predictions[sid] = {
            "row": row, "answers": _decode_prediction(row, path, line, post_cfg, schema_cfg),
        }
    if len(source_splits) > 1 or (source_splits and source_splits != {"test"}):
        raise ValueError(f"{path}: prediction records contain non-TEST or mixed splits: {sorted(source_splits)}")
    if len(source_experiments) > 1 or len(fingerprints) > 1:
        raise ValueError(f"{path}: predictions mix experiments or inference fingerprints")
    return predictions, {
        "experiment": next(iter(source_experiments), ""),
        "split": next(iter(source_splits), "unspecified"),
        "fingerprint": next(iter(fingerprints), ""),
        "prediction_sheets": len(records),
    }


def _find_source_run(path: Path) -> tuple[Path | None, dict | None]:
    for folder in (path.parent, *path.parents):
        metadata = folder / "run.json"
        if metadata.is_file():
            try:
                run = json.loads(metadata.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid source run metadata: {metadata}") from exc
            return folder.resolve(), run
    return None, None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _authorize_and_audit(cfg, prediction_paths: Sequence[Path], args) -> list[dict]:
    """Require --final, clean committed code, and record/lock every TEST access."""
    from hexad_ocr.experiment_runner import (
        RunContext,
        check_test_lock,
        code_hash,
        experiment_test_settings,
        guard_split,
    )
    from hexad_ocr.run_store import timestamped_dir

    if not args.final:
        raise PermissionError("TEST evaluation requires --final")
    gt_dir = args.ground_truth.resolve()
    expected_gt_dir = (cfg.path(cfg.base.data.gt_root) / "test").resolve()
    if gt_dir != expected_gt_dir:
        raise ValueError(f"Only the configured TEST ground-truth directory is allowed: {expected_gt_dir}")
    logger = logging.getLogger("sample_q_and_a_eval")
    ctx = RunContext(cfg, logger, [str(ROOT / "scripts/evaluate_sample_q_and_a.py"), *sys.argv[1:]], final=True,
                     unlock_test_reason=args.unlock_test)
    locks = []
    for path in prediction_paths:
        predictions, info = load_predictions(path, cfg.base.postprocessing, cfg.base.output_schema)
        source_dir, source_meta = _find_source_run(path)
        exp_id = info["experiment"] or path.stem
        if source_meta is not None:
            selection = source_meta.get("selection", {})
            if (source_meta.get("kind") != "inference" or selection.get("split") != "test"
                    or not source_meta.get("final") or selection.get("max_sheets") is not None
                    or selection.get("sheet_ids")):
                raise ValueError(f"{source_dir} is not a full-split final TEST inference run")
            if source_meta.get("exp_id") and exp_id != source_meta["exp_id"]:
                raise ValueError(f"{path}: experiment ID does not match source run metadata")
            if info["fingerprint"] != source_meta.get("fingerprint"):
                raise ValueError(f"{path}: inference fingerprint does not match source run metadata")
        guard_split(ctx, "test", "sample_q_and_a_evaluation", exp_id)
        if source_meta is not None:
            check_test_lock(
                ctx, "test", exp_id, "sample_q_and_a_evaluation",
                experiment_test_settings(cfg, source_meta["fingerprint"]), source_dir,
            )
        settings = {
            "report": "ordered_q_and_a_sample_method_v1",
            "prediction_path": str(path.resolve()),
            "prediction_sha256": _sha256(path),
            "ground_truth_directory": str(gt_dir),
            "script_sha256": code_hash(ROOT, ("scripts/evaluate_sample_q_and_a.py",)),
            "normalization": "NFC; remove U+200B/U+FEFF; collapse spaces/tabs; whitespace-trimmed lines",
            "score": "Levenshtein char/codepoint and split-token; RR=1-error_rate; no zero floor",
        }
        locks.append(check_test_lock(
            ctx, "test", exp_id + "__sample_q_and_a_v1", "sample_q_and_a_evaluation",
            settings, source_dir or path.resolve(),
        ))
    return locks


def evaluate_prediction_file(
    prediction_path: Path, ground_truth_dir: Path, model_label: str, post_cfg=None, schema_cfg=None,
) -> tuple[list[dict], dict[str, Any]]:
    """Evaluate only matched sheet IDs, reporting unmatched IDs exactly as in the reference."""
    predictions, info = load_predictions(prediction_path, post_cfg, schema_cfg)
    gt_files = sorted(ground_truth_dir.glob("*.json"))
    gt_by_id = {path.stem: path for path in gt_files}
    matched_ids = sorted(set(predictions) & set(gt_by_id))
    unmatched_predictions = sorted(set(predictions) - set(gt_by_id))
    unmatched_gt = sorted(set(gt_by_id) - set(predictions))
    if not matched_ids:
        raise ValueError(f"{prediction_path}: no prediction IDs match TEST ground-truth files")

    rows = []
    total_char_edits = total_ref_chars = total_word_edits = total_ref_words = 0
    for sid in matched_ids:
        try:
            gt_items = json.loads(gt_by_id[sid].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"{gt_by_id[sid]}: unable to parse ground truth: {exc}") from exc
        pred_items = predictions[sid]["answers"]
        if not isinstance(gt_items, list) or not all(isinstance(item, Mapping) for item in gt_items):
            raise ValueError(f"{gt_by_id[sid]}: expected a list of question-answer objects")
        ref, pred = sheet_text(gt_items), sheet_text(pred_items)
        metrics = score(ref, pred)
        total_char_edits += metrics["char_edits"]
        total_ref_chars += metrics["ref_chars"]
        total_word_edits += metrics["word_edits"]
        total_ref_words += metrics["ref_words"]
        rows.append({
            "model": model_label, "sheet_id": sid,
            "gt_questions": len(gt_items), "pred_questions": len(pred_items),
            **metrics, "ground_truth": ref, "prediction": pred,
        })

    n = len(rows)
    macro_cer = sum(row["CER"] for row in rows) / n
    macro_wer = sum(row["WER"] for row in rows) / n
    corpus_cer = total_char_edits / max(total_ref_chars, 1)
    corpus_wer = total_word_edits / max(total_ref_words, 1)
    summary = {
        "model": model_label,
        "experiment": info["experiment"],
        "prediction_file": str(prediction_path.resolve()),
        "prediction_sheets": info["prediction_sheets"],
        "ground_truth_files": len(gt_files),
        "matched_sheets_evaluated": n,
        "unmatched_prediction_ids": unmatched_predictions,
        "unmatched_ground_truth_ids_ignored": unmatched_gt,
        "matched_sheet_ids": matched_ids,
        "macro_CER": macro_cer, "macro_WER": macro_wer,
        "macro_CRR": 1.0 - macro_cer, "macro_WRR": 1.0 - macro_wer,
        "corpus_CER": corpus_cer, "corpus_WER": corpus_wer,
        "corpus_CRR": 1.0 - corpus_cer, "corpus_WRR": 1.0 - corpus_wer,
        "exact_match_sheets": sum(row["exact_match"] for row in rows),
        "exact_match_rate": sum(row["exact_match"] for row in rows) / n,
        "note": "Ordered question+answer sheet text; matched IDs only; no zero-floor recognition-rate convention.",
    }
    return rows, summary


def _table(rows: Sequence[Mapping[str, Any]]) -> str:
    columns = ("Model", "Matched sheets", "Macro CRR", "Macro WRR", "Corpus CRR", "Corpus WRR")
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        values = [
            str(row["model"]), str(row["matched_sheets_evaluated"]),
            *(f"{row[key]:.6f}" for key in ("macro_CRR", "macro_WRR", "corpus_CRR", "corpus_WRR")),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True,
                        help="One or more saved JSON/JSONL prediction files")
    parser.add_argument("--ground-truth", type=Path,
                        help="Override only if it resolves to the configured TEST ground-truth directory")
    parser.add_argument("--output-root", type=Path, help="Defaults to outputs/sample_q_and_a_evaluation")
    parser.add_argument("--labels", nargs="*", help="Optional display labels, one per prediction file")
    parser.add_argument("--final", action="store_true", help="Required authorization for TEST ground-truth access")
    parser.add_argument("--unlock-test", help="Audited reason to change a previous evaluation lock")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        from hexad_ocr.config import load_config
        from hexad_ocr.run_store import timestamped_dir
        from hexad_ocr.utils.io_utils import dump_json

        cfg = load_config(ROOT / "configs", ROOT)
        ground_truth_dir = args.ground_truth or (cfg.path(cfg.base.data.gt_root) / "test")
        if args.labels is not None and len(args.labels) != len(args.predictions):
            raise ValueError("--labels must have one value for each --predictions path")
        labels = args.labels or ["" for _ in args.predictions]
        # Log the TEST access and establish per-source report locks before reading any GT labels.
        locks = _authorize_and_audit(cfg, args.predictions, argparse.Namespace(
            final=args.final, ground_truth=ground_truth_dir, unlock_test=args.unlock_test,
        ))
        root = args.output_root or (cfg.output_root / "sample_q_and_a_evaluation")
        out = timestamped_dir(root.parent, root.name)
        summaries, all_rows = [], []
        for path, label in zip(args.predictions, labels):
            _, info = load_predictions(path, cfg.base.postprocessing, cfg.base.output_schema)
            model_label = label or info["experiment"] or path.stem
            rows, summary = evaluate_prediction_file(
                path, ground_truth_dir, model_label, cfg.base.postprocessing, cfg.base.output_schema
            )
            summaries.append(summary)
            all_rows.extend(rows)
        with (out / "sheet_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SHEET_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)
        with (out / "metrics_table.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(summaries)
        (out / "metrics_table.md").write_text(_table(summaries) + "\n", encoding="utf-8")
        (out / "metrics.json").write_text(json.dumps({
            "ground_truth_directory": str(ground_truth_dir.resolve()),
            "metric_method": "sample ordered Q+A, RapidFuzz Levenshtein; NFC, remove ZWSP/BOM; "
                             "collapse horizontal whitespace; preserve normalized line boundaries; "
                             "CRR=1-CER and WRR=1-WER without zero floor",
            "test_locks": locks, "results": summaries,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out / "unmatched_ids.json").write_text(json.dumps({
            summary["model"]: {
                "unmatched_prediction_ids": summary["unmatched_prediction_ids"],
                "unmatched_ground_truth_ids_ignored": summary["unmatched_ground_truth_ids_ignored"],
            } for summary in summaries
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(_table(summaries))
        print(f"\nOutput directory: {out}")
    except (OSError, ValueError, PermissionError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
