"""HExAD answer-sheet indexing: Side-A/Side-B pairing, validation and split selection.

One evaluation sample = one answer sheet = ``<sheet_id>A`` + ``<sheet_id>B`` images
plus ``<sheet_id>.json`` ground truth (a list of ``{"question", "answer"}``)::

    <image_root>/<split>/<sheet_id><side>.<ext>
    <gt_root>/<split>/<sheet_id>.json

Ground truth is loaded only when ``load_ground_truth=True`` (evaluation and
training). Inference indexes images only, so no label can reach the model.
Protected splits (test) raise unless explicitly allowed (``--final``). Raw
data is only ever read.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

from hexad_ocr.utils.io_utils import read_csv

KNOWN_SPLITS = ("train", "val", "test")


class ProtectedSplitError(PermissionError):
    """Raised when a protected split (test) is requested without --final."""


@dataclass(frozen=True)
class AnswerSheet:
    sheet_id: str
    split: str
    set_id: Optional[str]
    side_paths: tuple  # ((side, Path), ...) in configured side order
    gt_path: Path
    qa: Optional[tuple] = None  # ((question, answer), ...) in GT order; None when GT not loaded

    @property
    def answers(self) -> tuple:
        if self.qa is None:
            raise RuntimeError(f"ground truth for {self.sheet_id} was not loaded")
        return tuple(a for _, a in self.qa)


@dataclass(frozen=True)
class DataIssue:
    sheet_id: str
    split: str
    error_type: str
    message: str
    stage: str = "data_validation"


@dataclass
class DatasetIndex:
    sheets: list
    issues: list
    stats: dict = field(default_factory=dict)


def check_split_access(splits: Iterable[str], protected: Iterable[str], allow_protected: bool) -> None:
    unknown = sorted(set(splits) - set(KNOWN_SPLITS))
    if unknown:
        raise ValueError(f"Unknown split(s) {unknown}; expected a subset of {KNOWN_SPLITS}")
    blocked = sorted(set(splits) & set(protected))
    if blocked and not allow_protected:
        raise ProtectedSplitError(
            f"Split(s) {blocked} are protected (final evaluation only). Pass --final for the frozen final run."
        )


def pair_side_images(filenames: Iterable[str], sides: Sequence[str], extensions: Sequence[str]):
    """Group filenames by sheet ID -> ``({sheet_id: {side: filename}}, unmatched)``.

    Side letters are matched case-sensitively so IDs ending in a lowercase
    letter are not split. A duplicate sheet/side (different extension) is
    ambiguous: the first in sorted order is kept, the other reported.
    """
    side_alt = "|".join(re.escape(s) for s in sides)
    ext_alt = "|".join(re.escape(e.lstrip(".")) for e in extensions)
    pattern = re.compile(rf"^(?P<sheet>.+?)(?P<side>{side_alt})\.(?P<ext>{ext_alt})$", re.IGNORECASE)
    pairs: dict = defaultdict(dict)
    unmatched: list = []
    for name in sorted(filenames):
        match = pattern.match(name)
        if match is None or match.group("side") not in sides:
            unmatched.append(name)
            continue
        sheet_id, side = match.group("sheet"), match.group("side")
        if side in pairs[sheet_id]:
            unmatched.append(name)
            continue
        pairs[sheet_id][side] = name
    return dict(pairs), unmatched


def load_qa(gt_path: Path, question_key: str, answer_key: str) -> tuple:
    """Parse a GT file into ``((question, answer), ...)`` in file (question) order."""
    with open(gt_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"expected a JSON list, got {type(payload).__name__}")
    out = []
    for idx, item in enumerate(payload):
        if not isinstance(item, dict) or answer_key not in item or question_key not in item:
            raise ValueError(f"item {idx} lacks '{question_key}'/'{answer_key}'")
        q, a = item[question_key], item[answer_key]
        out.append(("" if q is None else str(q), "" if a is None else str(a)))
    return tuple(out)


def build_dataset(
    data_cfg,
    gt_cfg,
    splits: Sequence[str],
    *,
    load_ground_truth: bool,
    allow_protected: bool = False,
    max_sheets_per_split: Optional[int] = None,
    sheet_ids: Optional[Sequence[str]] = None,
    logger=None,
) -> DatasetIndex:
    """Index, validate and select answer sheets.

    Without ``load_ground_truth`` only the GT file's existence is checked, so
    protected labels are never read during development.
    """
    check_split_access(splits, data_cfg.protected_splits, allow_protected)
    image_root, gt_root = Path(data_cfg.image_root), Path(data_cfg.gt_root)
    sides, extensions = list(data_cfg.sides), list(data_cfg.image_extensions)

    manifest = read_csv(data_cfg.sheet_manifest) if data_cfg.sheet_manifest else None
    split_of: dict = {}
    if manifest is not None:
        for row in manifest:
            sid, split = row["sheet_id"], row["split"]
            if sid in split_of and split_of[sid] != split:
                raise ValueError(f"Sheet {sid} appears in multiple splits: {split_of[sid]}, {split}")
            split_of[sid] = split

    issues: list = []
    sheets: list = []
    for split in splits:
        split_dir = image_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Image split directory not found: {split_dir}")
        pairs, unmatched = pair_side_images([p.name for p in split_dir.iterdir() if p.is_file()], sides, extensions)
        issues += [DataIssue("", split, "unrecognised_filename", str(split_dir / n)) for n in unmatched]

        if manifest is not None:
            expected = {r["sheet_id"]: (r.get("set_id") or None) for r in manifest if r["split"] == split}
            for sid in sorted(set(pairs) - set(expected)):
                kind = "split_mismatch" if sid in split_of else "not_in_manifest"
                issues.append(DataIssue(sid, split, kind, f"images in {split_dir}; manifest split={split_of.get(sid)}"))
        else:
            expected = {sid: None for sid in pairs}

        for sid in sorted(expected):
            found = pairs.get(sid, {})
            problems = []
            missing = [s for s in sides if s not in found]
            if missing:
                problems.append(DataIssue(sid, split, "missing_image", f"missing side(s) {missing} in {split_dir}"))
            for name in found.values():
                if (split_dir / name).stat().st_size == 0:
                    problems.append(DataIssue(sid, split, "empty_image", str(split_dir / name)))
            gt_path = gt_root / split / f"{sid}.json"
            qa = None
            if not gt_path.is_file():
                problems.append(DataIssue(sid, split, "missing_ground_truth", str(gt_path)))
            elif load_ground_truth:
                try:
                    qa = load_qa(gt_path, gt_cfg.question_key, gt_cfg.answer_key)
                except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                    problems.append(DataIssue(sid, split, "invalid_ground_truth", f"{gt_path}: {exc}"))
            if problems:
                issues.extend(problems)
                continue
            sheets.append(AnswerSheet(sid, split, expected[sid], tuple((s, split_dir / found[s]) for s in sides), gt_path, qa))

    valid = {s: sum(1 for x in sheets if x.split == s) for s in splits}
    sheets = select_sheets(sheets, max_sheets_per_split, sheet_ids, data_cfg.sample_seed)
    stats = {
        "valid_sheets_per_split": valid,
        "selected_sheets_per_split": {s: sum(1 for x in sheets if x.split == s) for s in splits},
        "num_issues": len(issues),
        "ground_truth_loaded": load_ground_truth,
    }
    if logger is not None:
        logger.info("dataset indexed", extra={"event": "dataset_indexed", **stats})
        for issue in issues:
            logger.warning("data issue", extra={"event": "data_issue", "sheet_id": issue.sheet_id, "split": issue.split,
                                                "error_type": issue.error_type, "detail": issue.message})
    return DatasetIndex(sheets=sheets, issues=issues, stats=stats)


def select_sheets(sheets: list, cap: Optional[int], sheet_ids: Optional[Sequence[str]], seed: int) -> list:
    """Explicit ID filter, then a seeded per-split cap; returned in canonical (split, sheet_id) order."""
    if sheet_ids:
        wanted = set(sheet_ids)
        sheets = [s for s in sheets if s.sheet_id in wanted]
    if cap is not None:
        rng = random.Random(int(seed))
        by_split: dict = defaultdict(list)
        for s in sorted(sheets, key=lambda x: (x.split, x.sheet_id)):
            by_split[s.split].append(s)
        sheets = []
        for split in sorted(by_split):
            group = by_split[split]
            sheets.extend(group if len(group) <= cap else rng.sample(group, int(cap)))
    return sorted(sheets, key=lambda x: (KNOWN_SPLITS.index(x.split), x.sheet_id))


def build_reference(answers: Sequence[str], empty_answer_tokens: Sequence[str], separator: str) -> str:
    """Handwritten-only sheet reference: answers in GT order, unanswered (``na``) removed."""
    empty = {t.strip().casefold() for t in empty_answer_tokens}
    return separator.join(a for a in answers if a.strip() and a.strip().casefold() not in empty)


def selection_tag(split: str, max_sheets: Optional[int], sheet_ids: Optional[Sequence[str]]) -> str:
    """Run tag naming the evaluated subset, e.g. ``val``, ``val_max5``, ``val_ids3-1a2b``."""
    tag = split
    if sheet_ids:
        import hashlib

        digest = hashlib.sha256(",".join(sorted(sheet_ids)).encode()).hexdigest()[:6]
        tag += f"_ids{len(sheet_ids)}-{digest}"
    if max_sheets is not None:
        tag += f"_max{max_sheets}"
    return tag


def dataset_report(index: DatasetIndex) -> dict:
    by_type: dict = defaultdict(int)
    for issue in index.issues:
        by_type[issue.error_type] += 1
    return {**index.stats, "issues_by_type": dict(by_type)}
