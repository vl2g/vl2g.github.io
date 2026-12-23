"""Sheet-level CER/WER and aggregates (identical for every model and experiment).

Definitions (after evaluation normalisation, applied identically to both sides):

* reference  = handwritten answers of the sheet in GT question order, ``na``
               (unanswered) removed, joined by one space. Printed questions excluded.
* hypothesis = extracted handwritten answers from the processed JSON (see
               postprocessing); "" for invalid/missing output (failure policy).
* normalisation: Unicode NFC -> remove ZWSP/ZWNJ/ZWJ/WJ/BOM -> collapse whitespace.
* CER = (S + D + I) / N over Unicode code points; WER = (S + D + I) / N over
  whitespace tokens (Levenshtein; S/D/I from the optimal alignment). Values are
  unbounded above (over-generation can exceed 1).
* empty reference: rate undefined (None), sheet excluded from macro means but
  its insertions count in the corpus numerator. Empty hypothesis with a non-empty
  reference: CER = WER = 1.
* macro  = mean of per-sheet rates; corpus = sum(edits) / sum(N).
* PRIMARY: CRR / WRR (recognition rates, %, zero floor), derived from the same edit counts:
  sheet RR = 100 * max(0, 1 - edits/N); macro RR = mean of the floored sheet values;
  corpus RR = 100 * max(0, 1 - sum(edits)/sum(N)). CER/WER are kept as secondary metrics.
* 95 % CIs: percentile bootstrap over sheets (seeded); paired differences use
  identical resamples for both experiments on their common sheets.
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from typing import Any, Mapping, Sequence

import numpy as np
from rapidfuzz.distance import Levenshtein

ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_WS = re.compile(r"\s+")

METRIC_DEFINITIONS = {
    "reference": "handwritten answers in GT question order, 'na' removed, joined by one space; printed questions excluded",
    "hypothesis": "answers extracted in emission order from the strictly parsed, repaired or salvaged output "
                  "(postprocessing recovery levels); '' only for unrecoverable or missing output",
    "normalization": "NFC -> remove U+200B/U+200C/U+200D/U+2060/U+FEFF -> collapse whitespace; identical for both sides",
    "crr": "PRIMARY. character recognition rate, % = 100 * max(0, 1 - CER) per sheet (zero floor)",
    "wrr": "PRIMARY. word recognition rate, % = 100 * max(0, 1 - WER) per sheet (zero floor)",
    "macro_crr": "mean of the floored per-sheet CRR (sheets with a non-empty reference); same for WRR",
    "corpus_crr": "100 * max(0, 1 - sum of edits / sum of reference lengths); same for WRR",
    "cer": "secondary. (S+D+I)/N over Unicode code points (Levenshtein)",
    "wer": "secondary. (S+D+I)/N over whitespace tokens (Levenshtein)",
    "macro": "mean of per-sheet rates over sheets with a non-empty reference",
    "corpus": "sum of edits / sum of reference lengths over all sheets",
    "empty_reference": "rate undefined; excluded from macro, insertions still counted in corpus",
    "empty_hypothesis": "CER = WER = 1 when the reference is non-empty",
    "json_validity_rate": "share of sheets whose raw output parsed and passed schema validation without repair",
    "output_recovery": "per sheet: strict | repaired (syntax-only fixes) | salvaged (complete items from broken "
                       "output) | unrecoverable (empty hypothesis) | missing (no prediction)",
    "ci": "percentile bootstrap over sheets",
}


def normalize_for_eval(text: str, norm_cfg) -> str:
    if norm_cfg.unicode_form:
        text = unicodedata.normalize(norm_cfg.unicode_form, text)
    if norm_cfg.remove_zero_width:
        text = ZERO_WIDTH.sub("", text)
    if norm_cfg.collapse_whitespace:
        text = _WS.sub(" ", text).strip()
    return text


def error_counts(ref: Sequence, hyp: Sequence) -> dict:
    """S/D/I transforming ref -> hyp ('delete' = missing reference unit, 'insert' = extra hypothesis unit)."""
    s = d = i = 0
    for op in Levenshtein.editops(ref, hyp):
        if op.tag == "replace":
            s += 1
        elif op.tag == "delete":
            d += 1
        else:
            i += 1
    return {"sub": s, "del": d, "ins": i, "edits": s + d + i, "ref_len": len(ref), "hyp_len": len(hyp)}


def recognition_rate(error_rate):
    """Zero-floor recognition rate in %: 100 * max(0, 1 - error_rate); None stays None."""
    return None if error_rate is None else 100.0 * max(0.0, 1.0 - error_rate)


def sheet_metrics(ref: str, hyp: str) -> dict:
    c, w = error_counts(ref, hyp), error_counts(ref.split(), hyp.split())
    cer = c["edits"] / c["ref_len"] if c["ref_len"] else None
    wer = w["edits"] / w["ref_len"] if w["ref_len"] else None
    return {
        "ref_chars": c["ref_len"], "hyp_chars": c["hyp_len"], "ref_words": w["ref_len"], "hyp_words": w["hyp_len"],
        "crr": recognition_rate(cer), "wrr": recognition_rate(wer),
        "cer": cer,
        "wer": wer,
        "char_sub": c["sub"], "char_del": c["del"], "char_ins": c["ins"], "char_edits": c["edits"],
        "word_sub": w["sub"], "word_del": w["del"], "word_ins": w["ins"], "word_edits": w["edits"],
        "empty_reference": c["ref_len"] == 0, "empty_hypothesis": c["hyp_len"] == 0,
    }


QUESTION_DEFINITIONS = {
    "strict_position": "GT position i vs emitted item i; no reordering or question-text matching",
    "question_text_matched": "diagnostic only: exact normalized question match, one-to-one FIFO for duplicates; "
                             "unmatched references are deletions and unmatched predictions are insertions",
    "numbering": "unique 1-based GT position within set; intended label assumed increasing by user instruction; "
                 "literal printed labels unverified (S1 repeated labels are treated as printing errors)",
}
QUESTION_RATES = ("macro_crr", "macro_wrr", "corpus_crr", "corpus_wrr")
QUESTION_SAMPLE_COLUMNS = (
    "split", "sheet_id", "answer_sheet_set", "question_number", "prediction_position", "alignment",
    "category", "intended_question_label", "printed_label", "printed_label_status",
    "has_reference", "has_prediction", "count_mismatch", "question_exact", "answer_exact",
    "pair_exact", "position_correct", "crr", "wrr", "ref_chars", "ref_words", "char_edits", "word_edits",
)
QUESTION_SUMMARY_COLUMNS = (
    "split", "answer_sheet_set", "question_number", "alignment", "category", *QUESTION_RATES,
    "num_sheets", "num_reference_items", "num_prediction_items", "num_missing_items", "num_extra_items",
    "num_count_mismatch_sheets", "question_exact_accuracy", "answer_exact_accuracy", "pair_exact_accuracy",
    "position_accuracy", "intended_question_label", "printed_label", "printed_label_status",
)


def question_metrics(sheet, pred_items, norm_cfg, gt_empty_tokens, pred_empty_tokens) -> list[dict]:
    """Supplemental strict-order scoring and exact-question-matched diagnostics.

    Matching uses printed question strings only, never answers or fuzzy thresholds.
    An unmatched prediction is a separate insertion-only row, not dropped.
    """
    from collections import defaultdict, deque

    gt = [(normalize_for_eval(q, norm_cfg), _answer_text(a, gt_empty_tokens, norm_cfg)) for q, a in sheet.qa]
    pred = [(normalize_for_eval(it["question"], norm_cfg),
             _answer_text(it["answer"], pred_empty_tokens, norm_cfg)) for it in pred_items]
    strict = [(i if i < len(gt) else None, i if i < len(pred) else None)
              for i in range(max(len(gt), len(pred)))]
    available = defaultdict(deque)
    for j, (q, _) in enumerate(pred):
        if q:
            available[q].append(j)
    matched, used = [], set()
    for i, (q, _) in enumerate(gt):
        j = available[q].popleft() if q and available[q] else None
        matched.append((i, j))
        if j is not None:
            used.add(j)
    matched.extend((None, j) for j in range(len(pred)) if j not in used)
    rows = []
    for alignment, pairs in (("strict_position", strict), ("question_text_matched", matched)):
        for i, j in pairs:
            ref, hyp = gt[i] if i is not None else ("", ""), pred[j] if j is not None else ("", "")
            for category, component in (("Printed", 0), ("Handwritten", 1)):
                rows.append({
                    "split": sheet.split, "sheet_id": sheet.sheet_id, "answer_sheet_set": sheet.set_id,
                    # Unmatched predictions do not acquire a fabricated GT question number.
                    "question_number": i + 1 if i is not None else None,
                    "prediction_position": j + 1 if j is not None else None, "alignment": alignment,
                    "category": category, "intended_question_label": i + 1 if i is not None else None,
                    "printed_label": None, "printed_label_status": "unverified; increasing intended labels assumed",
                    "has_reference": i is not None, "has_prediction": j is not None,
                    "count_mismatch": len(gt) != len(pred),
                    "question_exact": i is not None and j is not None and ref[0] == hyp[0],
                    "answer_exact": i is not None and j is not None and ref[1] == hyp[1],
                    "pair_exact": i is not None and j is not None and ref == hyp,
                    "position_correct": i is not None and j is not None and i == j and ref[0] == hyp[0],
                    **sheet_metrics(ref[component], hyp[component]),
                })
    return rows


def summarize_questions(rows) -> list[dict]:
    """Keep split/set/GT position/category/alignment separate, including unmatched insertions."""
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("split", "answer_sheet_set", "question_number", "alignment", "category"))
        groups.setdefault(key, []).append(row)
    out = []
    for key, values in sorted(groups.items(), key=lambda kv: (
        kv[0][0], str(kv[0][1]), kv[0][2] if kv[0][2] is not None else float("inf"), kv[0][3], kv[0][4],
    )):
        refs = [r for r in values if r["has_reference"]]
        out.append({
            **dict(zip(("split", "answer_sheet_set", "question_number", "alignment", "category"), key)),
            **{k: v for k, v in _rates(values).items() if k in QUESTION_RATES},
            "num_sheets": len({r["sheet_id"] for r in values}),
            "num_reference_items": len(refs),
            "num_prediction_items": sum(r["has_prediction"] for r in values),
            "num_missing_items": sum(r["has_reference"] and not r["has_prediction"] for r in values),
            "num_extra_items": sum(not r["has_reference"] and r["has_prediction"] for r in values),
            "num_count_mismatch_sheets": len({r["sheet_id"] for r in values if r["count_mismatch"]}),
            **{name: statistics.fmean(float(r[field]) for r in refs) if refs else None for name, field in (
                ("question_exact_accuracy", "question_exact"), ("answer_exact_accuracy", "answer_exact"),
                ("pair_exact_accuracy", "pair_exact"), ("position_accuracy", "position_correct"))},
            "intended_question_label": key[2], "printed_label": None,
            "printed_label_status": "unverified; increasing intended labels assumed",
        })
    return out


def _stats(values: Sequence[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None, "std": None, "p95": None, "min": None, "max": None}
    return {"n": len(values), "mean": statistics.fmean(values), "median": statistics.median(values),
            "std": statistics.pstdev(values) if len(values) > 1 else 0.0, "p95": float(np.percentile(values, 95)),
            "min": min(values), "max": max(values)}


RATE_KEYS = ("macro_crr", "macro_wrr", "corpus_crr", "corpus_wrr", "macro_cer", "macro_wer", "corpus_cer", "corpus_wer")
HIGHER_IS_BETTER = {"macro_crr", "macro_wrr", "corpus_crr", "corpus_wrr"}


def _rates(rows: Sequence[Mapping[str, Any]]) -> dict:
    defined = [r for r in rows if not r["empty_reference"]]
    ref_c, ref_w = sum(r["ref_chars"] for r in rows), sum(r["ref_words"] for r in rows)
    corpus_cer = sum(r["char_edits"] for r in rows) / ref_c if ref_c else None
    corpus_wer = sum(r["word_edits"] for r in rows) / ref_w if ref_w else None
    return {
        "macro_crr": statistics.fmean(recognition_rate(r["cer"]) for r in defined) if defined else None,
        "macro_wrr": statistics.fmean(recognition_rate(r["wer"]) for r in defined) if defined else None,
        "corpus_crr": recognition_rate(corpus_cer),
        "corpus_wrr": recognition_rate(corpus_wer),
        "macro_cer": statistics.fmean(r["cer"] for r in defined) if defined else None,
        "macro_wer": statistics.fmean(r["wer"] for r in defined) if defined else None,
        "corpus_cer": sum(r["char_edits"] for r in rows) / ref_c if ref_c else None,
        "corpus_wer": sum(r["word_edits"] for r in rows) / ref_w if ref_w else None,
    }


def _bootstrap_arrays(rows: Sequence[Mapping[str, Any]]) -> dict:
    return {
        "cer": np.array([np.nan if r["cer"] is None else r["cer"] for r in rows], dtype=np.float64),
        "wer": np.array([np.nan if r["wer"] is None else r["wer"] for r in rows], dtype=np.float64),
        "char_edits": np.array([r["char_edits"] for r in rows], dtype=np.float64),
        "ref_chars": np.array([r["ref_chars"] for r in rows], dtype=np.float64),
        "word_edits": np.array([r["word_edits"] for r in rows], dtype=np.float64),
        "ref_words": np.array([r["ref_words"] for r in rows], dtype=np.float64),
    }


def _resampled_rates(arr: dict, idx: np.ndarray) -> dict:
    import warnings

    # A resample holding only empty-reference sheets has no defined macro rate (NaN, dropped by _interval).
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        corpus_cer = arr["char_edits"][idx].sum(axis=1) / arr["ref_chars"][idx].sum(axis=1)
        corpus_wer = arr["word_edits"][idx].sum(axis=1) / arr["ref_words"][idx].sum(axis=1)
        floor = lambda e: 100.0 * np.clip(1.0 - e, 0.0, None)  # noqa: E731 (NaN stays NaN)
        return {
            "macro_crr": np.nanmean(floor(arr["cer"])[idx], axis=1),
            "macro_wrr": np.nanmean(floor(arr["wer"])[idx], axis=1),
            "corpus_crr": floor(corpus_cer),
            "corpus_wrr": floor(corpus_wer),
            "macro_cer": np.nanmean(arr["cer"][idx], axis=1),
            "macro_wer": np.nanmean(arr["wer"][idx], axis=1),
            "corpus_cer": corpus_cer,
            "corpus_wer": corpus_wer,
        }


def _resample_index(n: int, boot_cfg) -> np.ndarray:
    rng = np.random.default_rng(boot_cfg.seed)
    return rng.integers(0, n, size=(boot_cfg.n_resamples, n))


def _interval(samples: np.ndarray, confidence: float) -> list:
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        return [None, None]
    alpha = (1.0 - confidence) / 2.0
    return [float(np.quantile(samples, alpha)), float(np.quantile(samples, 1.0 - alpha))]


def bootstrap_ci(rows: Sequence[Mapping[str, Any]], boot_cfg) -> dict:
    if len(rows) < 2:
        return {k: [None, None] for k in RATE_KEYS}
    res = _resampled_rates(_bootstrap_arrays(rows), _resample_index(len(rows), boot_cfg))
    return {k: _interval(v, boot_cfg.confidence) for k, v in res.items()}


def paired_difference(rows_a: Sequence[Mapping[str, Any]], rows_b: Sequence[Mapping[str, Any]], boot_cfg) -> dict:
    """B - A on common sheets (CRR/WRR: positive = B better; CER/WER: negative = B better).
    CI from identical resamples; ``p_b_better`` = share of resamples where B is better (not a p-value)."""
    a_by, b_by = {r["sheet_id"]: r for r in rows_a}, {r["sheet_id"]: r for r in rows_b}
    common = sorted(set(a_by) & set(b_by))
    a, b = [a_by[s] for s in common], [b_by[s] for s in common]
    point_a, point_b = _rates(a), _rates(b)
    out = {"num_common_sheets": len(common)}
    for k in point_a:
        out[k] = {"a": point_a[k], "b": point_b[k],
                  "diff": None if point_a[k] is None or point_b[k] is None else point_b[k] - point_a[k]}
    if len(common) >= 2:
        idx = _resample_index(len(common), boot_cfg)
        ra, rb = _resampled_rates(_bootstrap_arrays(a), idx), _resampled_rates(_bootstrap_arrays(b), idx)
        for k in point_a:
            diff = rb[k] - ra[k]
            out[k]["ci"] = _interval(diff, boot_cfg.confidence)
            finite = diff[np.isfinite(diff)]
            better = finite > 0 if k in HIGHER_IS_BETTER else finite < 0
            out[k]["p_b_better"] = float(np.mean(better)) if finite.size else None
    return out


def aggregate(rows: Sequence[Mapping[str, Any]], boot_cfg) -> dict:
    defined = [r for r in rows if not r["empty_reference"]]
    out = {
        "num_sheets": len(rows),
        "num_sheets_in_macro": len(defined),
        "num_empty_reference": len(rows) - len(defined),
        "num_empty_hypothesis": sum(1 for r in rows if r["empty_hypothesis"]),
        **_rates(rows),
        "ci95": bootstrap_ci(rows, boot_cfg),
        "crr_distribution": _stats([recognition_rate(r["cer"]) for r in defined]),
        "wrr_distribution": _stats([recognition_rate(r["wer"]) for r in defined]),
        "cer_distribution": _stats([r["cer"] for r in defined]),
        "wer_distribution": _stats([r["wer"] for r in defined]),
        "json_validity_rate": statistics.fmean(1.0 if r["json_valid"] else 0.0 for r in rows) if rows else None,
        "num_json_invalid": sum(1 for r in rows if not r["json_valid"]),
        "num_missing_prediction": sum(1 for r in rows if r.get("missing_prediction")),
        "num_hit_max_new_tokens": sum(1 for r in rows if r.get("hit_max_new_tokens")),
        "output_recovery": {level: sum(1 for r in rows if (r.get("recovery") or "missing") == level)
                            for level in ("strict", "repaired", "salvaged", "unrecoverable", "missing")},
        "char_errors": {k: sum(r[f"char_{k}"] for r in rows) for k in ("sub", "del", "ins")},
        "word_errors": {k: sum(r[f"word_{k}"] for r in rows) for k in ("sub", "del", "ins")},
        "ref_chars": sum(r["ref_chars"] for r in rows),
        "hyp_chars": sum(r["hyp_chars"] for r in rows),
        "ref_words": sum(r["ref_words"] for r in rows),
        "hyp_words": sum(r["hyp_words"] for r in rows),
        "inference_seconds_per_sheet": _stats([r["inference_s"] for r in rows if r.get("inference_s") is not None]),
        "preprocess_seconds_per_sheet": _stats([r["preprocess_s"] for r in rows if r.get("preprocess_s") is not None]),
        "generated_tokens_per_sheet": _stats([r["generated_tokens"] for r in rows if r.get("generated_tokens") is not None]),
        "peak_gpu_memory_mib": {
            "max_total_allocated": max((r["peak_allocated_mib"] for r in rows if r.get("peak_allocated_mib") is not None), default=None),
            "max_total_reserved": max((r["peak_reserved_mib"] for r in rows if r.get("peak_reserved_mib") is not None), default=None),
            "max_single_device_reserved": max((r["peak_device_reserved_mib"] for r in rows if r.get("peak_device_reserved_mib") is not None), default=None),
        },
    }
    return out


def summarize(rows: Sequence[Mapping[str, Any]], boot_cfg) -> dict:
    """Per split (never pooled), with per-question-set breakdowns."""
    out = {}
    for split in sorted({r["split"] for r in rows}):
        split_rows = [r for r in rows if r["split"] == split]
        block = aggregate(split_rows, boot_cfg)
        sets = sorted({str(r["set_id"]) for r in split_rows if r.get("set_id")})
        block["by_set"] = {s: {k: v for k, v in aggregate([r for r in split_rows if str(r.get("set_id")) == s], boot_cfg).items()
                               if k in ("num_sheets", *RATE_KEYS, "json_validity_rate")}
                           for s in sets}
        if split_rows and all(DIAGNOSTIC_MARKER in r for r in split_rows):
            block["diagnostics"] = diagnostics_summary(split_rows, boot_cfg)
        out[split] = block
    return out


# ------------------------------------------------------------------ language-prior diagnostics (evaluation-only)
# They never change the primary metric; they show how much of it a model can earn without reading handwriting.
DIAGNOSTIC_MARKER = "nocopy_ref_chars"
DIAGNOSTIC_DEFINITIONS = {
    "train_prior_reference": "no-vision reference row: for each (question set, question index) the most frequent "
                             "normalised TRAIN answer (ties: lexicographically smallest; an 'na' mode = no text), "
                             "scored on the evaluated sheets exactly like a model",
    "copy_question": "printed question containing the configured marker (\"copy this sentence in your handwriting\"); "
                     "GT copy questions are found in the GT question text, predicted copy items in the predicted "
                     "question text (an unmatched predicted copy answer stays in the non-copy view)",
    "excluding_copy_questions": "primary CER/WER with copy-question answers removed from reference and hypothesis",
    "copy_questions_only": "primary CER/WER restricted to copy-question answers",
    "printed_copy_rate": "over copy answers with a non-empty reference that differs from the printed sentence and a "
                         "matched non-empty predicted copy answer: share of predictions with a smaller Levenshtein "
                         "distance to the printed sentence than to the student's text",
    "prior_answer_rate": "over non-copy questions whose reference differs from the train-prior answer (incl. unanswered "
                         "ones): share where some predicted answer on the sheet equals the prior answer exactly and "
                         "the student did not write that text for another question; exact-match lower bound",
}


def is_copy_question(question: str, marker: str, norm_cfg) -> bool:
    return normalize_for_eval(marker, norm_cfg) in normalize_for_eval(question, norm_cfg)


def printed_sentence(question: str, regex: str, norm_cfg) -> str | None:
    m = re.search(regex, normalize_for_eval(question, norm_cfg))
    return normalize_for_eval(m.group(1), norm_cfg) if m else None


def _answer_text(answer: str, empty_tokens, norm_cfg) -> str:
    text = normalize_for_eval(answer, norm_cfg)
    return "" if text.casefold() in {t.strip().casefold() for t in empty_tokens} else text


def prior_key(set_id, index: int) -> str:
    return f"{set_id}|{index}"


def build_prior_table(sheets, empty_tokens, norm_cfg) -> dict:
    """``{"<set>|<i>": {question, answer, count, n}}`` from GT question/answer lists (train sheets only)."""
    answers: dict = {}
    questions: dict = {}
    for sheet in sheets:
        for i, (q, a) in enumerate(sheet.qa):
            key = prior_key(sheet.set_id, i)
            text = _answer_text(a, empty_tokens, norm_cfg)
            answers.setdefault(key, {})[text] = answers.get(key, {}).get(text, 0) + 1
            q_norm = normalize_for_eval(q, norm_cfg)
            questions.setdefault(key, {})[q_norm] = questions.get(key, {}).get(q_norm, 0) + 1
    table = {}
    for key in sorted(answers):
        answer, count = sorted(answers[key].items(), key=lambda kv: (-kv[1], kv[0]))[0]
        question = sorted(questions[key].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        table[key] = {"question": question, "answer": answer, "count": count, "n": sum(answers[key].values())}
    return table


def prior_items(table: Mapping[str, Any], set_id, num_questions: int) -> list:
    """The reference row's 'prediction' for a sheet: prior answers in question order (no image used)."""
    out = []
    for i in range(num_questions):
        entry = table.get(prior_key(set_id, i))
        if entry is not None:
            out.append({"question": entry["question"], "answer": entry["answer"], "answer_is_empty": not entry["answer"]})
    return out


def sheet_diagnostics(qa, set_id, pred_items, prior_table, diag_cfg, norm_cfg, empty_tokens) -> dict:
    """Per-sheet diagnostic fields. ``pred_items``: processed items (``[]`` for invalid/missing output)."""
    gt = [(normalize_for_eval(q, norm_cfg), _answer_text(a, empty_tokens, norm_cfg),
           is_copy_question(q, diag_cfg.copy_question_marker, norm_cfg), q) for q, a in qa]
    preds = [(normalize_for_eval(it["answer"], norm_cfg), is_copy_question(it["question"], diag_cfg.copy_question_marker, norm_cfg))
             for it in pred_items if not it.get("answer_is_empty")]
    preds = [(a, c) for a, c in preds if a]

    def join(parts):
        return normalize_for_eval(" ".join(p for p in parts if p), norm_cfg)

    out: dict = {}
    views = {
        "nocopy_": (join(a for _, a, c, _ in gt if not c), join(a for a, c in preds if not c)),
        "copy_": (join(a for _, a, c, _ in gt if c), join(a for a, c in preds if c)),
    }
    for prefix, (ref, hyp) in views.items():
        out.update({prefix + k: v for k, v in sheet_metrics(ref, hyp).items()})

    hyp_copy = views["copy_"][1]
    out["copy_item_matched"] = any(c for _, c in preds)
    eligible = hits = exact = 0
    for _, ref, copy, raw_q in gt:
        if not copy or not ref:
            continue
        printed = printed_sentence(raw_q, diag_cfg.printed_sentence_regex, norm_cfg)
        if printed is None or printed == ref or not hyp_copy:
            continue
        eligible += 1
        hits += int(Levenshtein.distance(hyp_copy, printed) < Levenshtein.distance(hyp_copy, ref))
        exact += int(hyp_copy == printed)
    out.update(printed_copy_eligible=eligible, printed_copy_hits=hits, printed_copy_exact_hits=exact)

    pred_answers = {a for a, _ in preds}
    counts = {"prior_eligible": 0, "prior_hits": 0, "prior_eligible_unanswered": 0, "prior_hits_unanswered": 0,
              "prior_question_mismatch": 0}
    for i, (q, ref, copy, _) in enumerate(gt):
        entry = prior_table.get(prior_key(set_id, i))
        if copy or entry is None or not entry["answer"]:
            continue
        if entry["question"] != q:
            counts["prior_question_mismatch"] += 1
            continue
        prior = entry["answer"]
        if ref == prior:
            continue
        written_elsewhere = any(other == prior for j, (_, other, _, _) in enumerate(gt) if j != i)
        hit = int(prior in pred_answers and not written_elsewhere)
        counts["prior_eligible"] += 1
        counts["prior_hits"] += hit
        if not ref:
            counts["prior_eligible_unanswered"] += 1
            counts["prior_hits_unanswered"] += hit
    out.update(counts)
    return out


def _rate(hits: int, n: int) -> dict:
    return {"n": n, "hits": hits, "rate": hits / n if n else None}


def _view_rows(rows, prefix: str) -> list:
    keep = ("crr", "wrr", "cer", "wer", "char_edits", "ref_chars", "word_edits", "ref_words", "empty_reference")
    return [{"sheet_id": r["sheet_id"], **{k: r[prefix + k] for k in keep}} for r in rows]


def diagnostics_summary(rows: Sequence[Mapping[str, Any]], boot_cfg) -> dict:
    views = {}
    for name, prefix in (("excluding_copy_questions", "nocopy_"), ("copy_questions_only", "copy_")):
        vrows = _view_rows(rows, prefix)
        views[name] = {"num_sheets_in_macro": sum(1 for r in vrows if not r["empty_reference"]),
                       **_rates(vrows), "ci95": bootstrap_ci(vrows, boot_cfg)}
    s = lambda k: sum(int(r[k]) for r in rows)  # noqa: E731
    return {
        "definitions": DIAGNOSTIC_DEFINITIONS,
        "views": views,
        "printed_copy": {**_rate(s("printed_copy_hits"), s("printed_copy_eligible")),
                         "exact_hits": s("printed_copy_exact_hits"),
                         "sheets_with_copy_reference": sum(1 for r in rows if int(r["copy_ref_chars"]) > 0),
                         "copy_item_matched": sum(1 for r in rows if r["copy_item_matched"] in (True, "True"))},
        "prior_answer": {**_rate(s("prior_hits"), s("prior_eligible")),
                         "unanswered": _rate(s("prior_hits_unanswered"), s("prior_eligible_unanswered")),
                         "answered_differently": _rate(s("prior_hits") - s("prior_hits_unanswered"),
                                                       s("prior_eligible") - s("prior_eligible_unanswered")),
                         "question_mismatch": s("prior_question_mismatch")},
    }


def headline(summary_block: Mapping[str, Any]) -> dict:
    keys = ("num_sheets", *RATE_KEYS, "json_validity_rate", "num_hit_max_new_tokens")
    out = {k: summary_block.get(k) for k in keys}
    recovery = summary_block.get("output_recovery") or {}
    out.update(num_repaired=recovery.get("repaired"), num_salvaged=recovery.get("salvaged"),
               num_unrecoverable=(recovery.get("unrecoverable") or 0) + (recovery.get("missing") or 0))
    out["ci95"] = summary_block.get("ci95")
    out["inference_s_mean"] = (summary_block.get("inference_seconds_per_sheet") or {}).get("mean")
    out["peak_gpu_mem_mib"] = (summary_block.get("peak_gpu_memory_mib") or {}).get("max_total_reserved")
    return out
