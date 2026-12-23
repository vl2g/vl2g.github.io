from __future__ import annotations

import random

import pytest

from hexad_ocr.config import load_config
from hexad_ocr.evaluator import aggregate, bootstrap_ci, normalize_for_eval, paired_difference, sheet_metrics


@pytest.fixture(scope="module")
def ecfg():
    from hexad_ocr.cli import PROJECT_ROOT

    return load_config(PROJECT_ROOT / "configs", PROJECT_ROOT).base.evaluation


def _lev(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def test_known_values_on_devanagari_code_points():
    m = sheet_metrics("राम घर", "रम घर जा")
    assert m["ref_chars"] == 6 and m["char_edits"] == _lev("राम घर", "रम घर जा")
    assert m["cer"] == pytest.approx(m["char_edits"] / 6)
    assert m["ref_words"] == 2 and m["word_sub"] == 1 and m["word_ins"] == 1 and m["wer"] == 1.0


def test_matches_reference_dp_on_random_strings():
    rng = random.Random(0)
    alphabet = "कखगघ ािीु"
    for _ in range(200):
        a = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 15)))
        b = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 15)))
        m = sheet_metrics(a, b)
        assert m["char_edits"] == _lev(a, b)
        assert m["char_sub"] + m["char_del"] + m["char_ins"] == m["char_edits"]
        assert m["hyp_chars"] - m["ref_chars"] == m["char_ins"] - m["char_del"]
        assert m["word_edits"] == _lev(a.split(), b.split())


def test_empty_cases():
    assert sheet_metrics("क ख", "")["cer"] == 1.0 and sheet_metrics("क ख", "")["wer"] == 1.0
    m = sheet_metrics("", "क")
    assert m["cer"] is None and m["empty_reference"] and m["char_ins"] == 1


def _row(sid, ref, hyp, **kw):
    return {"sheet_id": sid, "split": "val", "set_id": "S1", "json_valid": True, **sheet_metrics(ref, hyp), **kw}


def test_macro_vs_corpus_and_empty_reference(ecfg):
    rows = [_row("a", "कखगघ", "कखगघ"), _row("b", "क", "ख"), _row("c", "", "गग")]
    agg = aggregate(rows, ecfg.bootstrap)
    assert agg["macro_cer"] == pytest.approx((0 + 1) / 2)
    assert agg["corpus_cer"] == pytest.approx((0 + 1 + 2) / 5)
    assert agg["num_sheets_in_macro"] == 2 and agg["json_validity_rate"] == 1.0


def test_normalisation_is_symmetric_and_removes_zero_width(ecfg):
    import unicodedata

    norm = ecfg.normalization
    a = "क\u200dष  \n" + unicodedata.normalize("NFD", "क़")
    assert normalize_for_eval(a, norm) == "कष " + unicodedata.normalize("NFC", "क़")


def test_bootstrap_is_seeded_and_brackets_point(ecfg):
    rng = random.Random(1)
    rows = [_row(str(i), "कखगघङ", "".join(rng.choice("कखगघङ") for _ in range(5))) for i in range(40)]
    ci1, ci2 = bootstrap_ci(rows, ecfg.bootstrap), bootstrap_ci(rows, ecfg.bootstrap)
    assert ci1 == ci2
    point = aggregate(rows, ecfg.bootstrap)
    for k in ("macro_cer", "corpus_cer"):
        assert ci1[k][0] <= point[k] <= ci1[k][1]


def test_paired_difference(ecfg):
    a = [_row(str(i), "कखग", "कखग" if i % 2 else "क") for i in range(20)]
    same = paired_difference(a, a, ecfg.bootstrap)
    assert same["macro_cer"]["diff"] == 0 and same["macro_cer"]["ci"] == [0.0, 0.0]
    better = [_row(str(i), "कखग", "कखग") for i in range(20)]
    d = paired_difference(a, better, ecfg.bootstrap)
    assert d["macro_cer"]["diff"] < 0 and d["macro_cer"]["ci"][1] < 0 and d["macro_cer"]["p_b_better"] == 1.0


# ---------------------------------------------------------------- language-prior diagnostics (REVIEW C1)
class _Sheet:
    def __init__(self, set_id, qa):
        self.set_id, self.qa = set_id, qa


COPY_Q = "इन वाक्यों को अपनी लिखावट में लिखिए- राम घर जाता है।"


@pytest.fixture(scope="module")
def full_cfg():
    from hexad_ocr.cli import PROJECT_ROOT

    return load_config(PROJECT_ROOT / "configs", PROJECT_ROOT).base


def _diag(cfg, qa, items, table, set_id="S2"):
    from hexad_ocr.evaluator import sheet_diagnostics

    items = [{"question": q, "answer": a, "answer_is_empty": not a} for q, a in items]
    return sheet_diagnostics(qa, set_id, items, table, cfg.evaluation.diagnostics, cfg.evaluation.normalization,
                             cfg.ground_truth.empty_answer_tokens)


def test_copy_marker_and_printed_sentence(full_cfg):
    from hexad_ocr.evaluator import is_copy_question, printed_sentence

    d, n = full_cfg.evaluation.diagnostics, full_cfg.evaluation.normalization
    assert is_copy_question(COPY_Q, d.copy_question_marker, n) and not is_copy_question("प्रश्न?", d.copy_question_marker, n)
    assert printed_sentence(COPY_Q, d.printed_sentence_regex, n) == "राम घर जाता है।"
    real = "इन वाक्यों को अपनी लिखावट में लिखिए- राम एक लड़का है। उनकी बहन का नाम गीता है। गीता जोधपुर में रहती हैं।"
    assert printed_sentence(real, d.printed_sentence_regex, n).startswith("राम एक लड़का है।")


def test_prior_table_mode_tie_break_and_na(full_cfg):
    from hexad_ocr.evaluator import build_prior_table

    sheets = [_Sheet("S1", [("q?", a), ("r?", "na")]) for a in ("ख", "क", "ख", "क", "ग")]
    t = build_prior_table(sheets, ["na"], full_cfg.evaluation.normalization)
    assert t["S1|0"] == {"question": "q?", "answer": "क", "count": 2, "n": 5}  # 2-2 tie -> smallest
    assert t["S1|1"]["answer"] == ""


def test_diagnostic_views_split_copy_answers_by_question_text(full_cfg):
    qa = [("q?", "क ख"), (COPY_Q, "राम घर जाता हे")]
    d = _diag(full_cfg, qa, [("q?", "क ख"), (COPY_Q, "राम घर जाता हे")], {})
    assert d["nocopy_cer"] == 0 and d["copy_cer"] == 0 and d["copy_item_matched"]
    # predicted copy answer under an unrecognisable question stays in the non-copy view (penalised there)
    d = _diag(full_cfg, qa, [("q?", "क ख"), ("garbled", "राम घर जाता हे")], {})
    assert d["nocopy_char_ins"] > 0 and d["copy_cer"] == 1.0 and not d["copy_item_matched"]


def test_printed_copy_rule(full_cfg):
    qa = [(COPY_Q, "राम घर जाता हे")]
    assert _diag(full_cfg, qa, [(COPY_Q, "राम घर जाता है।")], {})["printed_copy_hits"] == 1
    assert _diag(full_cfg, qa, [(COPY_Q, "राम घर जाता हे")], {})["printed_copy_hits"] == 0
    same = _diag(full_cfg, [(COPY_Q, "राम घर जाता है।")], [(COPY_Q, "राम घर जाता है।")], {})
    assert same["printed_copy_eligible"] == 0  # student copied perfectly: copying cannot be told apart
    assert _diag(full_cfg, qa, [], {})["printed_copy_eligible"] == 0  # no predicted copy answer


def test_prior_answer_rule(full_cfg):
    table = {"S2|0": {"question": "q?", "answer": "जयपुर"}, "S2|1": {"question": "r?", "answer": "107"},
             "S2|2": {"question": "s?", "answer": "नेहरू"}}
    qa = [("q?", "दिल्ली"), ("r?", "na"), ("s?", "नेहरू")]
    d = _diag(full_cfg, qa, [("q?", "जयपुर"), ("r?", "107"), ("s?", "नेहरू")], table)
    assert (d["prior_eligible"], d["prior_hits"]) == (2, 2)  # q (answered differently) + r (unanswered)
    assert (d["prior_eligible_unanswered"], d["prior_hits_unanswered"]) == (1, 1)
    d = _diag(full_cfg, qa, [("q?", "दिल्ली"), ("r?", ""), ("s?", "नेहरू")], table)
    assert d["prior_hits"] == 0
    # the student wrote the prior text for another question -> not counted as answered-from-knowledge
    qa2 = [("q?", "दिल्ली"), ("r?", "जयपुर")]
    d = _diag(full_cfg, qa2, [("q?", "जयपुर"), ("r?", "जयपुर")], {"S2|0": table["S2|0"]})
    assert (d["prior_eligible"], d["prior_hits"]) == (1, 0)
    d = _diag(full_cfg, [("changed?", "x")], [], {"S2|0": table["S2|0"]})
    assert d["prior_question_mismatch"] == 1 and d["prior_eligible"] == 0


# ---------------------------------------------------------------- CRR / WRR (zero floor), primary metrics
def test_recognition_rates_use_the_zero_floor(ecfg):
    from hexad_ocr.evaluator import recognition_rate

    assert recognition_rate(0.0) == 100.0 and recognition_rate(0.25) == 75.0
    assert recognition_rate(1.7) == 0.0 and recognition_rate(None) is None
    m = sheet_metrics("कखगघ", "कखगघ अ ब स द ए फ")  # over-generation: CER > 1
    assert m["cer"] > 1 and m["crr"] == 0.0


def test_macro_and_corpus_crr(ecfg):
    rows = [_row("a", "कखगघ", "कखगघ"), _row("b", "क", "खगघङ"), _row("c", "कख", "कग")]
    agg = aggregate(rows, ecfg.bootstrap)
    assert agg["macro_crr"] == pytest.approx((100 + 0 + 50) / 3)          # sheet b floored at 0, not -300
    corpus_cer = (0 + 4 + 1) / (4 + 1 + 2)
    assert agg["corpus_crr"] == pytest.approx(100 * (1 - corpus_cer))
    assert agg["macro_cer"] == pytest.approx((0 + 4 + 0.5) / 3)           # secondary metric unchanged
    lo, hi = agg["ci95"]["macro_crr"]
    assert 0 <= lo <= agg["macro_crr"] <= hi <= 100


def test_corpus_crr_floor(ecfg):
    rows = [_row("a", "क", "खखखख")]
    assert aggregate(rows, ecfg.bootstrap)["corpus_crr"] == 0.0


def test_paired_difference_direction_for_crr(ecfg):
    a = [_row(str(i), "कखग", "क") for i in range(10)]
    b = [_row(str(i), "कखग", "कखग") for i in range(10)]
    d = paired_difference(a, b, ecfg.bootstrap)
    assert d["macro_crr"]["diff"] > 0 and d["macro_crr"]["p_b_better"] == 1.0
    assert d["macro_cer"]["diff"] < 0 and d["macro_cer"]["p_b_better"] == 1.0
