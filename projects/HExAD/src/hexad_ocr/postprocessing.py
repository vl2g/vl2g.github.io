"""ONE fixed postprocessing pipeline (no ablations, no correction of any kind).

Steps, always in this order:

1. JSON parsing      : direct ``json.loads``; else the ```json fenced block; else the
                       first ``{`` .. last ``}`` span. The path taken is recorded.
2. Schema validation : root object with ``root_key`` -> list of objects that have
                       ``question_key`` and ``answer_key``; values must be JSON
                       strings, numbers or null (numbers become their JSON text,
                       null becomes ""). Steps 1+2 succeeding = ``recovery="strict"``
                       (``json_valid=True``).
2a. Repair           : only if 1/2 failed. Deterministic, string-aware SYNTAX fixes on
                       the JSON span; the text of every value is kept verbatim:
                       raw control characters inside strings are escaped, a missing
                       comma between two adjacent values/members is inserted, trailing
                       commas are removed. Re-parse + validate = ``recovery="repaired"``.
2b. Salvage          : only if 2a failed (e.g. output truncated by a repetition loop).
                       Every complete, balanced ``{...}`` object that holds a question
                       and an answer is kept in emission order; an unterminated item is
                       dropped, never closed (closing it would score the loop text).
                       An identical (question, answer) pair may occur at most
                       ``salvage_max_identical_items`` times; the next occurrence is
                       treated as a repetition loop and ends salvage.
                       ``recovery="salvaged"``. Nothing found = ``"unrecoverable"``.
3. Unicode NFC       : on every question and answer.
4. Whitespace        : runs of whitespace (incl. newlines) -> one space; trimmed.
5. Ordering          : the model's emission order (reading order by the prompt
                       contract) is kept; items carry their index (stable,
                       deterministic, no GT information used).
6. Extraction        : handwritten answers that are not empty / an empty-answer
                       token (``na``), joined with ``answer_separator``.

Only ``unrecoverable`` output follows ``evaluation.failure_policy = empty_prediction``:
the hypothesis is the empty string and the sheet stays in every metric.
No spelling, grammar, dictionary, semantic or ground-truth-based correction.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

_FENCE = re.compile(r"```(?:json|JSON)?[ \t]*\r?\n?(.*?)\r?\n?[ \t]*```", re.DOTALL)
_WS = re.compile(r"\s+")


RECOVERY_LEVELS = ("strict", "repaired", "salvaged", "unrecoverable")


@dataclass
class ProcessedSheet:
    json_valid: bool                    # strict parse (steps 1-2) succeeded
    parse_mode: Optional[str]           # direct | code_fence | outer_braces | repaired | salvaged | None
    error: Optional[str]                # why the strict parse failed (None if it succeeded)
    num_items: int
    items: list = field(default_factory=list)   # [{"index", "question", "answer", "answer_is_empty"}]
    hypothesis: str = ""
    num_answers_extracted: int = 0
    ignored_keys: list = field(default_factory=list)
    recovery: str = "unrecoverable"     # strict | repaired | salvaged | unrecoverable
    repairs: list = field(default_factory=list)  # syntax fixes applied (repair step)
    salvage_stopped_at_repetition: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def parse_json(text: str, strip_code_fences: bool, extract_outer_braces: bool) -> tuple:
    """Return ``(object, mode)`` or ``(None, error message)``."""
    stripped = text.strip()
    attempts = [("direct", stripped)]
    if strip_code_fences:
        m = _FENCE.search(stripped)
        if m:
            attempts.append(("code_fence", m.group(1).strip()))
    if extract_outer_braces:
        lo, hi = stripped.find("{"), stripped.rfind("}")
        if 0 <= lo < hi:
            attempts.append(("outer_braces", stripped[lo:hi + 1]))
    last_error = "empty output" if not stripped else "no JSON object found"
    for mode, candidate in attempts:
        try:
            return json.loads(candidate), mode
        except json.JSONDecodeError as exc:
            last_error = f"{mode}: {exc.msg} at char {exc.pos}"
    return None, last_error


def _scalar_to_text(value: Any) -> Optional[str]:
    if value is None:
        return ""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return json.dumps(value)
    return None


def validate_schema(obj: Any, schema_cfg) -> tuple:
    """Return ``(items, ignored_keys, None)`` or ``(None, [], error)``; items keep emission order."""
    if not isinstance(obj, dict):
        return None, [], f"root is {type(obj).__name__}, expected object"
    if schema_cfg.root_key not in obj:
        return None, [], f"root lacks '{schema_cfg.root_key}'"
    seq = obj[schema_cfg.root_key]
    if not isinstance(seq, list):
        return None, [], f"'{schema_cfg.root_key}' is {type(seq).__name__}, expected array"
    ignored = sorted(k for k in obj if k != schema_cfg.root_key)
    items = []
    for i, item in enumerate(seq):
        if not isinstance(item, dict):
            return None, [], f"item {i} is {type(item).__name__}, expected object"
        missing = [k for k in (schema_cfg.question_key, schema_cfg.answer_key) if k not in item]
        if missing:
            return None, [], f"item {i} lacks {missing}"
        q, a = _scalar_to_text(item[schema_cfg.question_key]), _scalar_to_text(item[schema_cfg.answer_key])
        if q is None or a is None:
            return None, [], f"item {i} has a non-scalar question/answer"
        ignored += [f"item.{k}" for k in item if k not in (schema_cfg.question_key, schema_cfg.answer_key)]
        items.append({"index": i, "question": q, "answer": a})
    return items, sorted(set(ignored)), None


_VALUE_END = set('"}]0123456789el')  # last char of a string, object, array, number, true/false/null
_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f"}


def repair_json_text(text: str) -> tuple:
    """String-aware syntax repair -> ``(text, sorted fixes)``. Value text is never changed.

    * raw control characters inside strings -> JSON escapes;
    * ``"value" "key"`` / ``} {`` / ``"value" {`` ... with only whitespace between -> comma inserted;
    * ``,`` directly before ``}`` or ``]`` -> removed.
    """
    out: list = []
    fixes: set = set()
    in_str = esc = False
    last = -1  # index in ``out`` of the last significant (non-whitespace) char outside strings
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                last = len(out)
            elif ord(ch) < 0x20:
                out.append(_CONTROL_ESCAPES.get(ch, "\\u%04x" % ord(ch)))
                fixes.add("control_character_escaped")
                continue
            out.append(ch)
            continue
        if ch in "}]" and last >= 0 and out[last] == ",":
            del out[last]
            fixes.add("trailing_comma_removed")
            last = max((i for i in range(len(out) - 1, -1, -1) if not out[i].isspace()), default=-1)
        if ch in '"{[' and last >= 0 and out[last] in _VALUE_END:
            out.append(",")
            fixes.add("missing_comma_inserted")
        if ch == '"':
            in_str = True
        out.append(ch)
        if not ch.isspace() and ch != '"':
            last = len(out) - 1
    return "".join(out), sorted(fixes)


def _balanced_objects(text: str):
    """Yield every complete ``{...}`` span (string-aware) in order of its opening brace."""
    stack: list = []
    spans: list = []
    in_str = esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            spans.append((stack.pop(), i + 1))
    for start, end in sorted(spans):
        yield text[start:end]


def salvage_items(text: str, schema_cfg, max_identical: int) -> tuple:
    """Complete question/answer objects from broken output -> ``(items, ignored_keys, stopped_at_repetition)``."""
    items, ignored, seen = [], set(), {}
    for span in _balanced_objects(text):
        try:
            obj = json.loads(span)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or schema_cfg.question_key not in obj or schema_cfg.answer_key not in obj:
            continue
        q, a = _scalar_to_text(obj[schema_cfg.question_key]), _scalar_to_text(obj[schema_cfg.answer_key])
        if q is None or a is None:
            continue
        seen[(q, a)] = seen.get((q, a), 0) + 1
        if seen[(q, a)] > max_identical:
            return items, sorted(ignored), True
        ignored |= {f"item.{k}" for k in obj if k not in (schema_cfg.question_key, schema_cfg.answer_key)}
        items.append({"index": len(items), "question": q, "answer": a})
    return items, sorted(ignored), False


def _json_span(text: str, post_cfg) -> str:
    stripped = text.strip()
    if post_cfg.strip_code_fences:
        m = _FENCE.search(stripped)
        if m:
            return m.group(1).strip()
        if stripped.startswith("```"):  # opening fence of a truncated output
            stripped = re.sub(r"^```(?:json|JSON)?[ \t]*\r?\n?", "", stripped)
    if post_cfg.extract_outer_braces:
        lo = stripped.find("{")
        if lo >= 0:
            hi = stripped.rfind("}")
            return stripped[lo:hi + 1] if hi > lo else stripped[lo:]
    return stripped


def normalize_text(text: str, unicode_form: str) -> str:
    return _WS.sub(" ", unicodedata.normalize(unicode_form, text)).strip()


def is_empty_answer(answer: str, empty_tokens) -> bool:
    return not answer or answer.casefold() in {t.strip().casefold() for t in empty_tokens}


def postprocess(raw_text: str, post_cfg, schema_cfg) -> ProcessedSheet:
    obj, mode_or_error = parse_json(raw_text, post_cfg.strip_code_fences, post_cfg.extract_outer_braces)
    items = None
    if obj is None:
        strict_error = f"json_parse: {mode_or_error}"
    else:
        items, ignored, error = validate_schema(obj, schema_cfg)
        strict_error = None if items is not None else f"schema: {error}"
    if items is not None:
        return _finish(items, ignored, post_cfg, json_valid=True, parse_mode=mode_or_error, error=None,
                       recovery="strict")

    repaired, fixes = repair_json_text(_json_span(raw_text, post_cfg)) if post_cfg.repair_json else ("", [])
    if post_cfg.repair_json and fixes:
        try:
            items, ignored, _ = validate_schema(json.loads(repaired), schema_cfg)
        except json.JSONDecodeError:
            items = None
        if items is not None:
            return _finish(items, ignored, post_cfg, json_valid=False, parse_mode="repaired", error=strict_error,
                           recovery="repaired", repairs=fixes)

    if post_cfg.salvage_items:
        source = repaired if post_cfg.repair_json else raw_text
        items, ignored, stopped = salvage_items(source, schema_cfg, post_cfg.salvage_max_identical_items)
        if items:
            return _finish(items, ignored, post_cfg, json_valid=False, parse_mode="salvaged", error=strict_error,
                           recovery="salvaged", repairs=fixes, stopped=stopped)
    return ProcessedSheet(False, None, strict_error, 0, recovery="unrecoverable", repairs=fixes)


def _finish(items, ignored, post_cfg, *, json_valid, parse_mode, error, recovery, repairs=(), stopped=False):
    out_items = []
    for item in sorted(items, key=lambda x: x["index"]):
        q = normalize_text(item["question"], post_cfg.unicode_form)
        a = normalize_text(item["answer"], post_cfg.unicode_form)
        out_items.append({"index": item["index"], "question": q, "answer": a,
                          "answer_is_empty": is_empty_answer(a, post_cfg.empty_answer_tokens)})
    answers = [it["answer"] for it in out_items if not it["answer_is_empty"]]
    return ProcessedSheet(json_valid, parse_mode, error, len(out_items), out_items,
                          post_cfg.answer_separator.join(answers), len(answers), list(ignored), recovery,
                          list(repairs), stopped)


def target_json(qa, schema_cfg, post_cfg, gt_empty_tokens) -> str:
    """Training target in the exact output schema: GT questions/answers, NFC + whitespace normalised,
    unanswered (``na``) as "". Serialisation is deterministic (key order fixed, no ASCII escaping)."""
    items = []
    for q, a in qa:
        a_norm = normalize_text(a, post_cfg.unicode_form)
        if is_empty_answer(a_norm, gt_empty_tokens):
            a_norm = ""
        items.append({schema_cfg.question_key: normalize_text(q, post_cfg.unicode_form), schema_cfg.answer_key: a_norm})
    return json.dumps({schema_cfg.root_key: items}, ensure_ascii=False)
