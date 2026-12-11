"""Answer formatter (SPEC C8): ``pred_raw`` -> ``pred`` in the benchmark's answer style.

Deterministic Python, no API call. The rules come from the train-split study in
``results/T-020/style_notes.md``. In short:

- an answer is *computed* when ``plan.operations`` holds an arithmetic step; the gold then is a bare
  number (no unit, no ``%``, no ``~``, no thousands dot), as in 3,028 of 3,028 such train answers;
- a looked-up number keeps its unit as written (the gold copies the image), ``phần trăm`` becomes ``%``;
- the decimal mark is a comma, lists are joined with ``, ``, dates are not zero-padded;
- a numeric list with a ``plan.unit`` keeps the numbers only.

Safety: the formatter never changes a numeric value. When it cannot parse the input it returns the
input with light cleanup only (hints, markdown, whitespace), and ``<ABSTAIN>`` passes through unchanged.
"""

import re
from collections import Counter

from src.ids import ABSTAIN
from src.nlp.numbers import iter_numbers, parse_number_token
from src.nlp.text import fold, nfc

COMPUTE_OPS = {"sum", "difference", "ratio", "percent_change", "average", "count", "round"}
APPROX = ("~", "khoảng", "xấp xỉ", "hơn", "gần", "trên", "ít nhất")

_HINT = re.compile(r"\s*\(=\s*[-−+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\)")
_PREFIX = re.compile(r"^\s*(?:đáp án|câu trả lời|trả lời|kết quả|answer)\s*[:：]\s*", re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:[-*•+]\s+|#{1,6}\s+|\d{1,2}[.)]\s+(?=\D))")
_THOUSANDS = re.compile(r"\d{1,3}(?:\.\d{3})+")
_QUOTES = "\"'“”‘’«»`"


# --------------------------------------------------------------------------- cleanup

def _strip_line(line: str) -> str:
    line = _BULLET.sub("", line)
    line = line.replace("**", "").replace("__", "").replace("`", "")
    return re.sub(r"\s+", " ", line).strip()


def cleanup(text: str, join_lines: bool = False) -> str:
    """Light cleanup: NFC, plain-value hints, markdown, answer prefixes, quotes, whitespace.

    Keeps the first non-empty line, or joins all lines with ``, `` when ``join_lines`` (lists)."""
    text = _HINT.sub("", nfc(text or ""))
    lines = [ln for ln in (_strip_line(x) for x in text.splitlines()) if ln]
    if not lines:
        return ""
    text = ", ".join(ln.rstrip(",;") for ln in lines) if join_lines else lines[0]
    text = _PREFIX.sub("", text).strip()
    if len(text) > 1 and text[0] in _QUOTES and text[-1] in _QUOTES:
        text = text[1:-1].strip()
    return text


# --------------------------------------------------------------------------- numbers

def _sub_multiset(small: list, big: list) -> bool:
    return not (Counter(small) - Counter(big))


def _is_year(value) -> bool:
    return isinstance(value, int) and 1900 <= value <= 2100


def _group(digits: str) -> str:
    return f"{int(digits):,}".replace(",", ".")


def format_token(token: str, computed: bool) -> str:
    """Restyle one number token without changing its value (checked); returns it unchanged if unsure."""
    sign = token[0] if token[:1] in "-−+" else ""
    body = token[len(sign):]
    value = parse_number_token(body)
    if value is None:
        return token
    new = body
    if "." in body and "," not in body:
        if _THOUSANDS.fullmatch(body):
            if computed:
                new = body.replace(".", "")
        elif body.count(".") == 1:
            new = body.replace(".", ",")  # decimal point -> decimal comma
    elif body.isdigit() and not computed and len(body) >= 4 and not _is_year(int(body)) and body[0] != "0":
        new = _group(body)
    if parse_number_token(new) != value:  # value guard
        return token
    return sign + new


def _restyle_numbers(text: str, computed: bool) -> str:
    out, last = [], 0
    for _, start, end in iter_numbers(text):
        out += [text[last:start], format_token(text[start:end], computed)]
        last = end
    out.append(text[last:])
    return "".join(out)


def _is_percent(suffix: str) -> bool:
    s = fold(suffix).lstrip()
    return s.startswith("%") or s.startswith("phan tram")


def _is_unit_phrase(suffix: str, unit: str | None) -> bool:
    """Is ``suffix`` a unit (or ``%``) and nothing else? A short unit phrase, or one that starts with
    the plan unit followed by more words (a restated sentence)."""
    s = fold(suffix).rstrip(" .")
    if not s or _is_percent(suffix):
        return True
    if unit and (s == fold(unit) or s.startswith(fold(unit) + " ")):
        return True
    return len(s.split()) <= 3 and not re.search(r"\d", s) and not re.search(r"[,;:()]", suffix)


def _leading_unit(suffix: str, unit: str | None) -> str:
    """The unit as written: the whole short suffix, or just the plan unit when the suffix is a sentence."""
    suffix = suffix.strip().rstrip(".").strip()
    if unit and fold(suffix).startswith(fold(unit)) and len(suffix.split()) > len(unit.split()) + 2:
        return " ".join(suffix.split()[: len(unit.split())])
    return suffix


def _format_number(text: str, plan: dict, computed: bool) -> str | None:
    """``[~ ]number[ unit]``, or None when ``text`` is not one number with a recognisable unit."""
    found = list(iter_numbers(text))
    if len(found) != 1:
        return None
    _, start, end = found[0]
    prefix, token, suffix = text[:start], text[start:end], text[end:].strip()
    if not _is_unit_phrase(suffix, plan.get("unit")):
        return None
    number = format_token(token, computed)
    if computed:  # the gold of a computed answer is a bare number
        return number
    tilde = re.search(r"~\s*$", prefix)  # a restated sentence is dropped, its "~" stays
    lead = tilde.group(0) if tilde else ""
    if not suffix.strip(" ."):
        return lead + number
    if _is_percent(suffix):
        return f"{lead}{number}%"
    return f"{lead}{number} {_leading_unit(suffix, plan.get('unit'))}"


# --------------------------------------------------------------------------- lists, dates

def _format_list(text: str, plan: dict, computed: bool) -> str:
    text = re.sub(r"\s*;\s*", ", ", text)
    if not plan.get("unit"):
        return text
    items = [i.strip() for i in text.split(", ") if i.strip()]
    if len(items) < 2:
        return text
    numbers = []
    for item in items:
        found = list(iter_numbers(item))
        if len(found) != 1:
            return text  # labels with their own numbers, ranges, empty items: leave the list alone
        _, start, end = found[0]
        numbers.append(format_token(item[start:end], computed))
    return ", ".join(numbers)


_LONG_DATE = re.compile(r"(?:ngày\s+)?(\d{1,2})\s+tháng\s+(\d{1,2})(?:\s+năm\s+(\d{4}))?", re.IGNORECASE)
_MONTH_YEAR = re.compile(r"tháng\s+(\d{1,2})\s+năm\s+(\d{4})", re.IGNORECASE)
_ISO = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_SLASH = re.compile(r"(?<![\d/.,])0?(\d{1,2})/0?(\d{1,2})(?=(?:/\d{2,4})?(?![\d/]))")


def _format_date(text: str) -> str:
    text = _ISO.sub(lambda m: f"{int(m[3])}/{int(m[2])}/{m[1]}", text)
    if re.fullmatch(_LONG_DATE, text.strip().rstrip(".")):
        m = _LONG_DATE.fullmatch(text.strip().rstrip("."))
        text = f"{int(m[1])}/{int(m[2])}" + (f"/{m[3]}" if m[3] else "")
    elif re.fullmatch(_MONTH_YEAR, text.strip().rstrip(".")):
        m = _MONTH_YEAR.fullmatch(text.strip().rstrip("."))
        text = f"{int(m[1])}/{m[2]}"
    return _SLASH.sub(lambda m: f"{int(m[1])}/{int(m[2])}", text)


# --------------------------------------------------------------------------- entry point

def is_computed(plan: dict) -> bool:
    return bool(COMPUTE_OPS & set((plan or {}).get("operations") or []))


def format_answer(pred_raw: str, plan: dict) -> str:
    """Format a raw answer in the benchmark style by ``plan["answer_type"]`` and ``plan["unit"]``.

    ``plan`` may be ``{}`` (systems without a planner): only the light cleanup runs."""
    if pred_raw is None:
        return ""
    if pred_raw.strip() == ABSTAIN:
        return pred_raw
    plan = plan or {}
    kind = plan.get("answer_type")
    computed = is_computed(plan)
    clean = cleanup(pred_raw, join_lines=kind == "list")
    if not clean or clean == ABSTAIN:
        return clean

    result: str | None = None
    if kind == "number":
        result = _format_number(clean, plan, computed)
        if result is not None:
            result = result.strip()
    elif kind == "list":
        result = _format_list(clean, plan, computed)
    elif kind == "date":
        result = _format_date(clean)
    if result is None:
        return clean
    # Value guard: every number of the result must come from the input, with the same value.
    before = [v for v, _, _ in iter_numbers(clean)]
    after = [v for v, _, _ in iter_numbers(result)]
    if (before and not after) or not _sub_multiset(after, before):
        return clean
    return result
