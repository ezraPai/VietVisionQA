"""Vietnamese number parsing (SPEC C4).

Conventions, checked on the 300 ``course_300`` gold answers (T-013):

- ``.`` groups thousands when every group after it has exactly 3 digits:
  ``1.045`` -> 1045, ``263.287.066`` -> 263287066 (24 of 24 such answers).
- ``,`` is the decimal mark: ``36,15`` -> 36.15, ``0,001`` -> 0.001,
  ``2,790 tỷ`` -> 2.79 (billion). The data has no comma-grouped thousands.
- A ``.`` that does not group thousands is a decimal point: ``46.7`` -> 46.7.
- With both marks, the last one is the decimal mark: ``1.234,5`` -> 1234.5,
  ``2,116.7`` -> 2116.7.
- ``, `` (comma and space) separates list items: ``1.009, 547`` is two numbers.
- A ``-`` right after a digit is a range (``9-9,5``), not a sign.

The ambiguous case is a single ``.`` followed by exactly 3 digits (``1.234``):
it is read as thousands, as in every such gold answer.
"""

import re

from src.nlp.text import fold

# A number token: digits with optional . , groups. Separators must sit between digits.
_NUMBER = re.compile(r"(?<![\d.,])(?P<sign>[-−+]?)(?P<num>\d+(?:[.,]\d+)*)(?![\d])")
_THOUSANDS_DOT = re.compile(r"\d{1,3}(?:\.\d{3})+")

# Scale words, longest first so "nghìn tỷ" wins over "nghìn".
SCALES = [
    ("nghin ty", 10**12), ("ngan ty", 10**12),
    ("ty", 10**9), ("ti", 10**9),
    ("trieu", 10**6),
    ("nghin", 10**3), ("ngan", 10**3),
]
_SCALE = re.compile(r"^\s*(" + "|".join(re.escape(w) for w, _ in SCALES) + r")\b")


def _clean(value: float) -> int | float:
    value = float(f"{value:.15g}")
    return int(value) if value.is_integer() and abs(value) < 2**53 else value


def parse_number_token(token: str) -> int | float | None:
    """Parse one bare token such as ``1.234,5``. Returns None when it is not a number."""
    token = token.strip()
    if not re.fullmatch(r"\d+(?:[.,]\d+)*", token):
        return None
    dots, commas = token.count("."), token.count(",")
    if dots and commas:
        decimal = "," if token.rfind(",") > token.rfind(".") else "."
        group = "." if decimal == "," else ","
        int_part, _, frac = token.rpartition(decimal)
        if decimal in int_part or not re.fullmatch(r"\d{1,3}(?:" + re.escape(group) + r"\d{3})*", int_part):
            return None
        return _clean(float(int_part.replace(group, "") + "." + frac))
    if dots:
        if _THOUSANDS_DOT.fullmatch(token):
            return int(token.replace(".", ""))
        if dots == 1:
            return _clean(float(token))
        return None  # "29.01.5": not a number
    if commas:
        if commas == 1:
            return _clean(float(token.replace(",", ".")))
        return None  # "1,234,567" does not occur in the data; refuse rather than guess
    return int(token)


def _signed(sign: str, value: int | float) -> int | float:
    return -value if sign in ("-", "−") else value


def _scale_after(text: str, end: int) -> tuple[int, int]:
    """Multiplier of a scale word right after position ``end`` in ``text``, and where it ends."""
    rest = text[end:]
    folded = fold(rest[:20])
    match = _SCALE.match(folded)
    if not match:
        return 1, end
    word = match.group(1)
    factor = dict(SCALES)[word]
    # Advance in the original text by the same number of words.
    words = len(word.split())
    original = re.match(r"\s*" + r"\s+".join([r"\S+"] * words), rest)
    return factor, end + (original.end() if original else 0)


def parse_vi_number(text: str, scale: bool = False) -> int | float | None:
    """Parse text that is exactly one number, e.g. ``"1.234,5"``, ``"-2,5"``, ``"15,93%"``.

    With ``scale=True`` a scale word may follow: ``"36,15 tỷ"`` -> 36150000000.
    Returns None for anything else (dates, ranges, several numbers, words).
    """
    text = text.strip()
    found = list(iter_numbers(text, scale=scale))
    if len(found) != 1:
        return None
    value, start, end = found[0]
    rest = text[end:].strip()
    if text[:start].strip() or rest not in ("", "%"):
        return None
    return value


def iter_numbers(text: str, scale: bool = False):
    """Yield ``(value, start, end)`` for each number in ``text``."""
    for match in _NUMBER.finditer(text):
        sign = match.group("sign")
        if sign and match.start() > 0 and text[match.start() - 1].isdigit():
            sign = ""  # "9-9,5" is a range
        start = match.start() if sign else match.start("num")
        value = parse_number_token(match.group("num"))
        if value is None:
            continue
        end = match.end()
        if scale:
            factor, end = _scale_after(text, end)
            value = _clean(value * factor) if factor != 1 else value
        yield _signed(sign, value), start, end


def extract_numbers(text: str, scale: bool = False) -> list[int | float]:
    """Every number in ``text``, in order: ``"1.009, 547, 436"`` -> [1009, 547, 436]."""
    return [value for value, _, _ in iter_numbers(text, scale=scale)]
