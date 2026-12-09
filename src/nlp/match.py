"""Diacritic-insensitive fuzzy matching (SPEC C4), used to match plan targets to evidence text."""

import re

from src.nlp.text import fold

_PUNCT = re.compile(r"[^\w\s]")


def match_key(text: str) -> str:
    """Folded text with punctuation turned into spaces: ``"TP.HCM"`` -> ``"tp hcm"``."""
    return " ".join(_PUNCT.sub(" ", fold(text)).split())


def levenshtein(a: str, b: str) -> int:
    """Edit distance (insert, delete, substitute), O(len(a) * len(b))."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def similarity(a: str, b: str) -> float:
    """1 - normalized edit distance between the match keys, in [0, 1]."""
    fa, fb = match_key(a), match_key(b)
    if not fa and not fb:
        return 1.0
    return 1.0 - levenshtein(fa, fb) / max(len(fa), len(fb))


def fuzzy_match(a: str, b: str, threshold: float = 0.8) -> bool:
    """``fuzzy_match("Ha Noi", "Hà Nội")`` is True."""
    return similarity(a, b) >= threshold


def best_window(text: str, needle: str) -> tuple[float, str]:
    """Best similarity of ``needle`` against any run of words in ``text`` of about its length.

    Returns ``(score, window)`` on match keys. An exact substring of the key scores 1.0.
    """
    ft, fn = match_key(text), match_key(needle)
    if not fn:
        return 0.0, ""
    if f" {fn} " in f" {ft} ":  # whole words only: "ca" is not found in "cao"
        return 1.0, fn
    words, n = ft.split(), len(fn.split())
    best = (0.0, "")
    for size in {max(1, n - 1), n, n + 1}:
        for i in range(max(1, len(words) - size + 1)):
            window = " ".join(words[i:i + size])
            score = 1.0 - levenshtein(window, fn) / max(len(window), len(fn))
            if score > best[0]:
                best = (score, window)
    return best


def fuzzy_contains(text: str, needle: str, threshold: float = 0.8) -> bool:
    """True when ``needle`` appears in ``text`` up to diacritics, case and small typos."""
    return best_window(text, needle)[0] >= threshold
