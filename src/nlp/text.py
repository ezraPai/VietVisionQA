"""Unicode normalization and diacritic folding (SPEC C4).

Stored text stays NFC (SPEC 3.1). ``fold`` is only for comparing text.
"""

import re
import unicodedata

_SPACE = re.compile(r"\s+")


def nfc(text: str) -> str:
    """Unicode NFC, the form every stored string uses."""
    return unicodedata.normalize("NFC", text)


def strip_diacritics(text: str) -> str:
    """Remove Vietnamese tone and vowel marks; ``đ``/``Đ`` become ``d``/``D``."""
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn"))


def fold(text: str) -> str:
    """Matching key: NFC, lowercase, no diacritics, single spaces, trimmed.

    ``fold("  Hà   Nội ") == fold("ha noi") == "ha noi"``.
    """
    return _SPACE.sub(" ", strip_diacritics(nfc(text)).casefold()).strip()
