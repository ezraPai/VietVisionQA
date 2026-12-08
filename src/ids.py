"""Build the shared IDs defined in SPEC 3.6."""

import re
from pathlib import PurePosixPath


ABSTAIN = "<ABSTAIN>"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]*$")


def _check_name(value: str, what: str) -> str:
    # Underscores are reserved as ID separators.
    if not _NAME.fullmatch(value):
        raise ValueError(f"Invalid {what} {value!r}: use letters, digits and hyphens.")
    return value


def _check_index(n: int, what: str, start: int) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < start:
        raise ValueError(f"{what} must be an integer >= {start}, got {n!r}.")
    return n


def dataset_image_id(image_path: str) -> str:
    """ViInfographicVQA image: ``4813.jpg`` -> ``vig_4813``."""
    stem = PurePosixPath(image_path.replace("\\", "/")).stem
    return f"vig_{_check_name(stem, 'image file stem')}"


def demo_image_id(name: str) -> str:
    """Demo photo (D4): ``receipt01`` -> ``demo_receipt01``."""
    return f"demo_{_check_name(name, 'demo name')}"


def page_image_id(doc_id: str, page: int) -> str:
    """PDF page, zero-based: ``("invoice01", 0)`` -> ``invoice01_p000``."""
    return f"{_check_name(doc_id, 'doc_id')}_p{_check_index(page, 'page', 0):03d}"


def region_id(image_id: str, n: int) -> str:
    """Perception region, numbered from 1 within an evidence file."""
    return f"{image_id}_r{_check_index(n, 'region number', 1):02d}"


def crop_region_id(image_id: str, n: int) -> str:
    """crop_and_ask region, numbered from 1 within a question."""
    return f"{image_id}_c{_check_index(n, 'crop number', 1):02d}"
