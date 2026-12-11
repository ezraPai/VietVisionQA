"""Render PDF pages and extract native words in displayed-page pixel coordinates."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterator
from unicodedata import category

import pymupdf
from PIL import Image

from src.ids import page_image_id
from src.nlp.text import nfc


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PDF_DPI = 144
MAX_GARBLED_FRACTION = 0.15
MIN_WORD_OVERLAP = 0.65
_CID = re.compile(r"\(cid:\d+\)")


@dataclass(frozen=True)
class PdfWord:
    bbox: tuple[int, int, int, int]
    text: str
    line: tuple[int, int]
    index: int
    invalid_count: int


@dataclass
class PdfPage:
    image_id: str
    source: dict
    image: Image.Image
    words: list[PdfWord]
    text_layer: str


def _text_quality(text: str) -> tuple[int, int]:
    text = _CID.sub("\ufffd", text)
    chars = [char for char in text if not char.isspace()]
    invalid = sum(char == "\ufffd" or category(char) in {"Cc", "Co", "Cs", "Cn"} for char in chars)
    return invalid, len(chars)


def _page_words(page: pymupdf.Page, pixmap: pymupdf.Pixmap, dpi: int) -> tuple[list[PdfWord], str]:
    scale = dpi / 72
    flags = pymupdf.TEXTFLAGS_WORDS & ~getattr(pymupdf, "TEXT_USE_CID_FOR_UNKNOWN_UNICODE", 0)
    words = []
    invalid_chars = total_chars = 0
    for x0, y0, x1, y1, raw, block, line, index in page.get_text("words", flags=flags):
        text = nfc(raw).strip()
        bad, length = _text_quality(text)
        if not length:
            continue
        rect = (pymupdf.Rect(x0, y0, x1, y1) * page.rotation_matrix * scale).irect
        left, top = max(0, rect.x0 - pixmap.x), max(0, rect.y0 - pixmap.y)
        right = min(pixmap.width, rect.x1 - pixmap.x)
        bottom = min(pixmap.height, rect.y1 - pixmap.y)
        if left >= right or top >= bottom:
            continue
        invalid_chars += bad
        total_chars += length
        words.append(PdfWord((left, top, right, bottom), text, (block, line), index, bad))

    if not words:
        return [], "missing"
    if invalid_chars / total_chars >= MAX_GARBLED_FRACTION:
        return words, "garbled"
    return words, "usable"


def load_pdf(path: Path, *, dpi: int = DEFAULT_PDF_DPI, doc_id: str | None = None) -> Iterator[PdfPage]:
    """Yield rendered pages one at a time. The caller owns each page's image."""
    if type(dpi) is not int or dpi <= 0:
        raise ValueError("PDF rendering DPI must be a positive integer.")
    path = Path(path).resolve(strict=True)
    source_path = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    document_id = doc_id if doc_id is not None else path.stem
    page_image_id(document_id, 0)
    with pymupdf.open(path) as document:
        if not document.is_pdf or document.needs_pass or not len(document):
            raise ValueError("Expected a readable, non-empty PDF.")
        for page in document:
            pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
            words, text_layer = _page_words(page, pixmap, dpi)
            yield PdfPage(
                page_image_id(document_id, page.number),
                {"type": "pdf", "path": source_path, "page": page.number, "dpi": dpi},
                Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples),
                words,
                text_layer,
            )


def _overlap_fraction(word: PdfWord, box: list[int]) -> float:
    x0, y0, x1, y1 = word.bbox
    left, top, right, bottom = box
    width = max(0, min(x1, right) - max(x0, left))
    height = max(0, min(y1, bottom) - max(y0, top))
    return width * height / ((x1 - x0) * (y1 - y0))


def merge_text_layer(page: PdfPage, regions: list[dict]) -> list[dict]:
    """Use native words where they reliably match a VLM region's layout."""
    if page.text_layer != "usable":
        return regions

    by_region = defaultdict(list)
    for word in page.words:
        candidates = []
        for index, region in enumerate(regions):
            box = region["bbox"]
            overlap = _overlap_fraction(word, box)
            if overlap >= MIN_WORD_OVERLAP:
                area = (box[2] - box[0]) * (box[3] - box[1])
                candidates.append((overlap, -area, -index))
        if candidates:
            _, _, negative_index = max(candidates)
            by_region[-negative_index].append(word)

    merged = list(regions)
    for index, words in by_region.items():
        if any(word.invalid_count for word in words):
            continue
        lines = defaultdict(list)
        for word in sorted(words, key=lambda word: (word.line, word.index)):
            lines[word.line].append(word.text)
        native = "\n".join(" ".join(line) for line in lines.values())
        vlm_chars = sum(not char.isspace() for char in regions[index]["text"])
        native_chars = sum(not char.isspace() for char in native)
        # Keep the VLM transcription when the native layer covers only a fragment.
        if native_chars * 2 >= vlm_chars:
            merged[index] = dict(regions[index], text=native, origin="pdf_text_layer")
    return merged
