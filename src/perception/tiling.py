"""Plan overlapping Qwen views and project their regions to source pixels."""

from math import isqrt


MODEL_MAX_PIXELS = 768 * 32 * 32
# Each view keeps at least about 70% of its linear resolution at the model cap.
MAX_VIEW_PIXELS = 2 * MODEL_MAX_PIXELS
Box = tuple[int, int, int, int]


def _starts(length: int, span: int) -> list[int]:
    end = length - span
    if end == 0:
        return [0]
    stride = span - span // 5
    intervals = (end + stride - 1) // stride
    return [round(index * end / intervals) for index in range(intervals + 1)]


def tile_windows(width: int, height: int) -> list[Box]:
    """Cover the image with overlapping views sized for the model."""
    if width < 1 or height < 1:
        raise ValueError("Image width and height must be positive.")

    short, long = sorted((width, height))
    max_strip_short_edge = isqrt(2 * MAX_VIEW_PIXELS)
    short_span = short if short <= max_strip_short_edge else isqrt(MAX_VIEW_PIXELS)
    long_span = min(long, short_span * 2, MAX_VIEW_PIXELS // short_span)
    tile_width, tile_height = (
        (short_span, long_span) if width <= height else (long_span, short_span)
    )
    return [
        (left, top, left + tile_width, top + tile_height)
        for top in _starts(height, tile_height)
        for left in _starts(width, tile_width)
    ]


def split_window(window: Box) -> list[Box]:
    """Return two smaller views with overlap along the longer axis."""
    left, top, right, bottom = window
    width, height = right - left, bottom - top
    length = max(width, height)
    if length < 2:
        return []
    span = min(length - 1, (length + length // 5 + 1) // 2)
    if width >= height:
        return [(left, top, left + span, bottom), (right - span, top, right, bottom)]
    return [(left, top, right, top + span), (left, bottom - span, right, bottom)]


def _clearance(box: list[int], window: Box, image_size: tuple[int, int]) -> int:
    x0, y0, x1, y1 = box
    left, top, right, bottom = window
    width, height = image_size
    margins = [
        margin for margin, interior in (
            (x0 - left, left > 0),
            (y0 - top, top > 0),
            (right - x1, right < width),
            (bottom - y1, bottom < height),
        ) if interior
    ]
    return min(margins, default=max(image_size))


def _duplicates(region: dict, kept: dict) -> bool:
    text = " ".join(region["text"].casefold().split())
    kept_text = " ".join(kept["text"].casefold().split())
    if region["kind"] != kept["kind"] or text != kept_text:
        return False

    x0, y0, x1, y1 = region["bbox"]
    kx0, ky0, kx1, ky1 = kept["bbox"]
    intersection = (
        max(0, min(x1, kx1) - max(x0, kx0))
        * max(0, min(y1, ky1) - max(y0, ky0))
    )
    area = (x1 - x0) * (y1 - y0)
    kept_area = (kx1 - kx0) * (ky1 - ky0)
    if text:
        return intersection >= 0.65 * min(area, kept_area)
    return intersection >= 0.65 * (area + kept_area - intersection)


def merge_regions(
    views: list[tuple[Box, list[dict]]], image_size: tuple[int, int]
) -> list[dict]:
    """Offset tile-local boxes and keep the most interior duplicate view."""
    candidates = []
    for view_index, (window, regions) in enumerate(views):
        left, top, _, _ = window
        for region in regions:
            x0, y0, x1, y1 = region["bbox"]
            box = [x0 + left, y0 + top, x1 + left, y1 + top]
            candidates.append((
                _clearance(box, window, image_size),
                view_index,
                dict(region, bbox=box),
            ))
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)

    kept = []
    for _, view_index, region in candidates:
        if not any(
            view_index != kept_view and _duplicates(region, previous)
            for kept_view, previous in kept
        ):
            kept.append((view_index, region))
    return sorted(
        (region for _, region in kept),
        key=lambda region: (region["bbox"][1], region["bbox"][0]),
    )
