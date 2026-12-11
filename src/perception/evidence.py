"""Convert Qwen perception replies into cached SPEC 3.1 image evidence."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from unicodedata import normalize

from jsonschema import Draft202012Validator, ValidationError

from src.ids import region_id
from src.perception.tiling import merge_regions, split_window, tile_windows


ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
PROMPT_VERSION = "perc_v1"
TWO_PASS_PROMPT_VERSION = "perc_v2"
PROMPT_VERSIONS = (PROMPT_VERSION, TWO_PASS_PROMPT_VERSION)
PROMPTS = ROOT / "prompts"
SCHEMA_PATH = ROOT / "schemas" / "evidence.schema.json"
_VALIDATOR = Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))
_FENCED_JSON = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


def _pixel_bbox(box: list, width: int, height: int) -> list[int]:
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(type(value) not in (int, float) or not 0 <= value <= 1000 for value in box)
    ):
        raise ValueError("bbox_2d must contain four numbers on the 0-1000 grid.")
    return [round(value * size / 1000) for value, size in zip(box, (width, height) * 2)]


def _validate(evidence: dict) -> None:
    _VALIDATOR.validate(evidence)
    width, height = evidence["width"], evidence["height"]
    for region in evidence["regions"]:
        x0, y0, x1, y1 = region["bbox"]
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"Invalid pixel box for {region['region_id']}: {region['bbox']}.")


def _json_object(reply: str) -> dict:
    reply = reply.strip()
    fence = _FENCED_JSON.fullmatch(reply)
    payload = json.loads(fence.group(1) if fence else reply)
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")
    return payload


def parse_evidence(
    reply: str, *, image_id: str, source_path: str, width: int, height: int,
    prompt_version: str = PROMPT_VERSION,
) -> dict:
    """Convert a view reply into an evidence record."""
    payload = _json_object(reply)
    summary = "" if prompt_version == TWO_PASS_PROMPT_VERSION else payload.get("summary")
    if not isinstance(summary, str):
        raise ValueError("Expected a string summary.")
    if not isinstance(payload.get("regions"), list):
        raise ValueError("Expected a regions array.")

    regions = []
    for index, item in enumerate(payload["regions"], start=1):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ValueError(f"Region {index} must be an object with a text string.")
        regions.append({
            "region_id": region_id(image_id, index),
            "kind": item.get("kind"),
            "bbox": _pixel_bbox(item.get("bbox_2d"), width, height),
            "text": normalize("NFC", item["text"]),
            "origin": "vlm",
        })

    evidence = {
        "image_id": image_id,
        "source": {"type": "image", "path": source_path, "page": None, "dpi": None},
        "width": width,
        "height": height,
        "summary": normalize("NFC", summary),
        "regions": regions,
        "model": MODEL_ID,
        "prompt_version": prompt_version,
    }
    _validate(evidence)
    return evidence


def read_cached_evidence(
    path: Path, image_id: str, source_path: str, *, prompt_version: str = PROMPT_VERSION,
    source: dict | None = None,
) -> dict | None:
    if source is None:
        source = {"type": "image", "path": source_path, "page": None, "dpi": None}
    try:
        evidence = json.loads(path.read_text(encoding="utf-8"))
        _validate(evidence)
        if source["type"] == "pdf" and path.stat().st_mtime_ns < (ROOT / source_path).stat().st_mtime_ns:
            return None
    except (FileNotFoundError, ValueError, ValidationError):
        return None

    if (
        evidence["image_id"] == image_id
        and evidence["source"] == source
        and evidence["model"] == MODEL_ID
        and evidence["prompt_version"] == prompt_version
    ):
        return evidence
    return None


def _write_cache(path: Path, evidence: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", dir=path.parent, suffix=".tmp", encoding="utf-8", newline="\n", delete=False
        ) as output:
            temp_path = Path(output.name)
            json.dump(evidence, output, ensure_ascii=False, indent=2)
            output.write("\n")
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _generate_validated(image, prompt, *, generate, parse, retries: int, description: str):
    follow_up = ""
    for attempt in range(retries + 1):
        reply = generate(image, prompt + follow_up)
        try:
            return parse(reply)
        except (ValidationError, ValueError) as error:
            detail = error.message if isinstance(error, ValidationError) else str(error)
            if attempt == retries:
                raise ValueError(
                    f"{description} after {attempt + 1} attempts. {detail}"
                ) from error
            follow_up = (
                "\n\nThe previous output failed validation. "
                f"Return a complete corrected JSON object. Error: {detail}"
            )


def _parse_summary(reply: str) -> str:
    summary = _json_object(reply).get("summary")
    if not isinstance(summary, str):
        raise ValueError("Expected a string summary.")
    return normalize("NFC", summary.strip())


def _summarize_regions(evidence: dict, *, generate, retries: int) -> str:
    regions = evidence["regions"]
    if not any(region["text"].strip() for region in regions):
        return ""

    ordered_regions = sorted(regions, key=lambda region: (region["bbox"][1], region["bbox"][0]))
    region_data = json.dumps(ordered_regions, ensure_ascii=False)
    prompt = (PROMPTS / f"{TWO_PASS_PROMPT_VERSION}_summary.txt").read_text(encoding="utf-8")
    return _generate_validated(
        None, f"{prompt}\n\nRegion records:\n{region_data}",
        generate=generate, parse=_parse_summary, retries=retries,
        description=f"{evidence['image_id']} produced an invalid summary",
    )


def perceive(
    *,
    image_id: str,
    source_path: str,
    load_image,
    generate,
    cache_root: Path,
    retries: int = 2,
    split_failed_views: bool = False,
    prompt_version: str = PROMPT_VERSION,
    source: dict | None = None,
    refine_regions: Callable[[list[dict]], list[dict]] | None = None,
) -> dict:
    """Load one image on demand and cache a validated reply.

    load_image() supplies an image with a (width, height) size. generate(image, prompt)
    supplies the decoded Qwen reply. For perc_v2, generate(None, prompt) supplies
    a final text-only summary. On a cache hit, neither callback runs.
    split_failed_views enables one overlapping split after a view exhausts its retries.
    PDF callers supply source metadata and can refine regions before the summary.
    """
    if not image_id or "/" in image_id or "\\" in image_id:
        raise ValueError("image_id must be a non-empty filename stem.")
    if retries < 0:
        raise ValueError("retries must be non-negative.")
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"Unknown perception prompt version: {prompt_version}")
    cache_path = cache_root / prompt_version / f"{image_id}.json"
    if source is not None and source.get("path") != source_path:
        raise ValueError("The source metadata must refer to source_path.")
    cached = read_cached_evidence(
        cache_path, image_id, source_path, prompt_version=prompt_version, source=source,
    )
    if cached is not None:
        return cached

    image = load_image()
    width, height = image.size
    full_image = (0, 0, width, height)
    windows = tile_windows(width, height)
    prompt = (PROMPTS / f"{prompt_version}.txt").read_text(encoding="utf-8")
    crop_prompt = prompt + (
        "\nThis is a crop of a larger image. Use the full visible crop as the 0-1000 grid "
        "and report only regions visible inside this crop."
    )

    def read_view(window):
        full = window == full_image
        view = image if full else image.crop(window)
        view_width, view_height = view.size

        def parse_view(reply: str) -> dict:
            return parse_evidence(
                reply, image_id=image_id, source_path=source_path,
                width=view_width, height=view_height, prompt_version=prompt_version,
            )

        try:
            return _generate_validated(
                view, prompt if full else crop_prompt,
                generate=generate, parse=parse_view, retries=retries,
                description=f"{image_id} produced invalid evidence",
            )
        except ValueError as error:
            if full:
                raise
            raise ValueError(f"{image_id} failed on source tile {window}. {error}") from error

    views = []
    for window in windows:
        try:
            view = read_view(window)
        except ValueError:
            halves = split_window(window) if split_failed_views else []
            if not halves:
                raise
            for half in halves:
                views.append((half, read_view(half)))
        else:
            views.append((window, view))

    evidence = views[0][1]
    if views[0][0] != full_image:
        regions = merge_regions([(window, view["regions"]) for window, view in views], image.size)
        summaries = [view["summary"] for _, view in views if view["summary"]]
        for index, region in enumerate(regions, start=1):
            region["region_id"] = region_id(image_id, index)
        evidence.update(
            width=width,
            height=height,
            summary=" ".join(dict.fromkeys(summaries)),
            regions=regions,
        )
    if source is not None:
        evidence["source"] = source
    if refine_regions is not None:
        evidence["regions"] = refine_regions(evidence["regions"])
    if prompt_version == TWO_PASS_PROMPT_VERSION:
        evidence["summary"] = _summarize_regions(evidence, generate=generate, retries=retries)

    _validate(evidence)
    _write_cache(cache_path, evidence)
    return evidence
