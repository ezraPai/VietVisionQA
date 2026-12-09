"""Convert Qwen perception replies into cached SPEC 3.1 image evidence."""

import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from unicodedata import normalize

from jsonschema import Draft202012Validator, ValidationError

from src.ids import region_id
from src.perception.tiling import merge_regions, tile_windows


ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
PROMPT_VERSION = "perc_v1"
PROMPT_PATH = ROOT / "prompts" / f"{PROMPT_VERSION}.txt"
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


def parse_evidence(
    reply: str, *, image_id: str, source_path: str, width: int, height: int
) -> dict:
    """Convert a raw model reply into the frozen evidence record."""
    reply = reply.strip()
    fence = _FENCED_JSON.fullmatch(reply)
    payload = json.loads(fence.group(1) if fence else reply)
    if not isinstance(payload, dict) or not isinstance(payload.get("summary"), str):
        raise ValueError("Expected a JSON object with a string summary.")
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
        "summary": normalize("NFC", payload["summary"]),
        "regions": regions,
        "model": MODEL_ID,
        "prompt_version": PROMPT_VERSION,
    }
    _validate(evidence)
    return evidence


def _read_cache(path: Path, image_id: str, source_path: str) -> dict | None:
    try:
        evidence = json.loads(path.read_text(encoding="utf-8"))
        _validate(evidence)
    except (FileNotFoundError, ValueError, ValidationError):
        return None

    if (
        evidence["image_id"] == image_id
        and evidence["source"]["type"] == "image"
        and evidence["source"]["path"] == source_path
        and evidence["model"] == MODEL_ID
        and evidence["prompt_version"] == PROMPT_VERSION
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


def _perceive_view(image, prompt, *, image_id: str, source_path: str, generate, retries: int) -> dict:
    width, height = image.size
    follow_up = ""
    for attempt in range(retries + 1):
        reply = generate(image, prompt + follow_up)
        try:
            return parse_evidence(
                reply, image_id=image_id, source_path=source_path, width=width, height=height
            )
        except (ValidationError, ValueError) as error:
            detail = error.message if isinstance(error, ValidationError) else str(error)
            if attempt == retries:
                raise ValueError(
                    f"{image_id} produced invalid evidence after {attempt + 1} attempts. {detail}"
                ) from error
            follow_up = (
                "\n\nThe previous output failed validation. "
                f"Return a complete corrected JSON object. Error: {detail}"
            )


def perceive(
    *,
    image_id: str,
    source_path: str,
    load_image,
    generate,
    cache_root: Path,
    retries: int = 2,
) -> dict:
    """Load one image on demand and cache a validated reply.

    load_image() supplies an image with a (width, height) size. generate(image, prompt)
    supplies the decoded Qwen reply. On a cache hit, neither callback runs.
    """
    if not image_id or "/" in image_id or "\\" in image_id:
        raise ValueError("image_id must be a non-empty filename stem.")
    if retries < 0:
        raise ValueError("retries must be non-negative.")
    cache_path = cache_root / PROMPT_VERSION / f"{image_id}.json"
    cached = _read_cache(cache_path, image_id, source_path)
    if cached is not None:
        return cached

    image = load_image()
    windows = tile_windows(*image.size)
    prompt = PROMPT_PATH.read_text(encoding="utf-8")
    view_options = {
        "image_id": image_id, "source_path": source_path, "generate": generate, "retries": retries,
    }
    if len(windows) == 1:
        evidence = _perceive_view(image, prompt, **view_options)
    else:
        crop_prompt = prompt + (
            "\nThis is a crop of a larger image. Use the full visible crop as the 0-1000 grid "
            "and report only regions visible inside this crop."
        )
        views = []
        summaries = []
        for window in windows:
            try:
                evidence = _perceive_view(image.crop(window), crop_prompt, **view_options)
            except ValueError as error:
                raise ValueError(f"{image_id} failed on source tile {window}. {error}") from error
            views.append((window, evidence["regions"]))
            if evidence["summary"]:
                summaries.append(evidence["summary"])

        regions = merge_regions(views, image.size)
        for index, region in enumerate(regions, start=1):
            region["region_id"] = region_id(image_id, index)
        width, height = image.size
        evidence.update(
            width=width,
            height=height,
            summary=" ".join(dict.fromkeys(summaries)),
            regions=regions,
        )
        _validate(evidence)

    _write_cache(cache_path, evidence)
    return evidence
