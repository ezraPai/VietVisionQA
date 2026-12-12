"""Inspect an original image or PDF clip with the local Qwen model."""

from argparse import Namespace
from functools import cache
from math import ceil, sqrt
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

from src.agent.llm import parse_json
from src.ids import ABSTAIN
from src.nlp.text import nfc
from src.perception.build_evidence_cache import ROOT, _load_generator, _read_image


CROP_PROMPT_VERSION = "crop_v1"
CROP_PROMPT = ROOT / "prompts" / f"{CROP_PROMPT_VERSION}.txt"
PDF_CROP_DPI = 400
MAX_CROP_PIXELS = 384 * 32 * 32
CROP_MAX_NEW_TOKENS = 128
CROP_NOT_VISIBLE = "The requested answer is not visible in the crop."
CROP_PADDING = 0.15


def _local_source(path: str) -> Path:
    return ROOT / Path(path)


def _check_bbox(bbox: list[int], size: tuple[int, int]) -> None:
    if not isinstance(bbox, list) or len(bbox) != 4 or any(type(value) is not int for value in bbox):
        raise ValueError("Crop bbox must contain four integer pixel coordinates.")
    x0, y0, x1, y1 = bbox
    width, height = size
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Crop bbox {bbox} must have positive area inside {width} x {height} pixels.")


def _image_crop(source_path: str, bbox: list[int], size: tuple[int, int], image_dir: Path | None):
    url = urlsplit(source_path)
    if url.scheme in {"http", "https"}:
        filename = unquote(PurePosixPath(url.path).name)
        if not filename or filename in {".", ".."} or "/" in filename or "\\" in filename:
            raise ValueError("The image URL does not have a valid filename.")
        image = _read_image(filename, source_path, image_dir)
    else:
        path = _local_source(source_path)
        image = _read_image(path.name, source_path, path.parent)
    with image:
        if image.size != size:
            raise ValueError(f"Source image size {image.size} does not match the evidence size {size}.")
        return image.crop(tuple(bbox))


def _pdf_crop(source: dict, bbox: list[int], size: tuple[int, int]):
    import pymupdf
    from PIL import Image

    page_index, dpi = source["page"], source["dpi"]
    if type(page_index) is not int or page_index < 0 or type(dpi) is not int or dpi <= 0:
        raise ValueError("PDF evidence requires a zero-based page and a positive source DPI.")

    with pymupdf.open(_local_source(source["path"])) as document:
        page = document.load_page(page_index)
        pixel_scale = dpi / 72
        source_pixels = (page.rect * pixel_scale).irect
        if (source_pixels.width, source_pixels.height) != size:
            raise ValueError(f"PDF page size at {dpi} DPI does not match the evidence size {size}.")
        x0, y0, x1, y1 = bbox
        # The rendered bbox and get_pixmap clip both use the displayed (rotated) page.
        clip = pymupdf.Rect(
            (source_pixels.x0 + x0) / pixel_scale,
            (source_pixels.y0 + y0) / pixel_scale,
            (source_pixels.x0 + x1) / pixel_scale,
            (source_pixels.y0 + y1) / pixel_scale,
        )
        pixmap = page.get_pixmap(dpi=PDF_CROP_DPI, clip=clip, colorspace=pymupdf.csRGB)
        return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def _fit_for_model(image, *, upscale: bool):
    from PIL import Image

    # Pad unusually thin crops so the Qwen image processor can resize them.
    short_edge = ceil(max(image.size) / 100)
    canvas = tuple(max(length, short_edge) for length in image.size)
    factor = min(2 if upscale else 1, sqrt(MAX_CROP_PIXELS / (canvas[0] * canvas[1])))
    size = tuple(max(1, int(length * factor)) for length in image.size)
    canvas = tuple(max(1, int(length * factor)) for length in canvas)
    if size != image.size:
        resized = image.resize(size, Image.Resampling.LANCZOS)
        image.close()
        image = resized
    if canvas == size:
        return image
    padded = Image.new("RGB", canvas, "white")
    padded.paste(image, ((canvas[0] - size[0]) // 2, (canvas[1] - size[1]) // 2))
    image.close()
    return padded


def _padded_bbox(bbox: list[int], size: tuple[int, int]) -> list[int]:
    x0, y0, x1, y1 = bbox
    width, height = size
    pad_x = ceil((x1 - x0) * CROP_PADDING)
    pad_y = ceil((y1 - y0) * CROP_PADDING)
    return [max(0, x0 - pad_x), max(0, y0 - pad_y), min(width, x1 + pad_x), min(height, y1 + pad_y)]


def _matching_half(bbox: list[int], size: tuple[int, int]) -> list[int]:
    """Expand toward the nearest half along the longer axis and keep the original area."""
    width, height = size
    axis = 1 if height >= width else 0
    limit = size[axis]
    overlap = ceil(limit / 2 * CROP_PADDING)
    expanded = [0, 0, width, height]
    if bbox[axis] + bbox[axis + 2] <= limit:
        expanded[axis + 2] = max(bbox[axis + 2], min(limit, ceil(limit / 2) + overlap))
    else:
        expanded[axis] = min(bbox[axis], max(0, limit // 2 - overlap))
    return expanded


def make_crop_tool(evidence: dict[str, dict], generate, *, image_dir: Path | None = None,
                   prompt_text: str | None = None, recover: bool = False):
    """Bind the question's evidence and a reusable Qwen generator to the crop tool."""

    def inspect(source: dict, bbox: list[int], size: tuple[int, int], question: str, region_id: str) -> dict:
        is_image = source["type"] == "image"
        if is_image:
            crop = _image_crop(source["path"], bbox, size, image_dir)
        else:
            crop = _pdf_crop(source, bbox, size)

        with _fit_for_model(crop, upscale=is_image) as view:
            template = CROP_PROMPT.read_text(encoding="utf-8") if prompt_text is None else prompt_text
            answer = parse_json(generate(view, template.format(question=question)))
        if not isinstance(answer, dict) or not isinstance(answer.get("text"), str):
            raise ValueError("Qwen must return a JSON object with a text string.")
        text = nfc(answer["text"].strip())
        if not text or text == ABSTAIN:
            return {"error": CROP_NOT_VISIBLE}
        return {
            "region_id": region_id,
            "kind": answer.get("kind"),
            "bbox": bbox,
            "text": text,
            "origin": "crop",
        }

    def crop_and_ask(args: dict, *, region_id: str) -> dict:
        record = evidence[args["image_id"]]
        bbox = args["bbox"]
        size = record["width"], record["height"]
        _check_bbox(bbox, size)
        source, question = record["source"], args["question"]
        if not recover:
            return inspect(source, bbox, size, question, region_id)
        padded = _padded_bbox(bbox, size)
        result = inspect(source, padded, size, question, region_id)
        if result.get("error") != CROP_NOT_VISIBLE:
            return result
        expanded = _matching_half(padded, size)
        if expanded == padded:
            return {"error": f"{CROP_NOT_VISIBLE} Inspected bbox {padded}."}
        result = inspect(source, expanded, size, question, region_id)
        if result.get("error") == CROP_NOT_VISIBLE:
            return {"error": f"{CROP_NOT_VISIBLE} Inspected bboxes {padded} and {expanded}."}
        return result

    return crop_and_ask


def qwen_crop_generator(*, model_dir: Path | None = None, gpu: int = 0, revision: str | None = None,
                        load_on_cpu: bool = False):
    """Load the FP16 model on the first crop and reuse it for the rest of the run."""

    @cache
    def load():
        args = Namespace(model_dir=model_dir, gpu=gpu, max_new_tokens=CROP_MAX_NEW_TOKENS, revision=revision)
        if load_on_cpu:
            args.load_on_cpu = True
            args.max_pixels = MAX_CROP_PIXELS
        return _load_generator(args)

    def generate(image, prompt: str) -> str:
        stage = "model loading"
        try:
            model_generate = load()
            stage = "generation"
            return model_generate(image, prompt)
        except RuntimeError as exc:
            if "cuda out of memory" not in str(exc).casefold():
                raise
            raise RuntimeError(f"CUDA out of memory during crop {stage}: {exc}") from exc

    return generate
