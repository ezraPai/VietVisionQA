"""Run the 192-image VietVisionQA perception cache on a local CUDA GPU."""

import argparse
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from time import perf_counter
from urllib.parse import quote
from urllib.request import urlopen

from src.ids import dataset_image_id
from src.perception.evidence import (
    MODEL_ID, PROMPT_VERSION, PROMPT_VERSIONS, ROOT, perceive, read_cached_evidence,
)
from src.perception.tiling import MODEL_MAX_PIXELS


MANIFEST = ROOT / "data" / "splits" / "single_test_images.json"
REVIEW_MANIFEST = ROOT / "data" / "splits" / "t010_images.json"
DEFAULT_CACHE = ROOT / "cache" / "evidence"
IMAGE_COUNT = 192


def _options(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE, help="Evidence cache parent directory.")
    parser.add_argument("--prompt-version", choices=PROMPT_VERSIONS, default=PROMPT_VERSION,
                        help="Perception prompt and cache version. Default is perc_v1.")
    parser.add_argument("--review-sample", action="store_true", help="Use the ten T-010 review images.")
    parser.add_argument("--check-cache", action="store_true", help="Report validated cache coverage without running Qwen.")
    parser.add_argument("--limit", type=int, help="Process at most this many pending images in this invocation.")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index. Default is 0.")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Output token limit per generation.")
    parser.add_argument("--model-dir", type=Path, help="Use the Qwen checkpoint already available in this directory.")
    parser.add_argument("--image-dir", type=Path, help="Read the original test JPEGs from this directory.")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.gpu < 0:
        parser.error("--gpu must be non-negative.")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    return args


def _image_sources(review_sample: bool = False) -> dict[str, tuple[str, str]]:
    manifest = REVIEW_MANIFEST if review_sample else MANIFEST
    expected_count = 10 if review_sample else IMAGE_COUNT
    sample = json.loads(manifest.read_text(encoding="utf-8"))
    base = (
        f"https://huggingface.co/datasets/{sample['dataset']}/resolve/"
        f"{sample['revision']}/images/"
    )
    sources = {}
    for filename in sample["images"]:
        if "/" in filename or "\\" in filename or not filename.lower().endswith((".jpg", ".jpeg")):
            raise ValueError(f"Invalid test image filename {filename!r}.")
        image_id = dataset_image_id(filename)
        if image_id in sources:
            raise ValueError(f"Duplicate test image {image_id}.")
        sources[image_id] = (filename, base + quote(filename))
    if len(sources) != expected_count:
        raise ValueError(f"Expected {expected_count} distinct images, got {len(sources)}.")
    return sources


def _pending_images(sources: dict, cache_root: Path, prompt_version: str) -> list[str]:
    directory = cache_root / prompt_version
    return [
        image_id for image_id, (_, url) in sources.items()
        if read_cached_evidence(
            directory / f"{image_id}.json", image_id, url, prompt_version=prompt_version,
        ) is None
    ]


def _read_image(filename: str, source_url: str, image_dir: Path | None):
    from PIL import Image

    if image_dir is not None:
        with Image.open(image_dir / filename) as image:
            return image.convert("RGB")
    with urlopen(source_url, timeout=45) as response:
        image_data = BytesIO(response.read())
    with Image.open(image_data) as image:
        return image.convert("RGB")


def _load_generator(args: argparse.Namespace):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available() or args.gpu >= torch.cuda.device_count():
        raise RuntimeError("Select an available NVIDIA GPU and install CUDA-enabled PyTorch and torchvision.")
    device = torch.device("cuda", args.gpu)

    model_source = MODEL_ID
    if args.model_dir is not None:
        if not (args.model_dir / "config.json").is_file():
            raise FileNotFoundError(f"Set --model-dir to the checkpoint folder containing config.json. Got {args.model_dir}")
        model_source = str(args.model_dir.resolve())
    options = {"local_files_only": args.model_dir is not None}
    if args.model_dir is None and (revision := getattr(args, "revision", None)):
        options["revision"] = revision
    processor = AutoProcessor.from_pretrained(model_source, **options)
    processor.image_processor.size = {
        "shortest_edge": 64 * 32 * 32,
        "longest_edge": getattr(args, "max_pixels", MODEL_MAX_PIXELS),
    }
    print(f"Loading {MODEL_ID} in FP16 on {torch.cuda.get_device_name(args.gpu)} ({device}).", flush=True)
    load_on_cpu = getattr(args, "load_on_cpu", False)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_source,
        **options,
        use_safetensors=True,
        dtype=torch.float16,
        device_map={"": "cpu" if load_on_cpu else args.gpu},
        attn_implementation="sdpa",
    )
    if load_on_cpu:
        # Transfer the loaded FP16 parameters once to keep GPU loading memory bounded.
        model.to(device)
    model.eval()
    if model.dtype != torch.float16 or model.device != device:
        raise RuntimeError(f"Expected FP16 on {device}. Found {model.dtype} on {model.device}.")

    def generate(image, prompt: str) -> str:
        content = []
        if image is None:
            stage = "Summary"
            print("  Summarizing merged region text.", flush=True)
        else:
            stage = "View"
            print(f"  Localizing {image.width} x {image.height} view.", flush=True)
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        tokens = generated[0, inputs["input_ids"].shape[1]:]
        if len(tokens) == args.max_new_tokens:
            print(f"  {stage} reached the {args.max_new_tokens}-token output limit.", flush=True)
        return processor.decode(tokens, skip_special_tokens=True)

    return generate


def _log_failure(path: Path, image_id: str, filename: str, source_url: str, error: Exception) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "image_id": image_id,
        "filename": filename,
        "source": source_url,
        "error": str(error),
    }
    with path.open("a", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    args = _options(argv)
    sources = _image_sources(args.review_sample)
    pending = _pending_images(sources, args.cache_root, args.prompt_version)
    print(f"Valid cache: {len(sources) - len(pending)}/{len(sources)}. Pending: {len(pending)}.", flush=True)
    if args.check_cache or not pending:
        if pending:
            print("Pending IDs: " + ", ".join(pending))
        return 0

    batch = pending[:args.limit]
    if args.image_dir is not None and not args.image_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist at {args.image_dir}.")
    generate = _load_generator(args)
    failure_dir = args.cache_root
    if args.prompt_version != PROMPT_VERSION:
        failure_dir /= args.prompt_version
    failures = failure_dir / "evidence_cache_failures.jsonl"
    failed = 0
    for index, image_id in enumerate(batch, start=1):
        filename, source_url = sources[image_id]
        print(f"[{index}/{len(batch)}] {image_id}", flush=True)
        started = perf_counter()
        try:
            record = perceive(
                image_id=image_id,
                source_path=source_url,
                load_image=lambda: _read_image(filename, source_url, args.image_dir),
                generate=generate,
                cache_root=args.cache_root,
                split_failed_views=True,
                prompt_version=args.prompt_version,
            )
        except (OSError, RuntimeError, ValueError) as error:
            _log_failure(failures, image_id, filename, source_url, error)
            failed += 1
            print(f"  Failed: {error}", flush=True)
        else:
            print(f"  Cached {len(record['regions'])} regions in {perf_counter() - started:.1f} s.", flush=True)

    count = len(sources) - len(_pending_images(sources, args.cache_root, args.prompt_version))
    print(f"Valid cache: {count}/{len(sources)} in {args.cache_root / args.prompt_version}.")
    if failed:
        print(f"{failed} failed in this batch. See {failures}.")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
