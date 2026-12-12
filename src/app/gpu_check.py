"""Check the demo's GPU path before starting it (T-040). No OpenRouter calls, no spend.

    py -3.13 -m src.app.gpu_check              # environment checks, then one model load and one generate
    py -3.13 -m src.app.gpu_check --skip-load  # environment checks only (a few seconds)
    npm run gpu-check

Reads ``.env`` the way the server does, then checks in order and stops at the first failure:
  python        the interpreter running this (``npm run api`` uses ``py -3.13``)
  torch         a CUDA build, CUDA available, VVQA_GPU names a device; free VRAM
  torchvision   importable (Qwen3-VL's processor needs it) and built for the same CUDA as torch
  transformers  version, and USE_HUB_KERNELS (the backend sets NO: Hub kernels need Triton)
  model         VVQA_CROP_MODEL_DIR holds config.json and every safetensors shard its index lists
  load          ``backend.gpu_generate``: the same loader, lock and settings the demo uses
  generate      one short reply on a generated image, with time and peak VRAM

Exit code 0 when every check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

from src.app import backend as be  # sets USE_HUB_KERNELS=NO before transformers is imported
from src.app.errors import BackendError

PROMPT = "Read all the text in this image. Reply with the text only."
SAMPLE_TEXT = "VietVisionQA 2026"
MIN_FREE_GB = 10.0  # Qwen3-VL-4B in FP16 plus activations (README: about 10 GB VRAM)


class CheckFailed(Exception):
    """A check failed; the message says what to do."""


def _gb(n_bytes: int) -> float:
    return n_bytes / 1024 ** 3


def _cuda_tag(version: str) -> str | None:
    """'2.11.0+cu128' -> 'cu128'; None for a build without a local tag."""
    return version.split("+", 1)[1] if "+" in version else None


def check_python() -> str:
    return f"{platform.python_version()} at {sys.executable}"


def check_torch(gpu: int) -> str:
    try:
        import torch
    except ImportError as exc:
        raise CheckFailed(f"torch is not installed for this Python ({exc}). Install CUDA PyTorch: "
                          "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128") from exc
    if torch.version.cuda is None:
        raise CheckFailed(f"torch {torch.__version__} is a CPU build. Reinstall from the CUDA index: "
                          "pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128")
    if not torch.cuda.is_available():
        raise CheckFailed(f"torch {torch.__version__} (CUDA {torch.version.cuda}) sees no GPU. "
                          "Check the NVIDIA driver with nvidia-smi.")
    count = torch.cuda.device_count()
    if not 0 <= gpu < count:
        raise CheckFailed(f"VVQA_GPU={gpu}, but torch sees {count} GPU(s): use 0..{count - 1}.")
    free, total = torch.cuda.mem_get_info(gpu)
    note = "" if _gb(free) >= MIN_FREE_GB else f" (warning: under {MIN_FREE_GB:.0f} GB free; close other GPU programs)"
    return (f"{torch.__version__}, CUDA {torch.version.cuda}, GPU {gpu}: {torch.cuda.get_device_name(gpu)}, "
            f"{_gb(free):.1f}/{_gb(total):.1f} GB free{note}")


def check_torchvision() -> str:
    import torch
    try:
        import torchvision
    except ImportError as exc:
        raise CheckFailed(f"torchvision is missing ({exc}). Install it from the same index as torch: "
                          "pip install torchvision --index-url https://download.pytorch.org/whl/cu128") from exc
    tv, tt = _cuda_tag(torchvision.__version__), _cuda_tag(torch.__version__)
    if tv != tt:
        raise CheckFailed(f"torchvision {torchvision.__version__} does not match torch {torch.__version__}. "
                          "Reinstall both together from the PyTorch CUDA index.")
    return torchvision.__version__


def check_transformers() -> str:
    try:
        import transformers
    except ImportError as exc:
        raise CheckFailed(f"transformers is missing ({exc}): pip install -r requirements-crop-and-ask.txt") from exc
    return f"{transformers.__version__}, USE_HUB_KERNELS={os.environ.get('USE_HUB_KERNELS', '(unset)')}"


def check_model_dir() -> str:
    raw = os.environ.get("VVQA_CROP_MODEL_DIR", "")
    if not raw:
        raise CheckFailed("VVQA_CROP_MODEL_DIR is empty, so the demo runs without the GPU. Set it in .env "
                          "to the Qwen3-VL-4B-Instruct folder that holds config.json.")
    model_dir = Path(raw)
    if not (model_dir / "config.json").is_file():
        raise CheckFailed(f"VVQA_CROP_MODEL_DIR={model_dir} has no config.json.")
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        shards = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    missing = [name for name in shards if not (model_dir / name).is_file()]
    if missing:
        raise CheckFailed(f"{model_dir} is missing weight file(s): {', '.join(missing)}. Download the checkpoint again.")
    size = sum((model_dir / name).stat().st_size for name in shards)
    return f"{model_dir} ({len(shards)} shard(s), {_gb(size):.1f} GB)"


def sample_image():
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (640, 200), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=48)
    except TypeError:  # Pillow < 10.1 has no size argument
        font = ImageFont.load_default()
    draw.text((40, 70), SAMPLE_TEXT, fill="black", font=font)
    return image


def _vram(gpu: int, reset: bool = False) -> tuple[float, float]:
    """(allocated GB, peak GB) on ``gpu``; resets the peak first when asked."""
    import torch

    if reset:
        torch.cuda.reset_peak_memory_stats(gpu)
    return _gb(torch.cuda.memory_allocated(gpu)), _gb(torch.cuda.max_memory_allocated(gpu))


def check_load_and_generate() -> tuple[str, str]:
    """Load through the backend (as the first demo request would), then one short generate."""
    gpu = int(os.environ.get("VVQA_GPU", "0"))
    _vram(gpu, reset=True)
    start = perf_counter()
    try:
        with be._GPU_LOCK:
            be._qwen()
    except BackendError as exc:
        raise CheckFailed(exc.message) from exc
    loaded = perf_counter() - start
    load_msg = f"{loaded:.0f} s, {_vram(gpu)[0]:.1f} GB on GPU {gpu}"

    start = perf_counter()
    try:
        reply = be.gpu_generate(sample_image(), PROMPT)
    except RuntimeError as exc:
        raise CheckFailed(f"generate failed: {exc}") from exc
    took = perf_counter() - start
    peak = _vram(gpu)[1]
    found = "reads the sample text" if SAMPLE_TEXT.casefold() in reply.casefold() else "warning: sample text not found"
    gen_msg = f"{took:.1f} s, peak {peak:.1f} GB, reply {reply.strip()[:80]!r} ({found})"
    return load_msg, gen_msg


def run(skip_load: bool = False, out=print) -> int:
    try:
        be.load_env()
    except be.MissingKeyError:
        pass  # the key is for OpenRouter; this check makes no OpenRouter calls
    gpu = int(os.environ.get("VVQA_GPU", "0"))
    steps = [
        ("python", check_python),
        ("torch", lambda: check_torch(gpu)),
        ("torchvision", check_torchvision),
        ("transformers", check_transformers),
        ("model", check_model_dir),
    ]
    for name, step in steps:
        try:
            out(f"OK    {name:<12} {step()}")
        except CheckFailed as exc:
            out(f"FAIL  {name:<12} {exc}")
            return 1
    if skip_load:
        out("SKIP  load/generate (--skip-load)")
        return 0
    out("...   load         loading Qwen3-VL-4B in FP16 (30-60 s)")
    try:
        load_msg, gen_msg = check_load_and_generate()
    except CheckFailed as exc:
        out(f"FAIL  load/generate {exc}")
        return 1
    out(f"OK    {'load':<12} {load_msg}")
    out(f"OK    {'generate':<12} {gen_msg}")
    out("The GPU path works: crop_and_ask and upload perception will run in the demo.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-load", action="store_true", help="Check the environment only; do not load the model.")
    args = parser.parse_args(argv)
    return run(skip_load=args.skip_load)


if __name__ == "__main__":
    sys.exit(main())
