"""Backend facade for the demo page (C10, T-040): B3, cached evidence, and the Qwen3-VL GPU parts.

What runs where:
  B3   planner + reasoner over OpenRouter (``reason_run.run_question``) on cached evidence in
       ``cache/evidence/<version>/``. A page without cached evidence raises ``evidence_missing``.
  GPU  only when VVQA_CROP_MODEL_DIR names a Qwen3-VL-4B checkpoint. One FP16 model is loaded on
       first use and shared by:
         crop        ``crop_and_ask`` inside B3. Off: the tool returns its error, B3 carries on.
         perception  ``perceive_pages`` for uploads without evidence (images ``perc_v1``,
                     PDFs ``perc_v2`` with the text layer), written to the evidence cache.
       Every GPU call holds one lock, so concurrent requests run one at a time.
  B1   only answers saved in ``results/E-01`` (same image, same question); else ``b1_unavailable``.
  demo examples  ``data/demo/examples/<example_id>.json``, written by ``save_example``.

Env (read at call time):
  VVQA_B3_CONFIG       B3 YAML (default ``configs/demo_b3.yaml``: the T-021 gate config plus ``finalize_v1``)
  VVQA_EVIDENCE        comma-separated evidence versions to try in order (default: the config's
                       ``evidence``, then ``perc_v2``). One question never mixes versions (SPEC D-14).
  VVQA_BUDGET_USD      OpenRouter spend cap for this process (default 2.0)
  VVQA_CROP_MODEL_DIR  Qwen3-VL-4B-Instruct checkpoint folder (with config.json); turns the GPU parts on
  VVQA_GPU             CUDA device index (default 0)
  USE_HUB_KERNELS      set to NO here unless already set: transformers 5 otherwise loads Hub kernels
                       (Liger) that import Triton, which Windows lacks, and Qwen fails on its first call
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # before anything imports transformers

import hashlib
import itertools
import json
import re
import tempfile
import threading
from argparse import Namespace
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

import httpx
import pymupdf
import yaml
from PIL import Image

from src.agent.llm import Budget, BudgetExceeded, MissingKeyError, OpenRouterClient, load_env
from src.agent.reason_run import run_question
from src.agent.reasoner import EVIDENCE_DIR, EvidenceError, load_evidence
from src.app.errors import BackendError
from src.ids import ABSTAIN, dataset_image_id, demo_image_id
from src.loader.pdf import DEFAULT_PDF_DPI, load_pdf
from src.perception.build_evidence_cache import _load_generator
from src.perception.evidence import perceive
from src.perception.pdf import perceive_pdf
from src.nlp.text import nfc

LABEL = "backend thật"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "demo_b3.yaml"
EXAMPLES_DIR = ROOT / "data" / "demo" / "examples"
B1_RESULTS_DIR = ROOT / "results" / "E-01"
IMAGE_CACHE = ROOT / "data" / "raw" / "images"  # gitignored; dataset images downloaded for display
PAGE_DIR = Path(tempfile.gettempdir()) / "vvqa_ui"  # rendered PDF pages for display
UPLOAD_DIR = ROOT / "data" / "raw" / "uploads"  # gitignored; kept so crop_and_ask can reopen the source
IMAGE_PERCEPTION, PDF_PERCEPTION = "perc_v1", "perc_v2"
PERCEPTION_MAX_NEW_TOKENS = 2048  # one model serves perception and crop; crop replies are short JSON
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
PDF_EXTS = {".pdf"}
_QID = itertools.count(1)
_LOCK = threading.Lock()
_CLIENT: OpenRouterClient | None = None
_B1_INDEX: dict | None = None
_GPU_LOCK = threading.Lock()
_QWEN = None  # generate(image, prompt), loaded once under _GPU_LOCK


# --------------------------------------------------------------------------- settings
def _settings() -> dict:
    path = Path(os.environ.get("VVQA_B3_CONFIG") or DEFAULT_CONFIG)
    try:
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise BackendError("config_invalid", f"Không đọc được cấu hình B3 {path.name}: {exc}") from exc
    if not isinstance(settings, dict) or settings.get("system") != "B3":
        raise BackendError("config_invalid", f"{path.name} không phải cấu hình B3.")
    return settings


def _versions() -> list[str]:
    raw = os.environ.get("VVQA_EVIDENCE")
    if raw:
        return [v.strip() for v in raw.split(",") if v.strip()]
    first = _settings().get("evidence", "perc_v1")
    return [first] + [v for v in ("perc_v2",) if v != first]


def _client() -> OpenRouterClient:
    global _CLIENT
    with _LOCK:
        if _CLIENT is None:
            model = _settings()["model"]
            try:
                key = load_env()
            except MissingKeyError as exc:
                raise BackendError("no_api_key", "Thiếu OPENROUTER_API_KEY (biến môi trường hoặc .env).") from exc
            budget = Budget(float(os.environ.get("VVQA_BUDGET_USD", "2.0")))
            _CLIENT = OpenRouterClient(key, model=model["id"], temperature=model.get("temperature", 0.0),
                                       max_tokens=model.get("max_tokens", 8192), budget=budget)
        return _CLIENT


# --------------------------------------------------------------------------- evidence and pages
def _has_evidence(image_id: str, version: str) -> bool:
    return (Path(EVIDENCE_DIR) / version / f"{image_id}.json").is_file()


def _version_for(image_ids: list[str]) -> str | None:
    """The first evidence version that holds every page; None when no single version does."""
    return next((v for v in _versions() if all(_has_evidence(i, v) for i in image_ids)), None)


def get_evidence(image_ids: list[str]) -> dict[str, dict]:
    """image_id -> evidence, each from the first version that has it."""
    out = {}
    for iid in image_ids:
        version = next((v for v in _versions() if _has_evidence(iid, v)), None)
        if version is None:
            raise BackendError("evidence_missing",
                               f"Chưa có evidence cho '{iid}' (perception cần GPU, hãy chạy trên Kaggle rồi chép vào "
                               f"cache/evidence/{_versions()[0]}/).")
        try:
            out.update(load_evidence([iid], version, Path(EVIDENCE_DIR)))
        except EvidenceError as exc:
            raise BackendError("evidence_invalid", f"Evidence của '{iid}' bị hỏng: {exc}") from exc
    return out


def _download(url: str) -> Path:
    name = unquote(PurePosixPath(urlsplit(url).path).name)
    path = IMAGE_CACHE / name
    if path.is_file():
        return path
    try:
        resp = httpx.get(url, follow_redirects=True, timeout=60.0)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise BackendError("image_unavailable", f"Không tải được ảnh {name}: {exc}") from exc
    IMAGE_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(resp.content)
    tmp.replace(path)
    return path


def _render_pdf_page(pdf: Path, page: int, dpi: int, image_id: str) -> Path:
    out = PAGE_DIR / f"{image_id}.png"
    if not out.is_file():
        PAGE_DIR.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(pdf) as doc:
            doc[page].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False).save(out)
    return out


def _page_from_evidence(ev: dict) -> dict:
    """Page dict for an evidence record, with a local image whose size matches the evidence bboxes."""
    src = ev["source"]
    if src["type"] == "pdf":
        pdf = ROOT / src["path"]
        if not pdf.is_file():
            raise BackendError("cache_missing", f"Thiếu file PDF {src['path']}.")
        path = _render_pdf_page(pdf, src["page"], src.get("dpi") or DEFAULT_PDF_DPI, ev["image_id"])
        doc_id = ev["image_id"].rsplit("_p", 1)[0]
        return _page(ev["image_id"], path, ev["width"], ev["height"], src["page"], doc_id)
    if urlsplit(src["path"]).scheme in {"http", "https"}:
        path = _download(src["path"])
    else:
        path = ROOT / src["path"]
        if not path.is_file():
            raise BackendError("cache_missing", f"Thiếu ảnh {src['path']}.")
    return _page(ev["image_id"], path, ev["width"], ev["height"], None, None)


def _page(image_id: str, path: Path | str, width: int, height: int, page: int | None, doc_id: str | None) -> dict:
    return {"image_id": image_id, "image_path": str(path), "width": width, "height": height,
            "page": page, "doc_id": doc_id}


def _name(stem: str) -> str:
    """A file stem made safe for SPEC 3.6 IDs: letters, digits, hyphens."""
    return re.sub(r"[^A-Za-z0-9]+", "-", stem).strip("-").lower() or "file"


def _any_evidence(image_id: str) -> bool:
    return any(_has_evidence(image_id, v) for v in _versions())


def _upload_image_id(stem: str, digest: str) -> str:
    """``1018.jpg`` -> ``vig_1018`` when that dataset image has cached evidence, else ``demo_<name>-<hash8>``.

    The content hash keeps two different files with the same name from sharing evidence."""
    try:
        vig = dataset_image_id(f"{stem}.jpg")
    except ValueError:
        vig = None
    if vig and _any_evidence(vig):
        return vig
    return demo_image_id(f"{_name(stem)}-{digest}")


def _doc_id(stem: str, digest: str) -> str:
    """``invoice-digital.pdf`` keeps its name when its pages already have evidence (the T-018 demo PDFs)."""
    name = _name(stem)
    return name if _any_evidence(f"{name}_p000") else f"{name}-{digest}"


def _source_path(path: Path) -> str:
    """Evidence ``source.path``: repo-relative when possible, as the crop tool resolves it."""
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def ingest_files(paths: list[str]) -> list[dict]:
    """Image -> 1 page; PDF -> 1 page per PDF page (image_id ``<doc>_pNNN``, SPEC 3.6). No perception."""
    pages: list[dict] = []
    for raw in paths:
        p = Path(raw)
        ext = p.suffix.lower()
        if ext not in IMAGE_EXTS | PDF_EXTS:
            raise BackendError("unsupported_file", f"Định dạng '{ext or p.name}' không hỗ trợ (chỉ png, jpg, pdf).")
        try:
            digest = hashlib.sha256(p.read_bytes()).hexdigest()[:8]
        except OSError as exc:
            raise BackendError("corrupt_file", f"Không đọc được '{p.name}': {exc}") from exc
        if ext in PDF_EXTS:
            doc_id = _doc_id(p.stem, digest)
            PAGE_DIR.mkdir(parents=True, exist_ok=True)
            try:
                for pg in load_pdf(p, doc_id=doc_id):
                    with pg.image as im:
                        out = PAGE_DIR / f"{pg.image_id}.png"
                        im.save(out)
                        pages.append({**_page(pg.image_id, out, im.width, im.height, pg.source["page"], doc_id),
                                      "source_pdf": str(p)})
            except Exception as exc:  # unreadable or encrypted PDF
                raise BackendError("corrupt_file", f"Không đọc được '{p.name}': {exc}") from exc
            continue
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                w, h = im.size
        except Exception as exc:  # unreadable image
            raise BackendError("corrupt_file", f"Không đọc được '{p.name}': {exc}") from exc
        pages.append(_page(_upload_image_id(p.stem, digest), p, w, h, None, None))
    return pages


# --------------------------------------------------------------------------- GPU: one Qwen3-VL for crop and perception
def gpu_enabled() -> bool:
    return bool(os.environ.get("VVQA_CROP_MODEL_DIR"))


def _qwen():
    """The shared generator. Call with _GPU_LOCK held."""
    global _QWEN
    if _QWEN is None:
        model_dir = Path(os.environ.get("VVQA_CROP_MODEL_DIR", ""))
        if not (model_dir / "config.json").is_file():
            raise BackendError("gpu_unavailable", f"VVQA_CROP_MODEL_DIR={model_dir} không phải thư mục checkpoint (thiếu config.json).")
        args = Namespace(model_dir=model_dir, gpu=int(os.environ.get("VVQA_GPU", "0")),
                         max_new_tokens=PERCEPTION_MAX_NEW_TOKENS, revision=_settings().get("crop_model_revision"))
        try:
            _QWEN = _load_generator(args)
        except (RuntimeError, OSError, ImportError, ValueError) as exc:
            raise BackendError("gpu_unavailable", f"Không nạp được Qwen3-VL trên GPU: {exc}") from exc
    return _QWEN


def gpu_generate(image, prompt: str) -> str:
    """generate(image, prompt) for crop_and_ask and perception; one call on the GPU at a time."""
    with _GPU_LOCK:
        generate = _qwen()
        try:
            return generate(image, prompt)
        except RuntimeError as exc:
            if "cuda out of memory" in str(exc).casefold():
                raise RuntimeError(f"CUDA out of memory: {exc}") from exc
            raise


def perceive_pages(pages: list[dict]) -> dict[str, dict]:
    """Run perception for pages without cached evidence and return their new evidence.

    Images use ``perc_v1`` (course runs, D-14); PDFs use ``perc_v2`` with the text layer (T-018)."""
    if not gpu_enabled():
        raise BackendError("gpu_unavailable", "Perception cần GPU: đặt VVQA_CROP_MODEL_DIR tới checkpoint Qwen3-VL-4B.")
    missing = [p for p in pages if not _any_evidence(p["image_id"])]
    pdfs: dict[str, str] = {}
    try:
        for p in missing:
            if p.get("source_pdf"):
                pdfs.setdefault(p["source_pdf"], p["doc_id"])
                continue
            path = Path(p["image_path"])
            perceive(image_id=p["image_id"], source_path=_source_path(path),
                     load_image=lambda path=path: Image.open(path).convert("RGB"), generate=gpu_generate,
                     cache_root=Path(EVIDENCE_DIR), split_failed_views=True, prompt_version=IMAGE_PERCEPTION)
        for pdf, doc_id in pdfs.items():
            for _record in perceive_pdf(Path(pdf), generate=gpu_generate, cache_root=Path(EVIDENCE_DIR),
                                        doc_id=doc_id, prompt_version=PDF_PERCEPTION):
                pass
    except BackendError:
        raise
    except Exception as exc:  # parse failures after retries, OOM, unreadable source
        raise BackendError("perception_failed", f"Perception lỗi: {type(exc).__name__}: {exc}") from exc
    return get_evidence([p["image_id"] for p in missing]) if missing else {}


# --------------------------------------------------------------------------- B3
def _answer_b3(question: str, ids: list[str]) -> tuple[dict, dict]:
    version = _version_for(ids)
    if version is None:
        missing = [i for i in ids if not any(_has_evidence(i, v) for v in _versions())]
        if missing:
            raise BackendError("evidence_missing", f"Chưa có evidence cho {', '.join(missing)}.")
        raise BackendError("evidence_mixed",
                           "Các trang có evidence ở các phiên bản perception khác nhau; một câu hỏi chỉ dùng một phiên bản.")
    s = _settings()
    prompts = s["prompts"]
    crop = {}
    if gpu_enabled():
        for ev in get_evidence(ids).values():  # the crop tool reads dataset images from IMAGE_CACHE
            if ev["source"]["type"] == "image" and urlsplit(ev["source"]["path"]).scheme in {"http", "https"}:
                _download(ev["source"]["path"])
        crop = {"crop_generate": gpu_generate, "crop_image_dir": Path(IMAGE_CACHE),
                "crop_recovery": bool(s.get("crop_recovery", False))}
    q = {"qid": f"demo_q{next(_QID):02d}", "question": nfc(question), "gold": [], "image_ids": ids}
    try:
        rec, trace = run_question(
            q, _client(), prompts["reason"], version, plan_prompt=prompts.get("plan", "plan_v1"),
            temperature=s["model"].get("temperature", 0.0), max_rounds=s.get("max_rounds", 3),
            finalize=prompts.get("finalize"), finalize_max_tokens=s.get("finalize_max_tokens"),
            evidence_selection=s.get("evidence_selection"), **crop,
        )
    except BudgetExceeded as exc:
        raise BackendError("budget", f"Đã chạm giới hạn chi phí OpenRouter (VVQA_BUDGET_USD). {exc}") from exc
    if s.get("answer_formatter") != "t020":
        rec["pred"] = rec["pred_raw"]
    rec["system"] = "B3"
    rec["abstained"] = bool(rec["abstained"] or rec["pred"] == ABSTAIN)
    if rec["error"] and rec["error"].startswith("HTTP None"):
        raise BackendError("timeout", f"OpenRouter không phản hồi: {rec['error']}")
    return rec, trace


# --------------------------------------------------------------------------- B1 (saved E-01 only)
def _question_key(text: str) -> str:
    return " ".join(nfc(text).casefold().split())


def _b1_index() -> dict:
    """(image_id, question key) -> (record, trace) from every saved E-01 result file."""
    global _B1_INDEX
    with _LOCK:
        if _B1_INDEX is not None:
            return _B1_INDEX
        index = {}
        for path in sorted(Path(B1_RESULTS_DIR).glob("*.jsonl")):
            if path.name.endswith(".traces.jsonl"):
                continue
            traces_path = path.with_name(path.name.replace(".jsonl", ".traces.jsonl"))
            if not traces_path.is_file():
                continue
            traces = {}
            for line in traces_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    t = json.loads(line)
                    traces[t["qid"]] = t
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                iid = _b1_image_id(traces.get(r["qid"]))
                if iid:
                    index[(iid, _question_key(r["question"]))] = (r, traces[r["qid"]])
        _B1_INDEX = index
        return index


def _b1_image_id(trace: dict | None) -> str | None:
    for call in (trace or {}).get("calls", []):
        for msg in call.get("messages", []):
            content = msg.get("content")
            for part in content if isinstance(content, list) else []:
                if isinstance(part, dict) and part.get("type") == "image" and part.get("url"):
                    return dataset_image_id(unquote(PurePosixPath(urlsplit(part["url"]).path).name))
    return None


def _answer_b1(question: str, ids: list[str]) -> tuple[dict, dict]:
    hit = _b1_index().get((ids[0], _question_key(question))) if len(ids) == 1 else None
    if hit is None:
        raise BackendError("b1_unavailable",
                           "B1 (Qwen3-VL-4B) cần GPU; máy này không có GPU và câu hỏi này không có kết quả B1 lưu sẵn "
                           "(results/E-01).")
    r, trace = hit
    error = r.get("error")
    rec = {"qid": r["qid"], "system": "B1", "question": r["question"], "gold": r.get("gold", []), "image_ids": ids,
           "plan": {}, "plan_error": None, "pred_raw": r["pred"], "pred": r["pred"], "cited_regions": [],
           "dropped_citations": [], "tool_calls": [], "n_rounds": 0,
           "abstained": bool(r.get("abstained") or r["pred"] == ABSTAIN),
           "error": error if error is None or isinstance(error, str) else json.dumps(error, ensure_ascii=False),
           "usage": {"total": {"latency_s": r.get("latency_s", 0.0), "tokens_in": r.get("tokens_in", 0),
                               "tokens_out": r.get("tokens_out", 0), "cost_usd": r.get("cost_usd", 0.0)}},
           "latency_s": r.get("latency_s", 0.0)}
    return rec, trace


def answer(question: str, pages: list[dict], system: str = "B3") -> tuple[dict, dict]:
    """(record, traces). Business errors go in record["error"]; infrastructure errors raise BackendError."""
    ids = [p["image_id"] for p in pages]
    if not ids:
        raise BackendError("no_pages", "Chưa có ảnh/PDF.")
    if system == "B1":
        return _answer_b1(question, ids)
    if system != "B3":
        raise BackendError("unknown_system", f"Hệ thống '{system}' không có trong demo.")
    return _answer_b3(question, ids)


# --------------------------------------------------------------------------- cached demo examples (T-043)
def _example_path(example_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", example_id or ""):
        raise BackendError("cache_missing", f"Không có ví dụ '{example_id}'.")
    return Path(EXAMPLES_DIR) / f"{example_id}.json"


def _read_example(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise BackendError("cache_missing", f"Không có ví dụ '{path.stem}'.") from None
    except (OSError, ValueError) as exc:
        raise BackendError("cache_missing", f"File cache của ví dụ '{path.stem}' bị hỏng: {exc}") from exc
    missing = [k for k in ("example_id", "title", "question", "image_ids", "results") if k not in data]
    if missing:
        raise BackendError("cache_missing", f"File cache của ví dụ '{path.stem}' thiếu {', '.join(missing)}.")
    return data


def list_examples() -> list[dict]:
    """[{"example_id", "title", "question", "image_ids", "kind", "systems"}]; unreadable files are skipped."""
    root = Path(EXAMPLES_DIR)
    if not root.exists():
        return []
    try:
        files = sorted(root.glob("*.json"))
    except OSError as exc:
        raise BackendError("examples_unavailable", f"Không đọc được {root}: {exc}") from exc
    out = []
    for path in files:
        try:
            d = _read_example(path)
        except BackendError:
            continue
        out.append({"example_id": d["example_id"], "title": d["title"], "question": d["question"],
                    "image_ids": d["image_ids"], "kind": d.get("kind", "image"),
                    "systems": [k for k, v in d["results"].items() if v]})
    return out


def load_example(example_id: str) -> dict:
    """Pages + evidence + cached results from disk; no API call."""
    d = _read_example(_example_path(example_id))
    try:
        evidence = get_evidence(d["image_ids"])
    except BackendError as exc:
        raise BackendError("cache_missing", f"Ví dụ '{example_id}': {exc.message}") from exc
    pages = [_page_from_evidence(evidence[i]) for i in d["image_ids"]]
    results = {s: (None if v is None else (v["record"], v["trace"])) for s, v in d["results"].items()}
    results.setdefault("B3", None)
    results.setdefault("B1", None)
    example = {"example_id": d["example_id"], "title": d["title"], "question": d["question"],
               "image_ids": d["image_ids"], "kind": d.get("kind", "image"),
               "systems": [k for k, v in results.items() if v]}
    return {"example": example, "pages": pages, "evidence": evidence, "results": results}


def save_example(example_id: str, title: str, question: str, image_ids: list[str],
                 results: dict[str, tuple[dict, dict] | None], kind: str = "image") -> Path:
    """Write ``data/demo/examples/<example_id>.json`` from (record, trace) pairs, e.g. those ``answer`` returned."""
    path = _example_path(example_id)
    data = {"example_id": example_id, "title": title, "question": question, "image_ids": image_ids, "kind": kind,
            "results": {s: (None if v is None else {"record": v[0], "trace": v[1]}) for s, v in results.items()}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path
