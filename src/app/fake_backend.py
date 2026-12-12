"""Fake backend for the demo UI harness (T-041/T-042/T-043).

Same signatures as the future ``src/app/backend.py`` facade. The UI only calls
these functions, so swapping fake -> real is a change in ``app.select_backend``.

Env knobs (read at call time):
  FAKE_LATENCY_S   seconds of fake latency (default 1.5; B1 = 0.5x; load_example = 0)
  FAKE_FAIL        "list_examples" makes list_examples raise
  FAKE_EXAMPLES    "0" makes list_examples return []

Error triggers (strings in the input):
  question: [err:timeout]  [err:plan]  [abstain]  [err:b1] (only when system == "B1")
  file name: *broken* -> corrupt_file, other extension -> unsupported_file,
             *nocache* -> get_evidence raises evidence_missing
  example id: demo_broken -> load_example raises cache_missing
"""
from __future__ import annotations

import itertools
import os
import re
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

from src.app.errors import BackendError

LABEL = "backend giả"
ABSTAIN = "<ABSTAIN>"
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
PDF_EXTS = {".pdf"}
_OUT_DIR = Path(tempfile.gettempdir()) / "vvqa_fake_ui"
_QID = itertools.count(1)


# --------------------------------------------------------------------------- helpers
def _latency(factor: float = 1.0) -> float:
    try:
        return float(os.environ.get("FAKE_LATENCY_S", "1.5")) * factor
    except ValueError:
        return 1.5 * factor


def _sleep(factor: float = 1.0) -> None:
    delay = _latency(factor)
    if delay > 0:
        time.sleep(delay)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower()) or "file"


def _draw_page(image_id: str, width: int, height: int, regions: list[dict]) -> str:
    """Draw a placeholder page with the region boxes; return its path."""
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = _OUT_DIR / f"{image_id}.png"
    if not path.exists():
        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), f"[fake page] {image_id}", fill="black")
        for r in regions:
            draw.rectangle(r["bbox"], outline="gray", width=2)
            draw.text((r["bbox"][0] + 6, r["bbox"][1] + 6), r["text"].split("\n")[0][:40], fill="black")
        img.save(path)
    return str(path)


def _page(image_id: str, path: str, width: int, height: int, page: int | None, doc_id: str | None) -> dict:
    return {"image_id": image_id, "image_path": path, "width": width, "height": height,
            "page": page, "doc_id": doc_id}


def _regions_for(image_id: str, width: int, height: int, texts: list[tuple[str, str, str]]) -> list[dict]:
    """texts: (kind, relative-y band 'a-b', text). Boxes span the page width."""
    out = []
    for n, (kind, band, text) in enumerate(texts, start=1):
        a, b = (float(v) for v in band.split("-"))
        out.append({"region_id": f"{image_id}_r{n:02d}", "kind": kind,
                    "bbox": [int(width * 0.08), int(height * a), int(width * 0.92), int(height * b)],
                    "text": text, "origin": "vlm"})
    return out


def _evidence(page: dict, summary: str, texts: list[tuple[str, str, str]]) -> dict:
    is_pdf = page["doc_id"] is not None
    return {
        "image_id": page["image_id"],
        "source": {"type": "pdf" if is_pdf else "image", "path": page["image_path"],
                   "page": page["page"], "dpi": 200 if is_pdf else None},
        "width": page["width"], "height": page["height"], "summary": summary,
        "regions": _regions_for(page["image_id"], page["width"], page["height"], texts),
        "model": "fake/Qwen3-VL-4B", "prompt_version": "perc_v1",
    }


# --------------------------------------------------------------------------- example catalogue
def _example_defs() -> dict[str, dict]:
    return {
        "demo_dengue": {
            "title": "Biểu đồ sốt xuất huyết (ảnh, câu số)", "kind": "image",
            "question": "Tổng số ca của Hà Nội và TP.HCM là bao nhiêu?",
            "pages": [("demo_dengue", 800, 1000, None, None)],
        },
        "demo_invoice": {
            "title": "Hoá đơn 2 trang (PDF)", "kind": "pdf",
            "question": "Tổng tiền thanh toán trên hoá đơn là bao nhiêu?",
            "pages": [("invoice01_p000", 800, 1100, 0, "invoice01"), ("invoice01_p001", 800, 1100, 1, "invoice01")],
        },
        "demo_multi": {
            "title": "Hai ảnh liên quan (nhiều ảnh)", "kind": "multi",
            "question": "Tỉnh nào có số ca cao hơn giữa hai ảnh?",
            "pages": [("demo_multi_a", 800, 900, None, None), ("demo_multi_b", 800, 900, None, None)],
        },
        "demo_broken": {
            "title": "Ví dụ hỏng (để thử lỗi cache)", "kind": "image",
            "question": "—", "pages": [],
        },
    }


_EVIDENCE_TEXTS: dict[str, tuple[str, list[tuple[str, str, str]]]] = {
    "demo_dengue": ("Số ca sốt xuất huyết năm 2023 theo tỉnh", [
        ("title", "0.03-0.10", "Số ca sốt xuất huyết năm 2023"),
        ("table", "0.15-0.45", "Tỉnh | Số ca\nHà Nội | 1.234\nTP.HCM | 2.567"),
        ("chart", "0.50-0.90", "Biểu đồ cột theo tháng"),
    ]),
    "invoice01_p000": ("Hoá đơn bán hàng trang 1", [
        ("title", "0.03-0.10", "HOÁ ĐƠN BÁN HÀNG"),
        ("table", "0.20-0.70", "Mặt hàng | Thành tiền\nGạo | 500.000\nDầu ăn | 750.000"),
    ]),
    "invoice01_p001": ("Hoá đơn bán hàng trang 2", [
        ("text", "0.10-0.20", "Thuế VAT: 0"),
        ("text", "0.25-0.35", "Tổng cộng: 1.250.000 VND"),
    ]),
    "demo_multi_a": ("Ảnh A: số ca theo tỉnh", [
        ("table", "0.10-0.50", "Tỉnh | Số ca\nĐà Nẵng | 410"),
    ]),
    "demo_multi_b": ("Ảnh B: số ca theo tỉnh", [
        ("table", "0.10-0.50", "Tỉnh | Số ca\nCần Thơ | 530"),
    ]),
}


def _example_pages(example_id: str) -> list[dict]:
    pages = []
    for image_id, w, h, page_no, doc_id in _example_defs()[example_id]["pages"]:
        summary, texts = _EVIDENCE_TEXTS[image_id]
        regions = _regions_for(image_id, w, h, texts)
        pages.append(_page(image_id, _draw_page(image_id, w, h, regions), w, h, page_no, doc_id))
    return pages


def _example_evidence(pages: list[dict]) -> dict[str, dict]:
    out = {}
    for p in pages:
        summary, texts = _EVIDENCE_TEXTS[p["image_id"]]
        out[p["image_id"]] = _evidence(p, summary, texts)
    return out


# --------------------------------------------------------------------------- records
def _usage(latency: float, tokens_in: int, tokens_out: int, cost: float) -> dict:
    return {"total": {"latency_s": latency, "tokens_in": tokens_in, "tokens_out": tokens_out, "cost_usd": cost}}


def _record(system: str, question: str, image_ids: list[str], **fields) -> dict:
    qid = f"demo_q{next(_QID):02d}"
    rec = {"qid": qid, "system": system, "question": question, "gold": [], "image_ids": image_ids,
           "plan": {}, "plan_error": None, "pred_raw": None, "pred": None, "cited_regions": [],
           "dropped_citations": [], "tool_calls": [], "n_rounds": 0, "abstained": False, "error": None,
           "usage": _usage(0.0, 0, 0, 0.0), "latency_s": 0.0}
    rec.update(fields)
    return rec


def _traces(record: dict) -> dict:
    messages = [{"role": "user", "content": record["question"]}]
    for call in record["tool_calls"]:
        messages.append({"role": "assistant", "tool_calls": [{"name": call["tool"], "arguments": call["args"]}]})
        messages.append({"role": "tool", "content": call["result"]})
    messages.append({"role": "assistant", "content": record["pred_raw"]})
    return {"qid": record["qid"], "calls": [{"stage": "reason" if record["plan"] else "answer", "messages": messages}]}


def _b3_numeric(question: str, page: dict, evidence_ids: list[str]) -> dict:
    """Fake B3 answer for a numeric question: crop_and_ask + calculate on the first page."""
    iid = page["image_id"]
    table = f"{iid}_r02"
    crop_bbox = [int(page["width"] * 0.08), int(page["height"] * 0.35), int(page["width"] * 0.92), int(page["height"] * 0.45)]
    plan = {"type": "numeric_aggregation", "images_needed": [iid], "targets": ["số ca", "Hà Nội", "TP.HCM"],
            "operations": ["lookup", "lookup", "sum"], "answer_type": "number", "unit": "ca", "answerable": True}
    tool_calls = [
        {"tool": "crop_and_ask", "args": {"image_id": iid, "bbox": crop_bbox, "question": "Số ca của TP.HCM là bao nhiêu?"},
         "result": {"region_id": f"{iid}_c01", "kind": "table", "bbox": crop_bbox, "text": "TP.HCM | 2.567", "origin": "crop"}},
        {"tool": "calculate", "args": {"expression": "1234 + 2567"}, "result": {"value": 3801}},
    ]
    return {"plan": plan, "pred_raw": "3801", "pred": "3.801", "cited_regions": [table, f"{iid}_c01"],
            "tool_calls": tool_calls, "n_rounds": 2, "usage": _usage(34.2, 5120, 860, 0.0061), "latency_s": 34.2}


def _b3_extractive(question: str, page: dict) -> dict:
    iid = page["image_id"]
    plan = {"type": "extractive", "images_needed": [iid], "targets": [question[:30]], "operations": ["lookup"],
            "answer_type": "text", "unit": "", "answerable": True}
    return {"plan": plan, "pred_raw": "Hà Nội", "pred": "Hà Nội", "cited_regions": [f"{iid}_r01"],
            "n_rounds": 1, "usage": _usage(12.8, 2300, 240, 0.0021), "latency_s": 12.8}


def _is_numeric(question: str) -> bool:
    q = question.lower()
    return any(w in q for w in ("tổng", "bao nhiêu", "chênh", "trung bình", "tính"))


# --------------------------------------------------------------------------- public API
def list_examples() -> list[dict]:
    """[{"example_id", "title", "question", "image_ids", "kind", "systems"}] — instant, no latency."""
    if os.environ.get("FAKE_FAIL") == "list_examples":
        raise BackendError("examples_unavailable", "Không đọc được danh sách ví dụ (data/demo thiếu hoặc hỏng).")
    if os.environ.get("FAKE_EXAMPLES") == "0":
        return []
    return [{"example_id": eid, "title": d["title"], "question": d["question"],
             "image_ids": [p[0] for p in d["pages"]], "kind": d["kind"], "systems": ["B1", "B3"]}
            for eid, d in _example_defs().items()]


def load_example(example_id: str) -> dict:
    """Pages + evidence + cached results, immediately (T-043: cached outputs load instantly)."""
    defs = _example_defs()
    if example_id == "demo_broken":
        raise BackendError("cache_missing", "Không tải được ví dụ: thiếu file cache output cho demo_broken.")
    if example_id not in defs:
        raise BackendError("cache_missing", f"Không có ví dụ '{example_id}'.")
    pages = _example_pages(example_id)
    evidence = _example_evidence(pages)
    question = defs[example_id]["question"]
    ids = [p["image_id"] for p in pages]
    if example_id == "demo_dengue":
        b3 = _b3_numeric(question, pages[0], ids)
        b1 = {"pred_raw": "3.700", "pred": "3.700", "usage": _usage(4.1, 1500, 20, 0.0), "latency_s": 4.1}
    elif example_id == "demo_invoice":
        b3 = _b3_extractive(question, pages[1])
        b3.update(pred_raw="1.250.000", pred="1.250.000", cited_regions=[f"{pages[1]['image_id']}_r02"],
                  plan={**b3["plan"], "type": "numeric_lookup", "answer_type": "number", "unit": "VND",
                        "images_needed": [pages[1]["image_id"]]})
        b1 = {"pred_raw": "1.250.000", "pred": "1.250.000", "usage": _usage(4.0, 1600, 20, 0.0), "latency_s": 4.0}
    else:  # demo_multi
        b3 = _b3_extractive(question, pages[1])
        b3.update(pred_raw="Cần Thơ", pred="Cần Thơ", cited_regions=[f"{pages[0]['image_id']}_r01", f"{pages[1]['image_id']}_r01"],
                  plan={**b3["plan"], "type": "comparison", "images_needed": ids, "operations": ["lookup", "lookup", "compare"]})
        b1 = {"pred_raw": "Đà Nẵng", "pred": "Đà Nẵng", "usage": _usage(4.2, 2500, 20, 0.0), "latency_s": 4.2}
    r3 = _record("B3", question, ids, **b3)
    r1 = _record("B1", question, ids, **b1)
    d = defs[example_id]
    example = {"example_id": example_id, "title": d["title"], "question": question, "image_ids": ids,
               "kind": d["kind"], "systems": ["B1", "B3"]}
    return {"example": example, "pages": pages, "evidence": evidence,
            "results": {"B3": (r3, _traces(r3)), "B1": (r1, _traces(r1))}}


def ingest_files(paths: list[str]) -> list[dict]:
    """Image -> 1 Page; PDF -> fake 2 Pages (image_id per SPEC 3.6)."""
    _sleep()
    pages: list[dict] = []
    for raw in paths:
        p = Path(raw)
        ext = p.suffix.lower()
        if ext not in IMAGE_EXTS | PDF_EXTS:
            raise BackendError("unsupported_file", f"Định dạng '{ext or p.name}' không hỗ trợ (chỉ png, jpg, pdf).")
        if "broken" in p.name.lower():
            raise BackendError("corrupt_file", f"Không đọc được '{p.name}' (file hỏng).")
        name = _slug(p.stem)
        if ext in PDF_EXTS:
            for n in range(2):
                iid = f"{name}_p{n:03d}"
                pages.append(_page(iid, _draw_page(iid, 800, 1100, []), 800, 1100, n, name))
        else:
            try:
                with Image.open(p) as im:
                    w, h = im.size
            except Exception as exc:  # unreadable image
                raise BackendError("corrupt_file", f"Không đọc được '{p.name}': {exc}") from exc
            pages.append(_page(f"demo_{name}", str(p), w, h, None, None))
    return pages


def get_evidence(image_ids: list[str]) -> dict[str, dict]:
    """image_id -> evidence (real: reads cache/evidence/<prompt_version>/)."""
    _sleep()
    out = {}
    for iid in image_ids:
        if "nocache" in iid:
            raise BackendError("evidence_missing", f"Chưa có evidence cho '{iid}' (chưa chạy perception).")
        if iid in _EVIDENCE_TEXTS:
            summary, texts = _EVIDENCE_TEXTS[iid]
            w, h = (800, 1100) if iid.startswith("invoice") else (800, 1000 if iid == "demo_dengue" else 900)
        else:
            summary, texts = "Ảnh tải lên (evidence giả)", [
                ("title", "0.03-0.10", "Tiêu đề"), ("table", "0.15-0.45", "Tỉnh | Số ca\nHà Nội | 1.234\nTP.HCM | 2.567")]
            w, h = 800, 1000
        page = _page(iid, f"fake/{iid}", w, h, None, None)
        out[iid] = _evidence(page, summary, texts)
    return out


def answer(question: str, pages: list[dict], system: str = "B3") -> tuple[dict, dict]:
    """(record, traces). Business errors go in record["error"]; infrastructure errors raise BackendError."""
    _sleep(0.5 if system == "B1" else 1.0)
    ids = [p["image_id"] for p in pages]
    if "[err:timeout]" in question:
        raise BackendError("timeout", f"{system} không phản hồi sau 60 giây (timeout).")
    if system == "B1":
        if "[err:b1]" in question:
            raise BackendError("b1_failed", "B1 (Qwen3-VL-4B) lỗi: CUDA out of memory.")
        abstain = "[abstain]" in question
        pred = ABSTAIN if abstain else ("3.700" if _is_numeric(question) else "Đà Nẵng")
        rec = _record("B1", question, ids, pred_raw=pred, pred=pred, abstained=abstain,
                      usage=_usage(4.1, 1500, 20, 0.0), latency_s=4.1)
        return rec, _traces(rec)
    if "[err:plan]" in question:
        rec = _record("B3", question, ids, plan=None, plan_error="schema validation failed after 2 retries",
                      error="plan failed: schema validation failed after 2 retries")
        return rec, {"qid": rec["qid"], "calls": []}
    if "[abstain]" in question:
        plan = {"type": "extractive", "images_needed": ids[:1], "targets": [], "operations": ["lookup"],
                "answer_type": "text", "unit": "", "answerable": False}
        rec = _record("B3", question, ids, plan=plan, pred_raw=ABSTAIN, pred=ABSTAIN, abstained=True,
                      usage=_usage(3.0, 800, 40, 0.0006), latency_s=3.0)
        return rec, {"qid": rec["qid"], "calls": [{"stage": "plan", "messages": [{"role": "user", "content": question}]}]}
    page = pages[0]
    fields = _b3_numeric(question, page, ids) if _is_numeric(question) else _b3_extractive(question, page)
    rec = _record("B3", question, ids, **fields)
    return rec, _traces(rec)
