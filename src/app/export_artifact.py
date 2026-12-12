"""Export the cached demo examples to the static files of the artifact page (``artifact/``).

    py -3.13 -m src.app.export_artifact

Writes ``artifact/public/examples.json`` (one array, one example per line) and
``artifact/public/images/<image_id>.jpg`` (longest side 1400 px). Vite copies ``public/`` into the build as is. Bounding boxes stay in the evidence's own pixel space; the page scales them.
Reads only ``data/demo/examples`` and the evidence cache. No API call.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from src.app import backend as be

OUT = be.ROOT / "artifact" / "public"
MAX_SIDE = 1400


def record_json(rec: dict | None) -> dict | None:
    """The record fields the page reads (B3 or B1)."""
    if rec is None:
        return None
    total = (rec.get("usage") or {}).get("total", {})
    return {"system": rec["system"], "pred": rec["pred"], "abstained": rec["abstained"], "error": rec["error"],
            "plan": rec["plan"], "cited_regions": rec["cited_regions"], "tool_calls": rec["tool_calls"],
            "n_rounds": rec["n_rounds"], "latency_s": rec["latency_s"],
            "tokens_in": total.get("tokens_in", 0), "tokens_out": total.get("tokens_out", 0),
            "cost_usd": total.get("cost_usd", 0.0)}


def page_json(page: dict, ev: dict | None, image: str) -> dict:
    """One page as the page reads it. ``ev`` None means no cached evidence (B3 cannot answer on it)."""
    return {"image_id": page["image_id"], "image": image,
            "width": ev["width"] if ev else page["width"], "height": ev["height"] if ev else page["height"],
            "page": page["page"], "evidence": ev is not None, "summary": ev["summary"] if ev else "",
            "perception": ev["prompt_version"] if ev else None,
            "regions": [{"id": r["region_id"], "kind": r["kind"], "bbox": r["bbox"], "text": r["text"]}
                        for r in ev["regions"]] if ev else []}


def _image(page: dict) -> str:
    name = f"images/{page['image_id']}.jpg"
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(page["image_path"]) as im:
        im = im.convert("RGB")
        scale = min(1.0, MAX_SIDE / max(im.size))
        if scale < 1.0:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        im.save(path, quality=82, optimize=True)
    return name


def main() -> int:
    rows = []
    for item in be.list_examples():
        out = be.load_example(item["example_id"])
        pages = []
        for page in out["pages"]:
            pages.append(page_json(page, out["evidence"][page["image_id"]], _image(page)))
        rows.append({"id": item["example_id"], "title": item["title"], "kind": item["kind"],
                     "question": out["example"]["question"], "pages": pages,
                     "B3": record_json((out["results"]["B3"] or (None,))[0]),
                     "B1": record_json((out["results"]["B1"] or (None,))[0])})
    OUT.mkdir(parents=True, exist_ok=True)
    body = ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows)
    (OUT / "examples.json").write_text(f"[\n{body}\n]\n", encoding="utf-8")
    print(f"{len(rows)} examples, {sum(len(r['pages']) for r in rows)} images -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
