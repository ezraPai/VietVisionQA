"""Build the cached demo examples (T-043): run B3 once per example, attach the saved B1 answer when one exists.

    py -3.13 -m src.app.build_examples [--budget 0.30] [--only demo_sum ...]

Writes ``data/demo/examples/<example_id>.json``. Needs OPENROUTER_API_KEY. Spends a few cents.
"""
from __future__ import annotations

import argparse
import os

from src.app import backend as be
from src.app.errors import BackendError

INVOICE_Q = "Tổng tiền thanh toán trên hoá đơn là bao nhiêu?"
# (example_id, title, kind, image_ids, question or ("e01", qid))
EXAMPLES = [
    ("demo_sum", "Tính tổng hai tỷ lệ (ảnh, calculate)", "image", ["vig_6996"], ("e01", "66173")),
    ("demo_count", "Đếm số nhà máy (ảnh)", "image", ["vig_402"], ("e01", "4209")),
    ("demo_compare", "So sánh hai mốc thời gian (ảnh)", "image", ["vig_20008"], ("e01", "163023")),
    ("demo_lookup", "Tra cứu thời kỳ dân số (ảnh)", "image", ["vig_8855"], ("e01", "82867")),
    ("demo_invoice_digital", "Hoá đơn PDF có text layer", "pdf", ["invoice-digital_p000"], INVOICE_Q),
    ("demo_invoice_scanned", "Hoá đơn PDF scan", "pdf", ["invoice-scanned_p000"], INVOICE_Q),
    ("demo_abstain", "Câu hỏi ngoài phạm vi (từ chối)", "image", ["vig_8855"], "Thủ đô của nước Pháp là thành phố nào?"),
]


def _question(spec) -> str:
    if isinstance(spec, str):
        return spec
    return next(r["question"] for (_, _), (r, _t) in be._b1_index().items() if r["qid"] == spec[1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", type=float, default=0.30)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    os.environ["VVQA_BUDGET_USD"] = str(args.budget)
    failed = 0
    for example_id, title, kind, ids, spec in EXAMPLES:
        if args.only and example_id not in args.only:
            continue
        question = _question(spec)
        try:
            b3 = be.answer(question, [{"image_id": i} for i in ids], "B3")
        except BackendError as exc:
            print(f"{example_id}: B3 FAILED {exc.code}: {exc.message}")
            failed += 1
            continue
        try:
            b1 = be.answer(question, [{"image_id": i} for i in ids], "B1")
        except BackendError:
            b1 = None  # no saved E-01 answer for this image/question
        be.save_example(example_id, title, question, ids, {"B3": b3, "B1": b1}, kind=kind)
        rec = b3[0]
        print(f"{example_id}: B3={rec['pred']!r} err={rec['error']} abst={rec['abstained']} "
              f"tools={[c['tool'] for c in rec['tool_calls']]} B1={b1[0]['pred'][:30]!r}" if b1 else
              f"{example_id}: B3={rec['pred']!r} err={rec['error']} abst={rec['abstained']} "
              f"tools={[c['tool'] for c in rec['tool_calls']]} B1=-")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
