"""Pure functions: backend records -> UI values. No gradio import, so tests need no UI.

Every function accepts None / error records / abstained records.
Region states used across the UI: "empty" | "loading" | "ok" | "error".
"""
from __future__ import annotations

ABSTAIN = "<ABSTAIN>"
STATES = ("empty", "loading", "ok", "error")


def empty_session() -> dict:
    return {"source": None, "pages": [], "evidence": {}, "question": "", "selected_page": 0,
            "results": {"B3": None, "B1": None}}


def status_md(state: str, message: str = "") -> str:
    labels = {"empty": "Trống", "loading": "Đang xử lý", "ok": "Xong", "error": "Lỗi"}
    if state not in labels:
        raise ValueError(f"unknown state {state!r}")
    return f"**{labels[state]}**" + (f" — {message}" if message else "")


def answer_md(record: dict | None) -> str:
    if record is None:
        return "Chưa có câu trả lời."
    if record.get("error"):
        return f"Không trả lời được: {record['error']}"
    if record.get("abstained") or record.get("pred") == ABSTAIN:
        return f"**{ABSTAIN}** — không đủ bằng chứng để trả lời."
    usage = (record.get("usage") or {}).get("total", {})
    meta = (f"{record.get('system', '')} · {record.get('n_rounds', 0)} vòng · "
            f"{record.get('latency_s', 0):.1f}s · ${usage.get('cost_usd', 0):.4f}")
    return f"**Trả lời:** {record.get('pred')}\n\n{meta}"


def record_state(record: dict | None) -> str:
    if record is None:
        return "empty"
    return "error" if record.get("error") else "ok"


def _crop_regions(record: dict | None) -> list[dict]:
    out = []
    for call in (record or {}).get("tool_calls", []):
        res = call.get("result") or {}
        if call.get("tool") == "crop_and_ask" and "region_id" in res:
            out.append(res)
    return out


def overlay(page: dict | None, evidence: dict, record: dict | None) -> tuple[str | None, list]:
    """(image_path, [((x0, y0, x1, y1), label)]) for cited regions and crops on this page."""
    if page is None:
        return None, []
    iid = page["image_id"]
    cited = set((record or {}).get("cited_regions") or [])
    boxes = []
    for r in (evidence.get(iid) or {}).get("regions", []):
        if r["region_id"] in cited:
            boxes.append((tuple(r["bbox"]), f"{r['region_id']} ({r['kind']})"))
    for r in _crop_regions(record):
        if r["region_id"] in cited and r["region_id"].startswith(f"{iid}_c"):
            boxes.append((tuple(r["bbox"]), f"{r['region_id']} (crop)"))
    return page["image_path"], boxes


def trace_plan(record: dict | None) -> dict:
    return dict(record["plan"]) if record and record.get("plan") else {}


def trace_evidence_rows(record: dict | None, evidence: dict) -> list[list]:
    """Rows [region_id, kind, text, cited] for the images the record used."""
    if record is None:
        return []
    cited = set(record.get("cited_regions") or [])
    rows = []
    for iid in record.get("image_ids", []):
        for r in (evidence.get(iid) or {}).get("regions", []):
            rows.append([r["region_id"], r["kind"], r["text"], "yes" if r["region_id"] in cited else ""])
    return rows


def trace_crop_rows(record: dict | None) -> list[list]:
    """Rows [region_id, bbox, question, text-or-error] for every crop_and_ask call, failed ones too."""
    rows = []
    for call in (record or {}).get("tool_calls", []):
        if call.get("tool") != "crop_and_ask":
            continue
        res, args = call.get("result") or {}, call.get("args") or {}
        rows.append([res.get("region_id", ""), str(args.get("bbox", "")), args.get("question", ""),
                     f"ERROR: {res['error']}" if "error" in res else res.get("text", "")])
    return rows


def trace_calc_md(record: dict | None) -> str:
    calls = [c for c in (record or {}).get("tool_calls", []) if c.get("tool") == "calculate"]
    if not calls:
        return "Không dùng bước này."
    lines = []
    for c in calls:
        res = c.get("result") or {}
        expr = (c.get("args") or {}).get("expression", "?")
        lines.append(f"- `{expr}` → ERROR: {res['error']}" if "error" in res else f"- `{expr}` = **{res.get('value')}**")
    return "\n".join(lines)


def trace_state(record: dict | None) -> str:
    return record_state(record)


def trace_message(record: dict | None) -> str:
    state = trace_state(record)
    if state == "empty":
        return status_md("empty", "Chưa có trace.")
    if state == "error":
        return status_md("error", record["error"])
    return status_md("ok", f"{len(record.get('tool_calls', []))} lần gọi tool, {record.get('n_rounds', 0)} vòng.")


def compare_md(rec_b1: dict | None, rec_b3: dict | None) -> str:
    if rec_b1 is None or rec_b3 is None or rec_b1.get("error") or rec_b3.get("error"):
        return ""
    same = (rec_b1.get("pred") or "").strip() == (rec_b3.get("pred") or "").strip()
    return "B1 và B3 **trùng** đáp án." if same else "B1 và B3 **khác** đáp án."
