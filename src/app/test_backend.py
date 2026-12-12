"""Tests for the real backend facade. No network, no GPU, no API key: OpenRouter is a scripted client.

Run: py -3.13 -m pytest src/app -q
"""
import functools
import json
import re
from pathlib import Path

import jsonschema
import pymupdf
import pytest
from PIL import Image

from src.agent import reason_run
from src.agent.llm import BudgetExceeded, CallResult
from src.agent.reasoner import load_evidence
from src.app import backend as be
from src.app.errors import BackendError

SCHEMAS = Path(__file__).resolve().parents[2] / "schemas"
# Every key the artifact exporter (export_artifact.py) reads from a record.
UI_RECORD_KEYS = {"qid", "system", "question", "image_ids", "plan", "pred", "cited_regions", "tool_calls",
                  "n_rounds", "abstained", "error", "usage", "latency_s"}


def _evidence(image_id, *, source=None, width=800, height=1000):
    return {"image_id": image_id,
            "source": source or {"type": "image", "path": f"data/raw/images/{image_id}.png", "page": None, "dpi": None},
            "width": width, "height": height, "summary": "Số ca theo tỉnh",
            "regions": [{"region_id": f"{image_id}_r01", "kind": "table", "bbox": [10, 10, 400, 300],
                         "text": "Hà Nội | 1.234\nTP.HCM | 2.567", "origin": "vlm"}],
            "model": "Qwen/Qwen3-VL-4B-Instruct", "prompt_version": "perc_v1"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Evidence cache, examples dir, E-01 dir and page dir all under tmp_path."""
    ev_dir, ex_dir, b1_dir = tmp_path / "evidence", tmp_path / "examples", tmp_path / "E-01"
    for d in (ev_dir / "perc_v1", ev_dir / "perc_v2", b1_dir):
        d.mkdir(parents=True)
    monkeypatch.setattr(be, "EVIDENCE_DIR", ev_dir)
    monkeypatch.setattr(be, "EXAMPLES_DIR", ex_dir)
    monkeypatch.setattr(be, "B1_RESULTS_DIR", b1_dir)
    monkeypatch.setattr(be, "PAGE_DIR", tmp_path / "pages")
    monkeypatch.setattr(be, "ROOT", tmp_path)
    monkeypatch.setattr(be, "_B1_INDEX", None)
    monkeypatch.setattr(reason_run, "load_evidence", functools.partial(_load_from, ev_dir))
    monkeypatch.delenv("VVQA_EVIDENCE", raising=False)
    monkeypatch.delenv("VVQA_B3_CONFIG", raising=False)
    return tmp_path


def _load_from(ev_dir, ids, version):
    return load_evidence(ids, version, ev_dir)


def _put(root, version, ev):
    (root / "evidence" / version / f"{ev['image_id']}.json").write_text(json.dumps(ev, ensure_ascii=False), "utf-8")


def _image(path, size=(800, 1000)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "white").save(path)
    return path


class ScriptedClient:
    """Stands in for OpenRouterClient: replies in order; the planner call is the one with response_format."""

    max_tokens = 8192

    def __init__(self, plan, final, tool_calls=None):
        self.plan, self.final, self.tool_calls = plan, final, list(tool_calls or [])
        self.calls = []

    def chat(self, messages, **kw):
        self.calls.append(kw)
        if "response_format" in kw:
            return CallResult(200, message={"content": json.dumps(self.plan)}, finish_reason="stop",
                              tokens_in=100, tokens_out=50, cost_usd=0.001, latency_s=1.0)
        if self.tool_calls:
            tc = self.tool_calls.pop(0)
            return CallResult(200, message={"content": "", "tool_calls": [tc]}, finish_reason="tool_calls",
                              tokens_in=200, tokens_out=20, cost_usd=0.002, latency_s=2.0)
        return CallResult(200, message={"content": self.final}, finish_reason="stop",
                          tokens_in=300, tokens_out=30, cost_usd=0.003, latency_s=3.0)


def _plan(ids, **kw):
    return {"type": "numeric_aggregation", "images_needed": ids, "targets": ["Hà Nội", "TP.HCM"],
            "operations": ["lookup", "lookup", "sum"], "answer_type": "number", "unit": None, "answerable": True, **kw}


def _calc_call(expr):
    return {"id": "c1", "type": "function", "function": {"name": "calculate", "arguments": json.dumps({"expression": expr})}}


def _crop_call(iid):
    args = {"image_id": iid, "bbox": [0, 0, 100, 100], "question": "Số ca?"}
    return {"id": "c2", "type": "function", "function": {"name": "crop_and_ask", "arguments": json.dumps(args)}}


# ------------------------------------------------------------------ evidence and ingest
def test_get_evidence_prefers_first_version_and_falls_back(env):
    _put(env, "perc_v1", _evidence("vig_1"))
    _put(env, "perc_v2", {**_evidence("vig_1"), "summary": "v2"})
    _put(env, "perc_v2", _evidence("inv-a_p000"))
    ev = be.get_evidence(["vig_1", "inv-a_p000"])
    assert ev["vig_1"]["summary"] == "Số ca theo tỉnh" and "inv-a_p000" in ev
    with pytest.raises(BackendError) as e:
        be.get_evidence(["vig_404"])
    assert e.value.code == "evidence_missing"


def test_get_evidence_invalid_file(env):
    _put(env, "perc_v1", {"image_id": "vig_1"})
    with pytest.raises(BackendError) as e:
        be.get_evidence(["vig_1"])
    assert e.value.code == "evidence_invalid"


def test_ingest_image_maps_dataset_name_to_cached_evidence(env, tmp_path):
    _put(env, "perc_v1", _evidence("vig_1018"))
    up = _image(tmp_path / "up" / "1018.jpg")
    other = _image(tmp_path / "up" / "Menu quán (1).png", (30, 20))
    pages = be.ingest_files([str(up), str(other)])
    assert pages[0]["image_id"] == "vig_1018"
    assert re.fullmatch(r"demo_menu-qu-n-1-[0-9a-f]{8}", pages[1]["image_id"])  # name + content hash
    assert (pages[1]["width"], pages[1]["height"], pages[1]["page"]) == (30, 20, None)


def test_ingest_pdf_renders_each_page(env, tmp_path):
    pdf = tmp_path / "up" / "Invoice 01.pdf"
    pdf.parent.mkdir()
    with pymupdf.open() as doc:
        for _ in range(2):
            doc.new_page(width=300, height=400).insert_text((50, 50), "Tong cong: 1.250.000")
        doc.save(pdf)
    pages = be.ingest_files([str(pdf)])
    doc = pages[0]["doc_id"]
    assert re.fullmatch(r"invoice-01-[0-9a-f]{8}", doc) and [p["image_id"] for p in pages] == [f"{doc}_p000", f"{doc}_p001"]
    assert pages[1]["page"] == 1 and pages[1]["source_pdf"] == str(pdf)
    assert Path(pages[0]["image_path"]).is_file() and pages[0]["width"] == 600  # 144 dpi = evidence dpi


def test_ingest_errors(env, tmp_path):
    with pytest.raises(BackendError) as e:
        be.ingest_files([str(tmp_path / "x.txt")])
    assert e.value.code == "unsupported_file"
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(BackendError) as e:
        be.ingest_files([str(bad)])
    assert e.value.code == "corrupt_file"
    badpdf = tmp_path / "broken.pdf"
    badpdf.write_bytes(b"%PDF-nope")
    with pytest.raises(BackendError) as e:
        be.ingest_files([str(badpdf)])
    assert e.value.code == "corrupt_file"


# ------------------------------------------------------------------ B3 through the real run_question
def _client(monkeypatch, client):
    monkeypatch.setattr(be, "_client", lambda: client)
    return client


def test_answer_b3_numeric_runs_planner_reasoner_and_tools(env, monkeypatch):
    _put(env, "perc_v1", _evidence("vig_1"))
    client = _client(monkeypatch, ScriptedClient(_plan(["vig_1"]), "3801\ncited_regions: [vig_1_r01]",
                                                 [_calc_call("1234 + 2567")]))
    rec, trace = be.answer("Tổng số ca của Hà Nội và TP.HCM là bao nhiêu?", [{"image_id": "vig_1"}])
    assert rec["system"] == "B3" and rec["error"] is None and not rec["abstained"]
    assert rec["pred"] == "3801" and rec["cited_regions"] == ["vig_1_r01"]
    assert [c["tool"] for c in rec["tool_calls"]] == ["calculate"] and rec["tool_calls"][0]["result"]["value"] == 3801
    assert rec["usage"]["total"]["cost_usd"] == pytest.approx(0.006)
    assert trace["qid"] == rec["qid"] and [c["stage"] for c in trace["calls"]] == ["plan", "reason"]
    assert client.calls[0]["response_format"]


def test_answer_b3_crop_has_no_gpu_and_reports_the_tool_error(env, monkeypatch):
    _put(env, "perc_v1", _evidence("vig_1"))
    _client(monkeypatch, ScriptedClient(_plan(["vig_1"]), "2.567\ncited_regions: [vig_1_r01]", [_crop_call("vig_1")]))
    rec, _ = be.answer("Số ca của TP.HCM?", [{"image_id": "vig_1"}])
    assert rec["tool_calls"][0]["tool"] == "crop_and_ask" and "error" in rec["tool_calls"][0]["result"]
    assert rec["error"] is None and rec["pred"]


def test_answer_b3_abstain_and_plan_failure(env, monkeypatch):
    _put(env, "perc_v1", _evidence("vig_1"))
    _client(monkeypatch, ScriptedClient(_plan(["vig_1"], answerable=False), "unused"))
    rec, _ = be.answer("Thủ đô của Pháp?", [{"image_id": "vig_1"}])
    assert rec["abstained"] and rec["pred"] == "<ABSTAIN>" and rec["error"] is None
    _client(monkeypatch, ScriptedClient({"type": "nope"}, "unused"))
    rec, _ = be.answer("x", [{"image_id": "vig_1"}])
    assert rec["error"].startswith("plan failed") and rec["plan"] is None


def test_answer_b3_infrastructure_errors(env, monkeypatch):
    with pytest.raises(BackendError) as e:
        be.answer("x", [{"image_id": "vig_404"}])
    assert e.value.code == "evidence_missing"
    _put(env, "perc_v1", _evidence("vig_1"))
    _put(env, "perc_v2", _evidence("inv-a_p000"))
    with pytest.raises(BackendError) as e:
        be.answer("x", [{"image_id": "vig_1"}, {"image_id": "inv-a_p000"}])
    assert e.value.code == "evidence_mixed"

    class Broke(ScriptedClient):
        def chat(self, messages, **kw):
            raise BudgetExceeded("limit")
    _client(monkeypatch, Broke({}, ""))
    with pytest.raises(BackendError) as e:
        be.answer("x", [{"image_id": "vig_1"}])
    assert e.value.code == "budget"

    class Down(ScriptedClient):
        def chat(self, messages, **kw):
            if "response_format" in kw:
                return super().chat(messages, **kw)
            return CallResult(None, error="ConnectTimeout: timed out")
    _client(monkeypatch, Down(_plan(["vig_1"]), ""))
    with pytest.raises(BackendError) as e:
        be.answer("x", [{"image_id": "vig_1"}])
    assert e.value.code == "timeout"


def test_missing_api_key(env, monkeypatch):
    monkeypatch.setattr(be, "_CLIENT", None)
    monkeypatch.setattr(be, "load_env", lambda: (_ for _ in ()).throw(be.MissingKeyError("no key")))
    with pytest.raises(BackendError) as e:
        be._client()
    assert e.value.code == "no_api_key"


# ------------------------------------------------------------------ B1 from saved E-01
def _write_e01(root, qid, image_file, question, pred):
    url = f"https://huggingface.co/datasets/x/resolve/rev/images/{image_file}"
    rec = {"qid": qid, "exp_id": "E-01", "system": "B1", "question": question, "gold": ["g"], "pred": pred,
           "anls": 0.0, "abstained": pred == "<ABSTAIN>", "latency_s": 4.2, "tokens_in": 1500, "tokens_out": 12,
           "cost_usd": 0.0, "error": None}
    tr = {"qid": qid, "calls": [{"stage": "answer", "messages": [
        {"role": "user", "content": [{"type": "image", "url": url}, {"type": "text", "text": question}]},
        {"role": "assistant", "content": pred}]}]}
    with (root / "E-01" / "h.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (root / "E-01" / "h.traces.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(tr, ensure_ascii=False) + "\n")


def test_answer_b1_serves_saved_e01_only(env):
    _write_e01(env, "101", "1018.jpg", "Tổng số ca là bao nhiêu?", "3.700")
    rec, trace = be.answer("  tổng số  ca là bao nhiêu? ", [{"image_id": "vig_1018"}], "B1")
    assert rec["system"] == "B1" and rec["pred"] == "3.700" and rec["plan"] == {} and trace["qid"] == "101"
    with pytest.raises(BackendError) as e:
        be.answer("Câu hỏi khác?", [{"image_id": "vig_1018"}], "B1")
    assert e.value.code == "b1_unavailable"
    with pytest.raises(BackendError) as e:
        be.answer("Tổng số ca là bao nhiêu?", [{"image_id": "vig_2"}], "B1")
    assert e.value.code == "b1_unavailable"


# ------------------------------------------------------------------ cached examples
def test_examples_save_list_load_roundtrip(env, monkeypatch):
    _image(env / "data" / "raw" / "images" / "vig_1.png")
    _put(env, "perc_v1", _evidence("vig_1"))
    _client(monkeypatch, ScriptedClient(_plan(["vig_1"]), "3801\ncited_regions: [vig_1_r01]", [_calc_call("1234+2567")]))
    b3 = be.answer("Tổng?", [{"image_id": "vig_1"}])
    be.save_example("ex1", "Ví dụ 1", "Tổng?", ["vig_1"], {"B3": b3, "B1": None})
    (be.EXAMPLES_DIR / "broken.json").write_text("{", "utf-8")
    listed = be.list_examples()
    assert [e["example_id"] for e in listed] == ["ex1"] and listed[0]["systems"] == ["B3"]
    out = be.load_example("ex1")
    assert out["pages"][0]["image_path"].endswith("vig_1.png") and out["pages"][0]["width"] == 800
    assert out["results"]["B3"][0]["pred"] == "3801" and out["results"]["B1"] is None
    for bad in ("broken", "nope", "../x"):
        with pytest.raises(BackendError) as e:
            be.load_example(bad)
        assert e.value.code == "cache_missing"


def test_list_examples_empty_without_dir(env):
    assert be.list_examples() == []


def test_load_example_pdf_page_is_rendered_at_evidence_dpi(env):
    pdf = env / "data" / "demo" / "inv.pdf"
    pdf.parent.mkdir(parents=True)
    with pymupdf.open() as doc:
        doc.new_page(width=300, height=400)
        doc.save(pdf)
    src = {"type": "pdf", "path": "data/demo/inv.pdf", "page": 0, "dpi": 144}
    _put(env, "perc_v2", _evidence("inv_p000", source=src, width=600, height=800))
    be.save_example("pdf1", "PDF", "Tổng?", ["inv_p000"], {"B3": None, "B1": None}, kind="pdf")
    page = be.load_example("pdf1")["pages"][0]
    with Image.open(page["image_path"]) as im:
        assert im.size == (600, 800)
    assert (page["page"], page["doc_id"]) == (0, "inv")


# ------------------------------------------------------------------ contract with the exporter
def test_record_shape_for_exporter(env, monkeypatch):
    pages = [{"image_id": "vig_1018", "image_path": "x", "width": 800, "height": 1000, "page": None, "doc_id": None}]
    _put(env, "perc_v1", _evidence("vig_1018"))
    _write_e01(env, "101", "1018.jpg", "Tổng số ca là bao nhiêu?", "3.700")
    _client(monkeypatch, ScriptedClient(_plan(["vig_1018"]), "3801\ncited_regions: [vig_1018_r01]", [_calc_call("1+2")]))
    for system in ("B3", "B1"):
        rec, trace = be.answer("Tổng số ca là bao nhiêu?", pages, system)
        assert UI_RECORD_KEYS <= set(rec), UI_RECORD_KEYS - set(rec)
        assert {"latency_s", "cost_usd", "tokens_in", "tokens_out"} <= set(rec["usage"]["total"])
        assert trace["qid"] == rec["qid"] and isinstance(trace["calls"], list)
        if rec["plan"]:
            jsonschema.Draft202012Validator(json.loads((SCHEMAS / "plan.schema.json").read_text("utf-8"))).validate(rec["plan"])


def test_export_artifact_writes_examples_and_images(env, monkeypatch):
    from src.app import export_artifact as ex
    _image(env / "data" / "raw" / "images" / "vig_1.png", (3000, 2000))
    _put(env, "perc_v1", _evidence("vig_1", width=3000, height=2000))
    _client(monkeypatch, ScriptedClient(_plan(["vig_1"]), "3801\ncited_regions: [vig_1_r01]", [_calc_call("1+2")]))
    be.save_example("ex1", "Ví dụ", "Tổng?", ["vig_1"], {"B3": be.answer("Tổng?", [{"image_id": "vig_1"}]), "B1": None})
    monkeypatch.setattr(ex, "OUT", env / "artifact")
    assert ex.main() == 0
    rows = json.loads((env / "artifact" / "examples.json").read_text("utf-8"))
    assert [r["id"] for r in rows] == ["ex1"] and rows[0]["B1"] is None
    assert rows[0]["B3"]["pred"] == "3801" and rows[0]["B3"]["tool_calls"][0]["tool"] == "calculate"
    page = rows[0]["pages"][0]
    assert page["width"] == 3000 and page["regions"][0]["bbox"] == [10, 10, 400, 300]
    with Image.open(env / "artifact" / page["image"]) as im:
        assert max(im.size) == 1400


def test_ingest_pdf_keeps_name_when_evidence_exists(env, tmp_path):
    _put(env, "perc_v2", _evidence("invoice-digital_p000"))
    pdf = tmp_path / "invoice-digital.pdf"
    with pymupdf.open() as doc:
        doc.new_page(width=300, height=400)
        doc.save(pdf)
    assert [p["image_id"] for p in be.ingest_files([str(pdf)])] == ["invoice-digital_p000"]
