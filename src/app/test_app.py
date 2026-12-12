"""Tests for the UI harness. Run: py -3.13 -m pytest src/app -q"""
import json
from pathlib import Path

import jsonschema
import pytest

from src.app import fake_backend as fb

SCHEMAS = Path(__file__).resolve().parents[2] / "schemas"


@pytest.fixture(autouse=True)
def _no_latency(monkeypatch):
    monkeypatch.setenv("FAKE_LATENCY_S", "0")
    monkeypatch.delenv("FAKE_FAIL", raising=False)
    monkeypatch.delenv("FAKE_EXAMPLES", raising=False)


def _validator(name: str):
    schema = json.loads((SCHEMAS / name).read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema)


# ------------------------------------------------------------------ fake_backend
def test_list_examples_ok_and_errors(monkeypatch):
    ex = fb.list_examples()
    assert {e["example_id"] for e in ex} >= {"demo_dengue", "demo_invoice", "demo_multi", "demo_broken"}
    monkeypatch.setenv("FAKE_EXAMPLES", "0")
    assert fb.list_examples() == []
    monkeypatch.setenv("FAKE_EXAMPLES", "1")
    monkeypatch.setenv("FAKE_FAIL", "list_examples")
    with pytest.raises(fb.BackendError) as e:
        fb.list_examples()
    assert e.value.code == "examples_unavailable"


@pytest.mark.parametrize("eid", ["demo_dengue", "demo_invoice", "demo_multi"])
def test_load_example_valid_and_cached(eid):
    out = fb.load_example(eid)
    assert out["pages"] and set(out["results"]) == {"B1", "B3"}
    ev, plan = _validator("evidence.schema.json"), _validator("plan.schema.json")
    for e in out["evidence"].values():
        ev.validate(e)
    plan.validate(out["results"]["B3"][0]["plan"])
    rec, tr = out["results"]["B3"]
    assert rec["pred"] and rec["cited_regions"] and tr["qid"] == rec["qid"]


def test_load_example_numeric_has_crop_and_calc():
    rec, _ = fb.load_example("demo_dengue")["results"]["B3"]
    assert [c["tool"] for c in rec["tool_calls"]] == ["crop_and_ask", "calculate"]
    assert rec["pred"] == "3.801"


def test_load_example_broken():
    with pytest.raises(fb.BackendError) as e:
        fb.load_example("demo_broken")
    assert e.value.code == "cache_missing"


def test_ingest_files_ok_and_errors(tmp_path):
    from PIL import Image
    img = tmp_path / "a.png"
    Image.new("RGB", (30, 20)).save(img)
    pages = fb.ingest_files([str(img)])
    assert pages[0]["image_id"] == "demo_a" and (pages[0]["width"], pages[0]["height"]) == (30, 20)
    pdf = fb.ingest_files([str(tmp_path / "inv.pdf")])
    assert [p["image_id"] for p in pdf] == ["inv_p000", "inv_p001"] and pdf[1]["page"] == 1
    with pytest.raises(fb.BackendError) as e:
        fb.ingest_files([str(tmp_path / "x.txt")])
    assert e.value.code == "unsupported_file"
    with pytest.raises(fb.BackendError) as e:
        fb.ingest_files([str(tmp_path / "broken.png")])
    assert e.value.code == "corrupt_file"


def test_get_evidence_ok_and_missing():
    ev = fb.get_evidence(["demo_dengue", "somethingnew"])
    validator = _validator("evidence.schema.json")
    for e in ev.values():
        validator.validate(e)
    with pytest.raises(fb.BackendError) as e:
        fb.get_evidence(["demo_nocache"])
    assert e.value.code == "evidence_missing"


def _pages(*ids):
    return [{"image_id": i, "image_path": "x", "width": 800, "height": 1000, "page": None, "doc_id": None} for i in ids]


def test_answer_b3_numeric_and_extractive():
    rec, tr = fb.answer("Tổng số ca là bao nhiêu?", _pages("demo_dengue"))
    _validator("plan.schema.json").validate(rec["plan"])
    assert rec["pred"] == "3.801" and rec["tool_calls"] and tr["calls"]
    rec2, _ = fb.answer("Tỉnh nào đứng đầu?", _pages("demo_dengue"))
    assert rec2["tool_calls"] == [] and rec2["error"] is None


def test_answer_errors():
    with pytest.raises(fb.BackendError) as e:
        fb.answer("x [err:timeout]", _pages("a"))
    assert e.value.code == "timeout"
    rec, tr = fb.answer("x [err:plan]", _pages("a"))
    assert rec["error"].startswith("plan failed") and rec["plan"] is None and tr["calls"] == []
    rec, _ = fb.answer("x [abstain]", _pages("a"))
    assert rec["abstained"] and rec["pred"] == fb.ABSTAIN
    with pytest.raises(fb.BackendError) as e:
        fb.answer("x [err:b1]", _pages("a"), system="B1")
    assert e.value.code == "b1_failed"
    ok, _ = fb.answer("x [err:b1]", _pages("a"), system="B3")  # token only hits B1
    assert ok["error"] is None


def test_answer_b1_has_no_plan_or_tools():
    rec, _ = fb.answer("Tổng số ca là bao nhiêu?", _pages("demo_dengue"), system="B1")
    assert rec["plan"] == {} and rec["tool_calls"] == [] and rec["cited_regions"] == []


# ------------------------------------------------------------------ views
from src.app import views as v  # noqa: E402


def _dengue():
    out = fb.load_example("demo_dengue")
    return out, out["results"]["B3"][0], out["results"]["B1"][0]


def test_status_and_empty_session():
    assert v.empty_session()["results"] == {"B3": None, "B1": None}
    for s in v.STATES:
        assert v.status_md(s, "x")
    with pytest.raises(ValueError):
        v.status_md("bogus")


def test_answer_md_states():
    _, b3, _ = _dengue()
    assert "3.801" in v.answer_md(b3)
    assert v.answer_md(None) == "Chưa có câu trả lời."
    assert "plan failed" in v.answer_md({"error": "plan failed: x"})
    assert "<ABSTAIN>" in v.answer_md({"abstained": True, "pred": "<ABSTAIN>"})


def test_overlay_matches_cited_and_crops():
    out, b3, _ = _dengue()
    path, boxes = v.overlay(out["pages"][0], out["evidence"], b3)
    assert path == out["pages"][0]["image_path"]
    labels = [b[1] for b in boxes]
    assert any("demo_dengue_r02" in l for l in labels) and any("demo_dengue_c01" in l for l in labels)
    assert v.overlay(out["pages"][0], out["evidence"], None)[1] == []
    assert v.overlay(None, {}, b3) == (None, [])


def test_overlay_other_page_has_no_boxes():
    out = fb.load_example("demo_multi")
    rec = out["results"]["B3"][0]
    _, boxes_a = v.overlay(out["pages"][0], out["evidence"], rec)
    _, boxes_b = v.overlay(out["pages"][1], out["evidence"], rec)
    assert len(boxes_a) == 1 and len(boxes_b) == 1


def test_trace_blocks_numeric_ok():
    out, b3, _ = _dengue()
    assert v.trace_plan(b3)["operations"] == ["lookup", "lookup", "sum"]
    rows = v.trace_evidence_rows(b3, out["evidence"])
    assert any(r[3] == "yes" for r in rows)
    assert v.trace_crop_rows(b3)[0][0] == "demo_dengue_c01"
    assert "3801" in v.trace_calc_md(b3)
    assert v.trace_state(b3) == "ok" and "Xong" in v.trace_message(b3)


def test_trace_blocks_empty_error_and_unused():
    assert v.trace_plan(None) == {} and v.trace_evidence_rows(None, {}) == []
    assert v.trace_state(None) == "empty" and "Chưa có trace" in v.trace_message(None)
    err = {"error": "plan failed: x", "plan": None, "tool_calls": [], "image_ids": []}
    assert v.trace_plan(err) == {} and v.trace_state(err) == "error"
    nocalc = fb.answer("Tỉnh nào đứng đầu?", [{"image_id": "demo_dengue"}])[0]
    assert v.trace_calc_md(nocalc) == "Không dùng bước này." and v.trace_crop_rows(nocalc) == []


def test_trace_failed_crop_and_calc_show_error():
    rec = {"tool_calls": [
        {"tool": "crop_and_ask", "args": {"bbox": [0, 0, 1, 1], "question": "q"}, "result": {"error": "oom"}},
        {"tool": "calculate", "args": {"expression": "1/0"}, "result": {"error": "div by zero"}}]}
    assert "ERROR: oom" in v.trace_crop_rows(rec)[0][3]
    assert "ERROR: div by zero" in v.trace_calc_md(rec)


def test_compare_md():
    _, b3, b1 = _dengue()
    assert "khác" in v.compare_md(b1, b3)
    assert "trùng" in v.compare_md(b3, b3)
    assert v.compare_md(None, b3) == ""


# ------------------------------------------------------------------ app: S1 (step 3)
from src.app import app as appmod  # noqa: E402


def _h():
    return appmod.Handlers(fb)


def _val(x):
    return x["value"] if isinstance(x, dict) and "value" in x else x


def test_select_backend():
    assert appmod.select_backend("fake") is fb
    with pytest.raises(ValueError):
        appmod.select_backend("nope")


def test_s1_load_example_loading_then_ok():
    steps = list(_h().on_load_example("demo_dengue", v.empty_session()))
    assert "Đang xử lý" in steps[0][1] and steps[0][4]["interactive"] is False
    sess, status, gallery, question, btn = steps[-1]
    assert "Xong" in status and sess["pages"] and sess["results"]["B3"] and gallery and "Hà Nội" in question
    assert btn["interactive"] is True


def test_s1_load_example_errors():
    last = list(_h().on_load_example("demo_broken", v.empty_session()))[-1]
    assert "Lỗi" in last[1] and last[0]["pages"] == []
    last = list(_h().on_load_example(None, v.empty_session()))[-1]
    assert "Chưa chọn" in last[1]


def test_s1_upload_ok_error_clear(tmp_path):
    from PIL import Image
    ok = tmp_path / "a.png"
    Image.new("RGB", (10, 10)).save(ok)
    steps = list(_h().on_upload([str(ok)], v.empty_session()))
    assert "Đang đọc" in steps[0][1] and "Xong" in steps[-1][1] and steps[-1][0]["source"] == "upload"
    bad = list(_h().on_upload([str(tmp_path / "broken.png")], v.empty_session()))[-1]
    assert "Lỗi" in bad[1] and bad[0]["pages"] == []
    cleared = list(_h().on_upload(None, steps[-1][0]))[-1]
    assert "Trống" in cleared[1] and cleared[0]["pages"] == []
    assert "Trống" in _h().on_clear()[1]


def test_build_demo_all_list_examples_states(monkeypatch):
    appmod.build_demo(fb)  # ok
    monkeypatch.setenv("FAKE_EXAMPLES", "0")
    appmod.build_demo(fb)  # empty
    monkeypatch.setenv("FAKE_EXAMPLES", "1")
    monkeypatch.setenv("FAKE_FAIL", "list_examples")
    appmod.build_demo(fb)  # error


# ------------------------------------------------------------------ app: S2 ask (step 4)
class _Counting:
    """Wraps the fake backend and counts calls to answer()."""
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return getattr(fb, name)

    def answer(self, question, pages, system="B3"):
        self.calls.append(system)
        return fb.answer(question, pages, system)


def _loaded(eid="demo_dengue"):
    return list(_h().on_load_example(eid, v.empty_session()))[-1][0]


def _ask(q, session):
    return list(_h().on_ask(q, session))


def test_s2_ask_ok_loading_then_answer():
    steps = _ask("Tổng số ca là bao nhiêu?", _loaded())
    assert "Đang xử lý" in steps[0][1] and steps[0][4]["interactive"] is False
    sess, status, ans, ov, btn = steps[-1]
    assert "Xong" in status and "3.801" in ans and ov[1] and sess["results"]["B3"] and sess["results"]["B1"] is None


def test_s2_ask_abstain_and_plan_error_and_timeout_and_nocache():
    s = _loaded()
    last = _ask("x [abstain]", s)[-1]
    assert "từ chối" in last[1] and "<ABSTAIN>" in last[2]
    last = _ask("x [err:plan]", s)[-1]
    assert "Lỗi" in last[1] and "plan failed" in last[1] and last[0]["results"]["B3"][0]["error"]
    last = _ask("x [err:timeout]", s)[-1]
    assert "Lỗi" in last[1] and "timeout" in last[1] and last[0]["results"]["B3"] is None and last[3] is None
    nocache = fb.ingest_files(["nocache.png"]) if False else [{**s["pages"][0], "image_id": "demo_nocache"}]
    last = _ask("x", {**s, "pages": nocache, "evidence": {}})[-1]
    assert "Lỗi" in last[1] and "evidence" in last[1]


def test_s2_ask_guards_do_not_call_backend():
    c = _Counting()
    h = appmod.Handlers(c)
    assert "Chưa có ảnh" in list(h.on_ask("q", v.empty_session()))[-1][1]
    assert "Chưa nhập" in list(h.on_ask("  ", _loaded()))[-1][1]
    assert c.calls == []


def test_s2_upload_then_ask_fetches_evidence(tmp_path):
    from PIL import Image
    img = tmp_path / "a.png"
    Image.new("RGB", (800, 1000)).save(img)
    s = list(_h().on_upload([str(img)], v.empty_session()))[-1][0]
    last = _ask("Tổng số ca là bao nhiêu?", s)[-1]
    assert "Xong" in last[1] and "demo_a" in last[0]["evidence"] and last[3][1]


def test_s2_reset_and_page_select():
    s = _ask("Tổng số ca?", _loaded())[-1][0]
    r = _h().reset_s2(s)
    assert "Trống" in r[1] and r[3] is None
    out = fb.load_example("demo_multi")
    s2 = {**v.empty_session(), "pages": out["pages"], "evidence": out["evidence"], "results": dict(out["results"])}

    class Evt:
        index = 1
    new, ov = _h().on_select_page(s2, Evt())
    assert new["selected_page"] == 1 and ov[0] == out["pages"][1]["image_path"] and len(ov[1]) == 1


# ------------------------------------------------------------------ app: B1 compare (step 5, T-042)
def _asked(q="Tổng số ca là bao nhiêu?", backend=None):
    h = appmod.Handlers(backend or fb)
    s = list(h.on_load_example("demo_dengue", v.empty_session()))[-1][0]
    return list(h.on_ask(q, s))[-1][0]


def _toggle(on, session, backend=None):
    return list(appmod.Handlers(backend or fb).on_toggle_compare(on, session))


def test_compare_empty_before_ask_and_hide_keeps_cache():
    steps = _toggle(True, v.empty_session())
    assert "Trống" in steps[-1][2] and steps[-1][1]["visible"] is True
    s = _toggle(True, _asked())[-1][0]
    assert s["results"]["B1"] is not None
    off = _toggle(False, s)[-1]
    assert off[1]["visible"] is False and off[0]["results"]["B1"] is not None


def test_compare_runs_b1_once_then_cache():
    c = _Counting()
    s = _asked(backend=c)
    c.calls.clear()
    steps = _toggle(True, s, c)
    assert "Đang xử lý" in steps[0][2] and "Xong" in steps[-1][2] and "khác" in steps[-1][4]
    assert c.calls == ["B1"]
    _toggle(True, steps[-1][0], c)
    assert c.calls == ["B1"]  # cache hit


def test_compare_b1_error_only_affects_b1_column():
    s = _asked("Tổng số ca [err:b1]")
    assert "Xong" in v.status_md("ok") and s["results"]["B3"][0]["error"] is None
    last = _toggle(True, s)[-1]
    assert "Lỗi" in last[2] and "CUDA" in last[2] and last[0]["results"]["B1"] is None


def test_compare_abstain_b1_and_new_question_invalidates_cache():
    s = _toggle(True, _asked())[-1][0]
    assert s["results"]["B1"] is not None
    s2 = list(_h().on_ask("Tỉnh nào đứng đầu?", s))[-1][0]
    assert s2["results"]["B1"] is None


# ------------------------------------------------------------------ app: trace (step 6, T-041)
def _trace(session):
    return appmod.Handlers(fb).render_trace(session)


def test_trace_numeric_has_all_four_blocks():
    status, plan, ev, crops, calc = _trace(_asked())
    assert "Xong" in status and plan["operations"] == ["lookup", "lookup", "sum"]
    assert any(r[3] == "yes" for r in ev) and crops[0][0] == "demo_dengue_c01" and "3801" in calc


def test_trace_empty_error_unused_and_loading():
    assert "Trống" in _trace(v.empty_session())[0]
    err = list(_h().on_ask("x [err:plan]", _loaded()))[-1][0]
    st, plan, ev, crops, calc = _trace(err)
    assert "Lỗi" in st and plan == {} and crops == [] and len(ev) == 3  # evidence is the part we do have
    nocalc = _asked("Tỉnh nào đứng đầu?")
    assert _trace(nocalc)[4] == "Không dùng bước này." and _trace(nocalc)[3] == []
    assert "Đang xử lý" in _h().trace_loading(nocalc)[0]


def test_trace_only_b1_is_empty():
    s = {**_asked(), "results": {"B3": None, "B1": fb.answer("q", _pages("demo_dengue"), "B1")}}
    assert "Trống" in _trace(s)[0]


# ------------------------------------------------------------------ app: cached examples (step 7, T-043)
def test_example_cache_shows_b3_trace_b1_without_latency(monkeypatch):
    import time
    monkeypatch.setenv("FAKE_LATENCY_S", "1.5")  # a live call would take >= 1.5 s
    h = _h()
    t0 = time.perf_counter()
    s = list(h.on_load_example("demo_dengue", v.empty_session()))[-1][0]
    shown = h.show_loaded(s)
    trace = h.render_trace(s)
    b1 = list(h.on_toggle_compare(True, s))[-1]
    assert time.perf_counter() - t0 < 0.2
    assert "cache" in shown[1] and "3.801" in shown[2] and shown[3][1]
    assert "Xong" in trace[0] and "3801" in trace[4]
    assert "Xong" in b1[2] and "khác" in b1[4]


@pytest.mark.parametrize("eid", ["demo_invoice", "demo_multi"])
def test_other_examples_show_cached_answers(eid):
    s = list(_h().on_load_example(eid, v.empty_session()))[-1][0]
    assert "cache" in _h().show_loaded(s)[1]


def test_show_loaded_without_cache_is_empty():
    assert "Trống" in _h().show_loaded(v.empty_session())[1]
