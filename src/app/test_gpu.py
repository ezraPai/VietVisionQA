"""GPU wiring without a GPU: the Qwen loader and generator are fakes.

Checks one model load shared by crop and perception, one GPU call at a time, crop_and_ask inside B3,
and perception writing evidence that B3 then uses. Run: py -3.13 -m pytest src/app -q
"""
import json
import threading
import time
from pathlib import Path

import pymupdf
import pytest

from src.app import backend as be
from src.app.errors import BackendError
from src.app.test_backend import (ScriptedClient, _client, _evidence, _image, _plan, _put,  # noqa: F401
                                  env)


class FakeQwen:
    """Counts loads and concurrent calls; answers crop prompts with a crop JSON."""

    def __init__(self, delay=0.0, reply='{"text": "TP.HCM | 2.567", "kind": "table"}'):
        self.loads, self.calls, self.active, self.max_active = 0, [], 0, 0
        self.delay, self.reply = delay, reply
        self.lock = threading.Lock()

    def loader(self, args):
        self.loads += 1
        self.args = args
        return self.generate

    def generate(self, image, prompt):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1
            self.calls.append((None if image is None else image.size, prompt))
        return self.reply


@pytest.fixture
def gpu(env, monkeypatch, tmp_path):
    model = tmp_path / "qwen"
    model.mkdir()
    (model / "config.json").write_text("{}", "utf-8")
    monkeypatch.setenv("VVQA_CROP_MODEL_DIR", str(model))
    monkeypatch.setattr(be, "_QWEN", None)
    monkeypatch.setattr(be, "UPLOAD_DIR", env / "data" / "raw" / "uploads")
    fake = FakeQwen()
    monkeypatch.setattr(be, "_load_generator", fake.loader)
    return fake


def test_gpu_off_by_default(env, monkeypatch):
    monkeypatch.delenv("VVQA_CROP_MODEL_DIR", raising=False)
    assert not be.gpu_enabled()
    with pytest.raises(BackendError) as e:
        be.perceive_pages([{"image_id": "demo_x-12345678", "image_path": "x"}])
    assert e.value.code == "gpu_unavailable"


def test_bad_model_dir_reports_gpu_unavailable(env, monkeypatch, tmp_path):
    monkeypatch.setenv("VVQA_CROP_MODEL_DIR", str(tmp_path / "missing"))
    monkeypatch.setattr(be, "_QWEN", None)
    with pytest.raises(BackendError) as e:
        be.gpu_generate(None, "x")
    assert e.value.code == "gpu_unavailable"


def test_one_load_and_one_call_at_a_time(gpu):
    gpu.delay = 0.05
    threads = [threading.Thread(target=be.gpu_generate, args=(None, f"p{i}")) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert gpu.loads == 1 and gpu.max_active == 1 and len(gpu.calls) == 4
    assert gpu.args.max_new_tokens == be.PERCEPTION_MAX_NEW_TOKENS and gpu.args.model_dir.name == "qwen"


def test_b3_uses_crop_and_ask_on_the_gpu(gpu, env, monkeypatch):
    img = _image(env / "imgs" / "page.png", (800, 1000))
    src = {"type": "image", "path": str(img), "page": None, "dpi": None}  # absolute: the crop tool opens it as is
    _put(env, "perc_v1", _evidence("vig_1", source=src))
    crop_call = {"id": "c1", "type": "function", "function": {"name": "crop_and_ask", "arguments": json.dumps(
        {"image_id": "vig_1", "bbox": [100, 200, 500, 400], "question": "Số ca của TP.HCM?"})}}
    _client(monkeypatch, ScriptedClient(_plan(["vig_1"]), "2.567\ncited_regions: [vig_1_c01]", [crop_call]))
    rec, _ = be.answer("Số ca của TP.HCM là bao nhiêu?", [{"image_id": "vig_1"}])
    call = rec["tool_calls"][0]
    assert call["tool"] == "crop_and_ask" and call["result"]["origin"] == "crop"
    assert call["result"]["region_id"] == "vig_1_c01" and call["result"]["text"] == "TP.HCM | 2.567"
    assert rec["cited_regions"] == ["vig_1_c01"] and rec["error"] is None
    assert gpu.loads == 1 and gpu.calls[0][0] is not None and "Số ca của TP.HCM?" in gpu.calls[0][1]


def test_crop_failure_goes_back_to_the_model_not_the_user(gpu, env, monkeypatch):
    img = _image(env / "imgs" / "page.png", (800, 1000))
    _put(env, "perc_v1", _evidence("vig_1", source={"type": "image", "path": str(img), "page": None, "dpi": None}))
    gpu.reply = "not json"
    crop_call = {"id": "c1", "type": "function", "function": {"name": "crop_and_ask", "arguments": json.dumps(
        {"image_id": "vig_1", "bbox": [100, 200, 500, 400], "question": "?"})}}
    _client(monkeypatch, ScriptedClient(_plan(["vig_1"]), "1.234\ncited_regions: [vig_1_r01]", [crop_call]))
    rec, _ = be.answer("Số ca?", [{"image_id": "vig_1"}])
    assert "error" in rec["tool_calls"][0]["result"] and rec["pred"] and rec["error"] is None


def _fake_perception(env, calls):
    def perceive(*, image_id, source_path, load_image, generate, cache_root, split_failed_views, prompt_version):
        calls.append(("image", image_id, source_path, prompt_version, load_image().size))
        src = {"type": "image", "path": source_path, "page": None, "dpi": None}
        (Path(cache_root) / prompt_version / f"{image_id}.json").write_text(
            json.dumps(_evidence(image_id, source=src)), "utf-8")

    def perceive_pdf(path, *, generate, cache_root, doc_id, prompt_version):
        calls.append(("pdf", doc_id, str(path), prompt_version))
        for n in range(2):
            iid = f"{doc_id}_p{n:03d}"
            src = {"type": "pdf", "path": str(path), "page": n, "dpi": 144}
            (Path(cache_root) / prompt_version / f"{iid}.json").write_text(json.dumps(_evidence(iid, source=src)), "utf-8")
            yield {}
    return perceive, perceive_pdf


def test_perceive_pages_images_v1_pdfs_v2_and_skips_cached(gpu, env, monkeypatch, tmp_path):
    calls = []
    perceive, perceive_pdf = _fake_perception(env, calls)
    monkeypatch.setattr(be, "perceive", perceive)
    monkeypatch.setattr(be, "perceive_pdf", perceive_pdf)
    _put(env, "perc_v1", _evidence("vig_1018"))
    photo = _image(tmp_path / "up" / "menu.png", (300, 200))
    pdf = tmp_path / "up" / "bill.pdf"
    with pymupdf.open() as doc:
        for _ in range(2):
            doc.new_page(width=300, height=400)
        doc.save(pdf)
    pages = be.ingest_files([str(photo), str(pdf)]) + [{"image_id": "vig_1018", "image_path": "x"}]
    ev = be.perceive_pages(pages)
    assert [c[0] for c in calls] == ["image", "pdf"]  # vig_1018 already cached; one call for the whole PDF
    assert calls[0][3] == "perc_v1" and calls[0][4] == (300, 200) and calls[1][3] == "perc_v2"
    assert set(ev) == {p["image_id"] for p in pages[:3]}
    assert be.perceive_pages(pages) == {} and len(calls) == 2  # second time: all cached


def test_perception_error_becomes_backend_error(gpu, env, monkeypatch, tmp_path):
    def boom(**kw):
        raise ValueError("Qwen reply is not valid evidence JSON after 2 retries")
    monkeypatch.setattr(be, "perceive", boom)
    pages = be.ingest_files([str(_image(tmp_path / "x.png", (30, 20)))])
    with pytest.raises(BackendError) as e:
        be.perceive_pages(pages)
    assert e.value.code == "perception_failed" and "retries" in e.value.message


def test_upload_then_ask_after_real_perception_wiring(gpu, env, monkeypatch, tmp_path):
    """Upload a new photo, perception writes perc_v1 evidence, then B3 answers on it."""
    calls = []
    perceive, _ = _fake_perception(env, calls)
    monkeypatch.setattr(be, "perceive", perceive)
    from src.app import server as srv
    photo = _image(tmp_path / "menu.png", (300, 200))
    out = srv.upload("menu.png", photo.read_bytes())
    page = out["pages"][0]
    assert page["evidence"] and out["note"] is None and page["perception"] == "perc_v1"
    assert (be.UPLOAD_DIR / "menu.png").is_file() and calls[0][2].endswith("uploads/menu.png")
    _client(monkeypatch, ScriptedClient(_plan([page["image_id"]]), f"1.234\ncited_regions: [{page['image_id']}_r01]"))
    rec, _ = be.answer("Giá là bao nhiêu?", [{"image_id": page["image_id"]}])
    assert rec["error"] is None and rec["cited_regions"] == [f"{page['image_id']}_r01"]


def test_upload_keeps_pages_when_perception_fails(gpu, env, monkeypatch, tmp_path):
    from src.app import server as srv

    def boom(**kw):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(be, "perceive", boom)
    out = srv.upload("x.png", _image(tmp_path / "x.png", (30, 20)).read_bytes())
    assert not out["pages"][0]["evidence"] and "CUDA out of memory" in out["note"]
