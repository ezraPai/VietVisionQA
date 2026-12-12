"""Tests for the local API (server.py) over a real socket. No network beyond 127.0.0.1, no API key."""
import json
import threading
import urllib.error
import urllib.request
from urllib.parse import quote

import pytest
from PIL import Image

from src.app import server as srv
from src.app.test_backend import (ScriptedClient, _calc_call, _client, _evidence, _image, _plan, _put,  # noqa: F401
                                  _write_e01, env)


@pytest.fixture
def base(env, monkeypatch):
    monkeypatch.setattr(srv, "_IMAGES", {})
    server = srv.make_server(0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def call(url, body=None, headers=None, raw=None):
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.headers.get("Content-Type"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type"), e.read()


def js(resp):
    return resp[0], json.loads(resp[2])


def test_health_and_unknown_path(base):
    status, body = js(call(base + "/api/health"))
    assert status == 200 and body["ok"] and body["label"] == "backend thật"
    status, body = js(call(base + "/api/nope"))
    assert status == 404 and body["error"]["code"] == "not_found"


def test_ask_runs_b3_and_returns_page_record(base, env, monkeypatch):
    _put(env, "perc_v1", _evidence("vig_1"))
    _client(monkeypatch, ScriptedClient(_plan(["vig_1"]), "3801\ncited_regions: [vig_1_r01]", [_calc_call("1234 + 2567")]))
    status, body = js(call(base + "/api/ask", {"question": "Tổng số ca?", "image_ids": ["vig_1"]}))
    assert status == 200
    rec = body["B3"]
    assert rec["pred"] == "3801" and rec["cited_regions"] == ["vig_1_r01"] and rec["tool_calls"][0]["result"]["value"] == 3801
    assert {"cost_usd", "latency_s", "n_rounds", "plan"} <= set(rec)


def test_ask_errors(base, env):
    status, body = js(call(base + "/api/ask", {"question": "x", "image_ids": ["vig_404"]}))
    assert status == 422 and body["error"]["code"] == "evidence_missing"
    status, body = js(call(base + "/api/ask", {"question": " ", "image_ids": ["vig_1"]}))
    assert status == 400 and body["error"]["code"] == "bad_request"
    status, body = js(call(base + "/api/ask", raw=b"not json"))
    assert status == 400


def test_b1_saved_and_missing(base, env):
    _write_e01(env, "101", "1018.jpg", "Tổng số ca là bao nhiêu?", "3.700")
    status, body = js(call(base + "/api/b1", {"question": "Tổng số ca là bao nhiêu?", "image_ids": ["vig_1018"]}))
    assert status == 200 and body["B1"]["pred"] == "3.700"
    status, body = js(call(base + "/api/b1", {"question": "Khác?", "image_ids": ["vig_1018"]}))
    assert status == 404 and body["error"]["code"] == "b1_unavailable"


def test_upload_with_and_without_evidence_then_serve_image(base, env, tmp_path):
    _put(env, "perc_v1", _evidence("vig_1018"))
    src = _image(tmp_path / "src" / "1018.jpg")
    status, body = js(call(base + "/api/upload", raw=src.read_bytes(), headers={"X-Filename": quote("1018.jpg")}))
    assert status == 200
    page = body["pages"][0]
    assert page["image_id"] == "vig_1018" and page["evidence"] and page["regions"][0]["id"] == "vig_1018_r01"
    status, ctype, data = call(base + page["image"])
    assert status == 200 and ctype == "image/jpeg" and data[:2] == b"\xff\xd8"

    other = tmp_path / "src" / "ảnh menu.png"
    Image.new("RGB", (40, 30)).save(other)
    status, body = js(call(base + "/api/upload", raw=other.read_bytes(), headers={"X-Filename": quote(other.name)}))
    page = body["pages"][0]
    assert status == 200 and not page["evidence"] and page["regions"] == [] and (page["width"], page["height"]) == (40, 30)


def test_upload_errors_and_unregistered_image(base):
    status, body = js(call(base + "/api/upload", raw=b"hello", headers={"X-Filename": "x.txt"}))
    assert status == 415 and body["error"]["code"] == "unsupported_file"
    status, body = js(call(base + "/api/upload", raw=b"bad", headers={"X-Filename": "bad.png"}))
    assert status == 422 and body["error"]["code"] == "corrupt_file"
    status, body = js(call(base + "/api/image/vig_1"))
    assert status == 404
