"""Local HTTP API over ``backend.py`` for the demo page (T-040, SPEC D-15). Standard library only.

    py -3.13 -m src.app.server [--port 8765]       # or: npm run dev (starts this and Vite)

Endpoints (JSON; errors are ``{"error": {"code", "message"}}`` with status 4xx/5xx):
  GET  /api/health                 {"ok": true, "label", "budget_usd", "gpu"}
  POST /api/ask    {question, image_ids}   {"B3": record}       B3 on cached evidence, via OpenRouter
  POST /api/b1     {question, image_ids}   {"B1": record}       saved E-01 answers only
  POST /api/upload body = file bytes, header X-Filename (URI-encoded)   {"pages": [...], "note"}
                   with GPU (VVQA_CROP_MODEL_DIR): pages without evidence go through perception first
  GET  /api/image/<image_id>       an uploaded image or rendered PDF page (only those this server made)

Binds to 127.0.0.1 only: every /api/ask spends OpenRouter money (capped by VVQA_BUDGET_USD).
GPU work (crop, perception) is serialised by backend._GPU_LOCK.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from src.app import backend as be
from src.app.errors import BackendError
from src.app.export_artifact import page_json, record_json

MAX_UPLOAD = 25 * 1024 * 1024
STATUS = {"evidence_missing": 422, "evidence_mixed": 422, "evidence_invalid": 422, "b1_unavailable": 404,
          "unsupported_file": 415, "corrupt_file": 422, "no_pages": 400, "bad_request": 400,
          "too_large": 413, "not_found": 404, "budget": 402, "timeout": 504, "no_api_key": 503,
          "gpu_unavailable": 503, "perception_failed": 500}
_IMAGES: dict[str, Path] = {}  # image_id -> local file, registered by /api/upload
_IMAGES_LOCK = threading.Lock()


def _image_ids(body: dict) -> list[str]:
    ids = body.get("image_ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids):
        raise BackendError("bad_request", "image_ids phải là danh sách image_id.")
    return ids


def _question(body: dict) -> str:
    q = body.get("question")
    if not isinstance(q, str) or not q.strip():
        raise BackendError("bad_request", "Chưa nhập câu hỏi.")
    if len(q) > 1000:
        raise BackendError("bad_request", "Câu hỏi dài quá 1000 ký tự.")
    return q.strip()


def ask(body: dict) -> dict:
    rec, _trace = be.answer(_question(body), [{"image_id": i} for i in _image_ids(body)], "B3")
    return {"B3": record_json(rec)}


def b1(body: dict) -> dict:
    rec, _trace = be.answer(_question(body), [{"image_id": i} for i in _image_ids(body)], "B1")
    return {"B1": record_json(rec)}


def upload(filename: str, data: bytes) -> dict:
    name = Path(filename).name
    if not name or not data:
        raise BackendError("bad_request", "Thiếu file.")
    folder = Path(be.UPLOAD_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (re.sub(r"[^\w.\- ()]+", "_", name) or "file")
    path.write_bytes(data)
    pages = be.ingest_files([str(path)])
    note = None
    if be.gpu_enabled():
        try:
            be.perceive_pages(pages)
        except BackendError as exc:  # keep the pages; B3 just cannot answer on them yet
            note = exc.message
    out = []
    for page in pages:
        try:
            ev = be.get_evidence([page["image_id"]])[page["image_id"]]
        except BackendError as exc:
            if exc.code != "evidence_missing":
                raise
            ev = None
        with _IMAGES_LOCK:
            _IMAGES[page["image_id"]] = Path(page["image_path"])
        out.append(page_json(page, ev, f"/api/image/{page['image_id']}"))
    return {"pages": out, "note": note}


class Handler(BaseHTTPRequestHandler):
    server_version = "VietVisionQA/1"

    def log_message(self, fmt, *args):  # one short line per request
        print(f"[api] {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}", flush=True)

    def _send(self, status: int, payload: dict | None = None, *, body: bytes | None = None, ctype: str = "application/json"):
        data = body if body is not None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype == "application/json" else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _error(self, exc: BackendError):
        self._send(STATUS.get(exc.code, 500), {"error": {"code": exc.code, "message": exc.message}})

    def _body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD:
            raise BackendError("too_large", "File lớn hơn 25 MB.")
        return self.rfile.read(length)

    def _json(self) -> dict:
        try:
            body = json.loads(self._body() or b"{}")
        except ValueError:
            raise BackendError("bad_request", "Body không phải JSON.") from None
        if not isinstance(body, dict):
            raise BackendError("bad_request", "Body phải là JSON object.")
        return body

    def do_GET(self):
        try:
            if self.path == "/api/health":
                return self._send(200, {"ok": True, "label": be.LABEL, "gpu": be.gpu_enabled(),
                                        "budget_usd": float(os.environ.get("VVQA_BUDGET_USD", "2.0"))})
            m = re.fullmatch(r"/api/image/([A-Za-z0-9_-]+)", self.path)
            if m:
                with _IMAGES_LOCK:
                    path = _IMAGES.get(m.group(1))
                if path is None or not path.is_file():
                    raise BackendError("not_found", "Không có ảnh này.")
                ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                return self._send(200, body=path.read_bytes(), ctype=ctype)
            raise BackendError("not_found", f"Không có {self.path}.")
        except BackendError as exc:
            self._error(exc)

    def do_POST(self):
        try:
            if self.path == "/api/ask":
                return self._send(200, ask(self._json()))
            if self.path == "/api/b1":
                return self._send(200, b1(self._json()))
            if self.path == "/api/upload":
                return self._send(200, upload(unquote(self.headers.get("X-Filename") or ""), self._body()))
            raise BackendError("not_found", f"Không có {self.path}.")
        except BackendError as exc:
            self._error(exc)
        except Exception as exc:  # keep the server up; the page shows the message
            self._send(500, {"error": {"code": "internal", "message": f"{type(exc).__name__}: {exc}"}})


def make_server(port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> int:
    try:  # .env first, so VVQA_CROP_MODEL_DIR and friends there count from the start (set variables win)
        be.load_env()
    except be.MissingKeyError:
        pass  # questions report no_api_key; uploads with cached evidence still work
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=int(os.environ.get("VVQA_API_PORT", "8765")))
    args = ap.parse_args()
    server = make_server(args.port)
    print(f"[api] VietVisionQA API on http://127.0.0.1:{args.port} (budget ${os.environ.get('VVQA_BUDGET_USD', '2.0')})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
