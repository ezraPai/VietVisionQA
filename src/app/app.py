"""Demo UI harness (C10). Run: VVQA_BACKEND=fake py -3.13 -m src.app.app

UI talks to the backend only through the module chosen by ``select_backend``.
"""
from __future__ import annotations

import importlib
import os

import gradio as gr

from src.app import views
from src.app.errors import BackendError

EMPTY_HINT = "Chọn một ví dụ hoặc tải ảnh/PDF lên."


def select_backend(name: str | None = None):
    """VVQA_BACKEND=fake (default) | real. The real facade is ``src/app/backend.py``."""
    name = (name or os.environ.get("VVQA_BACKEND", "fake")).lower()
    if name == "fake":
        return importlib.import_module("src.app.fake_backend")
    if name == "real":
        return importlib.import_module("src.app.backend")
    raise ValueError(f"VVQA_BACKEND must be fake or real, got {name!r}")


def _gallery(pages: list[dict]) -> list[tuple[str, str]]:
    return [(p["image_path"], p["image_id"] + (f" (trang {p['page'] + 1})" if p["page"] is not None else ""))
            for p in pages]


class Handlers:
    """Event handlers as plain methods so tests can call them without a browser."""

    def __init__(self, backend):
        self.backend = backend

    # ---- S1 outputs: (session, status, gallery, question, load_btn) --------------------------
    @staticmethod
    def _s1(session, status, gallery=None, question=None, busy=False):
        return (session, status,
                gr.update() if gallery is None else gallery,
                gr.update() if question is None else question,
                gr.update(interactive=not busy))

    def on_load_example(self, example_id, session):
        if not example_id:
            yield self._s1(session, views.status_md("error", "Chưa chọn ví dụ."))
            return
        yield self._s1(session, views.status_md("loading", f"Đang tải ví dụ {example_id}…"), busy=True)
        try:
            out = self.backend.load_example(example_id)
        except BackendError as exc:
            yield self._s1(views.empty_session(), views.status_md("error", exc.message), gallery=[], question="")
            return
        new = views.empty_session()
        new.update(source="example", pages=out["pages"], evidence=out["evidence"],
                   question=out["example"]["question"], results=dict(out["results"]))
        yield self._s1(new, views.status_md("ok", f"Đã tải {len(out['pages'])} trang."),
                       gallery=_gallery(new["pages"]), question=new["question"])

    def on_upload(self, files, session):
        if not files:
            yield self.on_clear()
            return
        yield self._s1(session, views.status_md("loading", "Đang đọc file…"), busy=True)
        try:
            pages = self.backend.ingest_files([getattr(f, "name", f) for f in files])
        except BackendError as exc:
            yield self._s1(views.empty_session(), views.status_md("error", exc.message), gallery=[])
            return
        new = views.empty_session()
        new.update(source="upload", pages=pages)
        yield self._s1(new, views.status_md("ok", f"Đã đọc {len(pages)} trang."), gallery=_gallery(pages))

    def on_clear(self):
        return self._s1(views.empty_session(), views.status_md("empty", EMPTY_HINT), gallery=[], question="")

    # ---- S2 outputs: (session, status, answer, overlay, ask_btn) -----------------------------
    @staticmethod
    def _ov(overlay):
        """AnnotatedImage takes None for "no image", not (None, [])."""
        return None if overlay is None or overlay[0] is None else overlay

    def _s2(self, session, status, answer="", overlay=False, busy=False):
        """overlay=False leaves the image as is."""
        return (session, status, answer, gr.update() if overlay is False else self._ov(overlay),
                gr.update(interactive=not busy))

    @staticmethod
    def _overlay(session):
        pages = session["pages"]
        page = pages[session["selected_page"]] if pages else None
        return views.overlay(page, session["evidence"], session["results"]["B3"] and session["results"]["B3"][0])

    def reset_s2(self, session):
        return self._s2(session, views.status_md("empty", "Chưa có câu hỏi."), "Chưa có câu trả lời.", None)

    def show_loaded(self, session):
        """After load_example: show the cached B3 result at once (T-043); no cache -> empty S2."""
        res = session["results"]["B3"]
        if res is None:
            return self.reset_s2(session)
        return self._s2(session, views.status_md("ok", "Kết quả có sẵn từ cache."), views.answer_md(res[0]), self._overlay(session))

    def on_ask(self, question, session):
        question = (question or "").strip()
        if not session["pages"]:
            yield self._s2(session, views.status_md("error", "Chưa có ảnh/PDF. Hãy chọn ví dụ hoặc tải file lên."))
            return
        if not question:
            yield self._s2(session, views.status_md("error", "Chưa nhập câu hỏi."))
            return
        yield self._s2(session, views.status_md("loading", "Đang trả lời (B3)…"), "", busy=True)
        try:
            missing = [p["image_id"] for p in session["pages"] if p["image_id"] not in session["evidence"]]
            evidence = {**session["evidence"], **(self.backend.get_evidence(missing) if missing else {})}
            rec, trace = self.backend.answer(question, session["pages"], "B3")
        except BackendError as exc:
            new = {**session, "question": question, "results": {"B3": None, "B1": None}}
            yield self._s2(new, views.status_md("error", exc.message), "", None)
            return
        new = {**session, "question": question, "evidence": evidence, "results": {"B3": (rec, trace), "B1": None}}
        state = views.record_state(rec)
        msg = rec["error"] if state == "error" else ("Hệ thống từ chối trả lời." if rec["abstained"] else "Đã có câu trả lời.")
        yield self._s2(new, views.status_md(state, msg), views.answer_md(rec), self._overlay(new))

    # ---- T-042 compare outputs: (session, b1_column, b1_status, b1_answer, compare_line) -------
    @staticmethod
    def _cmp(session, on, status, answer="", line=""):
        return session, gr.update(visible=on), status, answer, line

    def on_toggle_compare(self, on, session):
        if not on:  # hide, keep any cached B1 in the session
            yield self._cmp(session, False, gr.update(), gr.update(), gr.update())
            return
        b3 = session["results"]["B3"]
        if b3 is None or not session["question"]:
            yield self._cmp(session, True, views.status_md("empty", "Hãy hỏi B3 trước."), "Chưa có câu trả lời.")
            return
        cached = session["results"]["B1"]
        if cached is None:
            yield self._cmp(session, True, views.status_md("loading", "Đang trả lời (B1)…"), "")
            try:
                cached = self.backend.answer(session["question"], session["pages"], "B1")
            except BackendError as exc:
                yield self._cmp(session, True, views.status_md("error", exc.message), "")
                return
            session = {**session, "results": {**session["results"], "B1": cached}}
        rec = cached[0]
        state = views.record_state(rec)
        yield self._cmp(session, True, views.status_md(state, rec["error"] if state == "error" else "B1 trả lời trực tiếp."),
                        views.answer_md(rec), views.compare_md(rec, b3[0]))

    # ---- T-041 trace outputs: (status, plan, evidence rows, crop rows, calc) -------------------
    @staticmethod
    def trace_loading(session):
        return (views.status_md("loading", "Đang chạy…"), gr.update(), gr.update(), gr.update(), gr.update())

    @staticmethod
    def render_trace(session):
        res = session["results"]["B3"]
        rec = res[0] if res else None
        return (views.trace_message(rec), views.trace_plan(rec), views.trace_evidence_rows(rec, session["evidence"]),
                views.trace_crop_rows(rec), views.trace_calc_md(rec))

    def on_select_page(self, session, evt: gr.SelectData):
        new = {**session, "selected_page": evt.index}
        return new, self._ov(self._overlay(new))


def build_demo(backend) -> gr.Blocks:
    h = Handlers(backend)
    try:
        examples = backend.list_examples()
        init_status = (views.status_md("empty", EMPTY_HINT) if examples
                       else views.status_md("empty", "Chưa có ví dụ nào; hãy tải file lên."))
    except BackendError as exc:
        examples, init_status = [], views.status_md("error", exc.message)
    choices = [(e["title"], e["example_id"]) for e in examples]

    with gr.Blocks(title="VietVisionQA demo harness") as demo:
        session = gr.State(views.empty_session())
        gr.Markdown(f"# VietVisionQA — demo ({getattr(backend, 'LABEL', 'backend')})")
        with gr.Row():
            with gr.Column(scale=1):  # S1 Input
                s1_status = gr.Markdown(init_status)
                example = gr.Dropdown(choices=choices, label="Ví dụ demo", value=None)
                load_btn = gr.Button("Tải ví dụ")
                files = gr.File(label="Ảnh / PDF", file_count="multiple")
                gallery = gr.Gallery(label="Trang / ảnh", columns=3, height=240)
                question = gr.Textbox(label="Câu hỏi", lines=2)
                with gr.Row():
                    ask_btn = gr.Button("Hỏi", variant="primary")
                    clear_btn = gr.Button("Xoá")
            with gr.Column(scale=2):  # S2 Kết quả
                s2_status = gr.Markdown(views.status_md("empty", "Chưa có câu hỏi."))
                answer = gr.Markdown("Chưa có câu trả lời.")
                overlay = gr.AnnotatedImage(label="Vùng bằng chứng được trích dẫn")
                compare = gr.Checkbox(label="So sánh với B1 (trả lời trực tiếp)")
                with gr.Column(visible=False) as b1_col:
                    b1_status = gr.Markdown(views.status_md("empty", "Hãy hỏi B3 trước."))
                    b1_answer = gr.Markdown("Chưa có câu trả lời.")
                    compare_line = gr.Markdown("")
        with gr.Accordion("Trace: plan → evidence → crops → calculation", open=True):  # S3
            trace_status = gr.Markdown(views.status_md("empty", "Chưa có trace."))
            gr.Markdown("**1. Plan**")
            trace_plan = gr.JSON(label="Plan")
            gr.Markdown("**2. Evidence**")
            trace_evidence = gr.Dataframe(headers=["region_id", "kind", "text", "cited"], value=[], interactive=False)
            gr.Markdown("**3. Crops (crop_and_ask)**")
            trace_crops = gr.Dataframe(headers=["region_id", "bbox", "question", "text / error"], value=[], interactive=False)
            gr.Markdown("**4. Calculation**")
            trace_calc = gr.Markdown("Không dùng bước này.")
        s1_out = [session, s1_status, gallery, question, load_btn]
        s2_out = [session, s2_status, answer, overlay, ask_btn]
        cmp_out = [session, b1_col, b1_status, b1_answer, compare_line]
        cmp_in = [compare, session]
        tr_out = [trace_status, trace_plan, trace_evidence, trace_crops, trace_calc]
        load_btn.click(h.on_load_example, [example, session], s1_out).then(h.show_loaded, session, s2_out).then(
            h.render_trace, session, tr_out).then(h.on_toggle_compare, cmp_in, cmp_out)
        files.upload(h.on_upload, [files, session], s1_out).then(h.reset_s2, session, s2_out).then(
            h.render_trace, session, tr_out).then(h.on_toggle_compare, cmp_in, cmp_out)
        files.clear(h.on_clear, None, s1_out).then(h.reset_s2, session, s2_out).then(
            h.render_trace, session, tr_out).then(h.on_toggle_compare, cmp_in, cmp_out)
        clear_btn.click(h.on_clear, None, s1_out).then(h.reset_s2, session, s2_out).then(
            h.render_trace, session, tr_out).then(h.on_toggle_compare, cmp_in, cmp_out).then(lambda: (None, None), None, [files, example])
        for trigger in (ask_btn.click, question.submit):
            trigger(h.trace_loading, session, tr_out).then(h.on_ask, [question, session], s2_out).then(
                h.render_trace, session, tr_out).then(h.on_toggle_compare, cmp_in, cmp_out)
        compare.change(h.on_toggle_compare, cmp_in, cmp_out)
        gallery.select(h.on_select_page, session, [session, overlay])
    return demo


def main() -> None:
    build_demo(select_backend()).launch()


if __name__ == "__main__":
    main()
