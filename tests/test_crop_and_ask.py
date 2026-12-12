"""Regression checks for crop coordinates, model input and reasoner citations."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf
from PIL import Image

from src.agent import reason_run
from src.tools import crop_and_ask
from test_reason_run import question
from test_reasoner import EV, PLAN, TOOL_CALL, FakeClient, text_reply, tool_reply


class CropToolTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.image_path = self.folder / "fixture.png"
        with Image.new("RGB", (120, 80), "white") as image:
            image.paste("red", (30, 10, 60, 30))
            image.save(self.image_path)

    def image_evidence(self):
        return {
            **EV, "width": 120, "height": 80,
            "source": {"type": "image", "path": str(self.image_path), "page": None, "dpi": None},
        }

    def test_image_crop_upscales_pixels_and_preserves_source_bbox(self):
        def answer(image, prompt):
            self.assertEqual(image.size, (60, 40))
            self.assertEqual(image.getpixel((20, 20)), (255, 0, 0))
            self.assertIn("Which place?", prompt)
            return '{"kind":"text","text":" Ha\\u0300 No\\u0323\\u0302i "}'

        crop = crop_and_ask.make_crop_tool({"vig_123": self.image_evidence()}, answer)
        bbox = [30, 10, 60, 30]
        result = crop({"image_id": "vig_123", "bbox": bbox, "question": "Which place?"},
                      region_id="vig_123_c01")
        self.assertEqual(result, {
            "region_id": "vig_123_c01", "kind": "text", "bbox": bbox,
            "text": "H\u00e0 N\u1ed9i", "origin": "crop",
        })

    def test_thin_crop_is_padded_within_the_pixel_budget(self):
        crop = Image.new("RGB", (2500, 1), "red")
        with crop_and_ask._fit_for_model(crop, upscale=True) as view:
            self.assertLessEqual(view.width / view.height, 100)
            self.assertLessEqual(view.width * view.height, crop_and_ask.MAX_CROP_PIXELS)
            self.assertEqual(view.getpixel((view.width // 2, view.height // 2)), (255, 0, 0))

    def test_invalid_or_out_of_bounds_crop_skips_model(self):
        generate = Mock()
        crop = crop_and_ask.make_crop_tool({"vig_123": self.image_evidence()}, generate)
        for bbox in ([60, 10, 30, 30], [30, 10, 121, 30], [-1, 0, 1, 1], [0, 0, True, 10]):
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                crop({"image_id": "vig_123", "bbox": bbox, "question": "Where?"},
                     region_id="vig_123_c01")
        generate.assert_not_called()

    def test_unreadable_crop_returns_an_error_instead_of_a_region(self):
        crop = crop_and_ask.make_crop_tool(
            {"vig_123": self.image_evidence()}, lambda image, prompt: '{"kind":"text","text":""}',
        )
        result = crop({"image_id": "vig_123", "bbox": [30, 10, 60, 30], "question": "Where?"},
                      region_id="vig_123_c01")
        self.assertIn("error", result)
        self.assertNotIn("region_id", result)

    def test_recovery_pads_and_retries_once_with_source_coordinates(self):
        generate = Mock(side_effect=['{"text":""}', '{"kind":"text","text":"42"}'])
        crop = crop_and_ask.make_crop_tool({"vig_123": self.image_evidence()}, generate, recover=True)
        bbox = [0, 10, 20, 30]
        result = crop({"image_id": "vig_123", "bbox": bbox, "question": "Where?"}, region_id="vig_123_c01")
        self.assertEqual(bbox, [0, 10, 20, 30])
        self.assertEqual(result["bbox"], [0, 0, 69, 80])
        self.assertEqual(result["region_id"], "vig_123_c01")
        self.assertEqual(generate.call_count, 2)

    def test_recovery_avoids_retry_after_cuda_oom(self):
        generate = Mock(side_effect=RuntimeError("CUDA out of memory during crop generation"))
        crop = crop_and_ask.make_crop_tool({"vig_123": self.image_evidence()}, generate, recover=True)
        args = {"image_id": "vig_123", "bbox": [0, 10, 20, 30], "question": "Where?"}
        with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
            crop(args, region_id="vig_123_c01")
        generate.assert_called_once()

    def test_pdf_clip_renders_at_400_dpi_in_display_coordinates(self):
        dpi = 144
        target = pymupdf.Rect(30, 20, 80, 49)
        for rotation in (0, 90, 180, 270):
            with self.subTest(rotation=rotation):
                path = self.folder / f"rotated-{rotation}.pdf"
                with pymupdf.open() as doc:
                    doc.new_page()
                    page = doc.new_page(width=260, height=170)
                    page.set_cropbox(pymupdf.Rect(20, 10, 250, 158))
                    page.draw_rect(target, color=None, fill=(1, 0, 0))
                    page.set_rotation(rotation)
                    rendered = page.get_pixmap(dpi=dpi)
                    displayed = target * page.rotation_matrix
                    bbox = list((displayed * (dpi / 72)).irect)
                    actual_400 = page.get_pixmap(clip=displayed, dpi=400)
                    expected_size = actual_400.width, actual_400.height
                    doc.save(path)

                def answer(image, prompt):
                    self.assertEqual(image.size, expected_size)
                    self.assertEqual(image.getpixel((image.width // 2, image.height // 2)), (255, 0, 0))
                    return '{"kind":"figure","text":"red rectangle"}'

                evidence = {
                    **EV, "width": rendered.width, "height": rendered.height,
                    "source": {"type": "pdf", "path": str(path), "page": 1, "dpi": dpi},
                }
                crop = crop_and_ask.make_crop_tool({"vig_123": evidence}, answer)
                result = crop({"image_id": "vig_123", "bbox": bbox, "question": "What is shown?"},
                              region_id="vig_123_c01")
                self.assertEqual(result["bbox"], bbox)
                self.assertEqual(result["origin"], "crop")

    def test_runner_records_and_accepts_the_real_tool_region(self):
        args = {"image_id": "vig_123", "bbox": [30, 10, 60, 30], "question": "What value is visible?"}
        client = FakeClient([
            tool_reply(("crop_and_ask", args)),
            text_reply("42\ncited_regions: [vig_123_c01]"),
        ])
        output = self.folder / "answers.jsonl"
        with patch.object(reason_run, "load_evidence", return_value={"vig_123": self.image_evidence()}):
            records = reason_run.run(
                [question(plan=PLAN)], client, "reason_v2", "perc_v1", output,
                crop_generate=lambda image, prompt: '{"kind":"chart","text":"42"}',
            )
        result = records[0]
        self.assertEqual(result["cited_regions"], ["vig_123_c01"])
        self.assertEqual(result["prompt_versions"]["crop"], "crop_v1")
        self.assertTrue(TOOL_CALL.is_valid(result["tool_calls"][0]))
        trace = json.loads(output.with_suffix(".traces.jsonl").read_bytes())
        messages = trace["calls"][0]["messages"]
        tools = [json.loads(message["content"]) for message in messages if message["role"] == "tool"]
        self.assertEqual(tools, [result["tool_calls"][0]["result"]])

    def test_qwen_generator_is_loaded_only_once_for_two_crops(self):
        reply = Mock(return_value="model reply")
        with patch.object(crop_and_ask, "_load_generator", return_value=reply) as load:
            generate = crop_and_ask.qwen_crop_generator(model_dir=self.folder)
            load.assert_not_called()
            generate("first image", "first prompt")
            generate("second image", "second prompt")
        load.assert_called_once()
        self.assertEqual(reply.call_count, 2)
