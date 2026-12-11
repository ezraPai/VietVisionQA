"""T-018 checks using rendered PDFs and simulated Qwen replies."""

import json
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import pymupdf

from src.loader.pdf import load_pdf
from src.perception.pdf import perceive_pdf
from src.tools.crop_and_ask import make_crop_tool


DEMO = Path(__file__).resolve().parents[1] / "data/demo"
DIGITAL = DEMO / "invoice-digital.pdf"
SCANNED = DEMO / "invoice-scanned.pdf"


def total_box(page):
    word = max((word for word in page.words if word.text == "1.250.000"), key=lambda word: word.bbox[1])
    currency = next(item for item in page.words if item.line == word.line and item.text == "VND")
    return [
        min(word.bbox[0], currency.bbox[0]) - 4, min(word.bbox[1], currency.bbox[1]) - 4,
        max(word.bbox[2], currency.bbox[2]) + 4, max(word.bbox[3], currency.bbox[3]) + 4,
    ]


def model_reply(box, text):
    return json.dumps({"regions": [{"kind": "text", "bbox_2d": box, "text": text}]})


class PdfEvidenceTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)
        self.cache = self.work / "cache"

    def test_native_words_replace_ocr_before_v2_summary_and_match_the_crop(self):
        page, = load_pdf(DIGITAL)
        self.assertEqual(page.text_layer, "usable")
        width, height = page.image.size
        left, top, right, bottom = total_box(page)
        page.image.close()
        normalized = [
            floor(left * 1000 / width), floor(top * 1000 / height),
            ceil(right * 1000 / width), ceil(bottom * 1000 / height),
        ]

        def reply(image, prompt):
            if image is None:
                self.assertIn("1.250.000 VND", prompt)
                self.assertNotIn("1.250.001 VND", prompt)
                self.assertIn("Footer", prompt)
                return '{"summary":"Payment total is 1.250.000 VND."}'
            return json.dumps({"regions": [
                {"kind": "text", "bbox_2d": normalized, "text": "1.250.001 VND"},
                {"kind": "figure", "bbox_2d": [700, 900, 950, 970], "text": "Footer"},
            ]})

        generate = Mock(side_effect=reply)
        record, = perceive_pdf(DIGITAL, generate=generate, cache_root=self.cache, retries=0)
        self.assertEqual(record["image_id"], "invoice-digital_p000")
        self.assertEqual(record["source"], {
            "type": "pdf", "path": "data/demo/invoice-digital.pdf", "page": 0, "dpi": 144,
        })
        amount, unmatched = record["regions"]
        self.assertEqual((amount["text"], amount["origin"]), ("1.250.000 VND", "pdf_text_layer"))
        self.assertEqual((unmatched["text"], unmatched["origin"]), ("Footer", "vlm"))
        saved = self.cache / "perc_v2/invoice-digital_p000.json"
        self.assertEqual(json.loads(saved.read_bytes()), record)
        self.assertEqual(list(perceive_pdf(DIGITAL, generate=generate, cache_root=self.cache)), [record])
        self.assertEqual(generate.call_count, 2)

        def read_crop(image, prompt):
            self.assertGreater(image.width, amount["bbox"][2] - amount["bbox"][0])
            self.assertLess(image.getextrema()[0][0], 90)
            self.assertIn("What is the total?", prompt)
            return '{"kind":"text","text":"1.250.000 VND"}'

        crop = make_crop_tool({record["image_id"]: record}, read_crop)
        crop_result = crop({
            "image_id": record["image_id"], "bbox": amount["bbox"], "question": "What is the total?",
        }, region_id="invoice-digital_p000_c01")
        self.assertEqual(crop_result["bbox"], amount["bbox"])
        self.assertEqual(crop_result["origin"], "crop")

    def test_scanned_invoice_preserves_vlm_regions(self):
        page, = load_pdf(SCANNED)
        self.assertEqual((page.text_layer, page.words), ("missing", []))
        page.image.close()
        generate = Mock(side_effect=[
            model_reply([600, 550, 920, 640], "1.250.000 VND"),
            '{"summary":"Payment total is 1.250.000 VND."}',
        ])
        record, = perceive_pdf(SCANNED, generate=generate, cache_root=self.cache)
        self.assertEqual(record["source"]["page"], 0)
        self.assertEqual(record["regions"][0]["origin"], "vlm")
        self.assertEqual(record["regions"][0]["text"], "1.250.000 VND")
        self.assertTrue((self.cache / "perc_v2/invoice-scanned_p000.json").is_file())

    def test_garbled_unicode_mapping_keeps_vlm_text(self):
        path = self.work / "garbled.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page(width=200, height=160)
            page.insert_text((30, 52), "DEMO")
            font_xref = page.get_fonts()[0][0]
            cmap = doc.get_new_xref()
            doc.update_object(cmap, "<<>>")
            doc.update_stream(cmap, b"""/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CMapType 2 def
1 begincodespacerange
<00> <FF>
endcodespacerange
4 beginbfchar
<44> <E000>
<45> <E000>
<4D> <E000>
<4F> <E000>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end""")
            doc.xref_set_key(font_xref, "ToUnicode", f"{cmap} 0 R")
            doc.save(path)
        page, = load_pdf(path)
        self.assertEqual(page.text_layer, "garbled")
        self.assertTrue(page.words[0].invalid_count)
        page.image.close()

        generate = Mock(side_effect=[model_reply([100, 150, 450, 410], "DEMO"), '{"summary":"DEMO"}'])
        record, = perceive_pdf(path, generate=generate, cache_root=self.cache)
        self.assertEqual((record["regions"][0]["text"], record["regions"][0]["origin"]), ("DEMO", "vlm"))

    def test_rotated_second_page_has_rendered_pixel_word_boxes(self):
        path = self.work / "rotated.pdf"
        with pymupdf.open() as doc:
            doc.new_page(width=220, height=140)
            page = doc.new_page(width=220, height=140)
            page.set_cropbox(pymupdf.Rect(20, 10, 210, 130))
            page.insert_text((38, 68), "ROTATED", fontsize=16)
            page.set_rotation(90)
            doc.save(path)
        first, second = load_pdf(path)
        self.addCleanup(first.image.close)
        self.addCleanup(second.image.close)
        self.assertEqual((first.image_id, second.image_id), ("rotated_p000", "rotated_p001"))
        self.assertEqual(second.source["page"], 1)
        self.assertEqual(second.image.size, (240, 380))
        word, = second.words
        self.assertEqual(word.text, "ROTATED")
        with second.image.crop(word.bbox) as visible:
            self.assertLess(visible.getextrema()[0][0], 50)


if __name__ == "__main__":
    unittest.main()
