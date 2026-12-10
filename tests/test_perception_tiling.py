"""Regression checks for tile overlap, projection, and the evidence cache."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from src.perception.evidence import PROMPT_VERSION, perceive
from src.perception.tiling import MAX_VIEW_PIXELS, merge_regions, tile_windows


class TileWindowTests(unittest.TestCase):
    def test_image_coverage_for_portrait_landscape_and_square(self):
        for width, height in ((1675, 3871), (3871, 1675), (3500, 3500), (240, 160)):
            with self.subTest(size=(width, height)):
                windows = tile_windows(width, height)
                self.assertEqual((windows[0][0], windows[0][1]), (0, 0))
                self.assertEqual((windows[-1][2], windows[-1][3]), (width, height))
                for left, top, right, bottom in windows:
                    self.assertLessEqual((right - left) * (bottom - top), MAX_VIEW_PIXELS)
                    self.assertLessEqual(max(right - left, bottom - top), 2 * min(right - left, bottom - top))
                for low, high in ((0, 2), (1, 3)):
                    spans = sorted({(box[low], box[high]) for box in windows})
                    self.assertTrue(all(next_start < end for (_, end), (next_start, _) in zip(spans, spans[1:])))

        tall = tile_windows(1675, 3871)
        self.assertEqual(len(tall), 5)
        self.assertTrue(all(box[0] == 0 and box[2] == 1675 for box in tall))
        self.assertEqual(tile_windows(240, 160), [(0, 0, 240, 160)])

    def test_matching_region_is_kept_from_the_interior_view(self):
        boundary = {"kind": "text", "text": "TOTAL 123", "bbox": [20, 81, 70, 100]}
        interior = {"kind": "text", "text": " TOTAL  123 ", "bbox": [20, 4, 70, 22]}
        repeated = {"kind": "text", "text": "TOTAL 123", "bbox": [20, 30, 70, 40]}
        regions = merge_regions(
            [((0, 0, 100, 100), [boundary]), ((0, 80, 100, 180), [interior, repeated])],
            (100, 180),
        )
        self.assertEqual([region["bbox"] for region in regions], [
            [20, 84, 70, 102], [20, 110, 70, 120],
        ])


class TiledEvidenceTests(unittest.TestCase):
    def test_tiled_evidence_uses_original_pixels_and_caches_one_record(self):
        width, height = (1675, 3871)
        source_box = (100, 820, 300, 870)
        image = SimpleNamespace(
            size=(width, height),
            crop=lambda window: SimpleNamespace(
                size=(window[2] - window[0], window[3] - window[1]),
                window=window,
            ),
        )
        load_image = Mock(return_value=image)

        def reply(view, prompt):
            self.assertIn("full visible crop", prompt)
            left, top, right, bottom = view.window
            x0, y0, x1, y1 = source_box
            regions = []
            if left <= x0 < x1 <= right and top <= y0 < y1 <= bottom:
                bbox = [
                    round((value - offset) * 1000 / side)
                    for value, offset, side in zip(source_box, (left, top) * 2, view.size * 2)
                ]
                regions.append({"kind": "text", "text": "TOTAL 123", "bbox_2d": bbox})
            return json.dumps({"summary": "Test document", "regions": regions})

        generate = Mock(side_effect=reply)
        with TemporaryDirectory(prefix="vietvisionqa-tiling-test-") as temp:
            cache_root = Path(temp)
            options = {
                "image_id": "vig_12051", "source_path": "fixture.jpg", "load_image": load_image,
                "generate": generate, "cache_root": cache_root,
            }
            record = perceive(**options)
            self.assertEqual((record["width"], record["height"]), (width, height))
            self.assertEqual(len(record["regions"]), 1)
            self.assertEqual(record["regions"][0]["region_id"], "vig_12051_r01")
            self.assertEqual(record["regions"][0]["bbox"], list(source_box))
            self.assertEqual(record, perceive(**options))
            self.assertEqual(load_image.call_count, 1)
            self.assertEqual(generate.call_count, 5)
            self.assertEqual(len(list((cache_root / PROMPT_VERSION).iterdir())), 1)


    def test_malformed_view_is_split_and_mapped_back_when_recovery_is_enabled(self):
        image_size = (240, 160)
        image = SimpleNamespace(
            size=image_size,
            crop=lambda window: SimpleNamespace(
                size=(window[2] - window[0], window[3] - window[1]),
                window=window,
            ),
        )

        def reply(view, prompt):
            if view.size == image_size:
                return '{"summary": "unterminated'
            regions = []
            if view.window[0] > 0:
                regions = [{"kind": "text", "text": "123", "bbox_2d": [500, 100, 900, 300]}]
            return json.dumps({"summary": "Test crop", "regions": regions})

        generate = Mock(side_effect=reply)
        with TemporaryDirectory(prefix="vietvisionqa-split-view-test-") as temp:
            evidence = perceive(
                image_id="vig_recovery", source_path="fixture.jpg", load_image=lambda: image,
                generate=generate, cache_root=Path(temp), retries=0, split_failed_views=True,
            )
        self.assertEqual(generate.call_count, 3)
        self.assertEqual((evidence["width"], evidence["height"]), image_size)
        self.assertEqual([region["bbox"] for region in evidence["regions"]], [[168, 16, 226, 48]])

if __name__ == "__main__":
    unittest.main()
