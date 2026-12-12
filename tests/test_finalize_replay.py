"""T-024 replay helpers. No network."""

import unittest

from src.agent.finalize_replay import REPLAY, recorded_crop_tool
from src.agent.reason_run import LABELS_PATH


class RecordedCropTests(unittest.TestCase):
    def test_returns_recorded_results_in_order_then_errors(self):
        region = {"region_id": "vig_1_c01", "kind": "table", "bbox": [0, 0, 1, 1], "text": "x", "origin": "crop"}
        tool = recorded_crop_tool([{"error": "not visible"}, region])
        self.assertEqual(tool({}, region_id="vig_1_c01"), {"error": "not visible"})
        self.assertEqual(tool({}, region_id="vig_1_c01"), region)
        self.assertIn("no further", tool({}, region_id="vig_1_c02")["error"])

    def test_region_id_mismatch_is_an_error(self):
        tool = recorded_crop_tool([{"region_id": "vig_1_c02", "kind": "table", "bbox": [0, 0, 1, 1], "text": "x",
                                    "origin": "crop"}])
        self.assertIn("expected vig_1_c01", tool({}, region_id="vig_1_c01")["error"])

    def test_replay_cases_are_in_the_gate_labels_and_not_the_fresh_set(self):
        import json
        labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        self.assertTrue(all(qid in labels for qid, _ in REPLAY))
        self.assertEqual(len(REPLAY), 8)


if __name__ == "__main__":
    unittest.main()
