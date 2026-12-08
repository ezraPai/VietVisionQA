import re
import unittest

from src import ids


class IdTests(unittest.TestCase):
    def test_examples_from_spec(self):
        self.assertEqual(ids.dataset_image_id("4813.jpg"), "vig_4813")
        self.assertEqual(ids.dataset_image_id("images\\4813.jpg"), "vig_4813")
        self.assertEqual(ids.demo_image_id("receipt01"), "demo_receipt01")
        self.assertEqual(ids.page_image_id("invoice01", 0), "invoice01_p000")
        self.assertEqual(ids.region_id("vig_123", 3), "vig_123_r03")
        self.assertEqual(ids.crop_region_id("vig_123", 1), "vig_123_c01")
        self.assertEqual(ids.crop_region_id("invoice01_p002", 12), "invoice01_p002_c12")

    def test_region_ids_match_schema_pattern(self):
        pattern = re.compile(r"^.+_[rc][0-9]{2,}$")
        for value in (ids.region_id("vig_1", 1), ids.crop_region_id("vig_1", 100)):
            self.assertRegex(value, pattern)

    def test_rejects_bad_input(self):
        for call in (
            lambda: ids.page_image_id("invoice01", -1),
            lambda: ids.region_id("vig_1", 0),
            lambda: ids.crop_region_id("vig_1", True),
            lambda: ids.demo_image_id("my_photo"),
            lambda: ids.page_image_id("", 0),
        ):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
