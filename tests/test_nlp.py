"""T-013: NLP utils (SPEC C4). No network."""

import unicodedata
import unittest

from src.nlp.match import best_window, fuzzy_contains, fuzzy_match, levenshtein, match_key, similarity
from src.nlp.numbers import extract_numbers, parse_number_token, parse_vi_number
from src.nlp.text import fold, nfc, strip_diacritics


class TextTests(unittest.TestCase):
    def test_nfc(self):
        decomposed = unicodedata.normalize("NFD", "Hà Nội")
        self.assertNotEqual(decomposed, "Hà Nội")
        self.assertEqual(nfc(decomposed), "Hà Nội")

    def test_fold(self):
        self.assertEqual(fold("  Hà   Nội "), "ha noi")
        self.assertEqual(fold("ĐÀ NẴNG"), "da nang")
        self.assertEqual(fold(unicodedata.normalize("NFD", "Tây Nguyên")), "tay nguyen")
        self.assertEqual(strip_diacritics("Đường"), "Duong")


class NumberTests(unittest.TestCase):
    def test_done_when_example(self):
        self.assertEqual(parse_vi_number("1.234,5"), 1234.5)

    def test_conventions_from_course_300_gold(self):
        cases = {
            "1.045": 1045,
            "263.287.066": 263287066,
            "36,15": 36.15,
            "0,001": 0.001,
            "46.7": 46.7,
            "2,116.7": 2116.7,
            "833": 833,
            "-2,5": -2.5,
            "15,93%": 15.93,
            " 3801 ": 3801,
        }
        for text, value in cases.items():
            self.assertEqual(parse_vi_number(text), value, text)

    def test_integers_stay_int(self):
        self.assertIsInstance(parse_vi_number("1.234"), int)
        self.assertIsInstance(parse_vi_number("1.234,0"), int)

    def test_not_a_single_number(self):
        for text in ("16/2", "9-9,5", "abc", "1.2.3", "1,234,567", "1.234.5", "", "2,790 tỷ usd", "1, 2"):
            self.assertIsNone(parse_vi_number(text), text)

    def test_bad_grouping_is_rejected(self):
        self.assertIsNone(parse_number_token("12.34,5"))
        self.assertIsNone(parse_number_token("1.234,5,6"))

    def test_scale_words(self):
        self.assertEqual(parse_vi_number("36,15 tỷ", scale=True), 36_150_000_000)
        self.assertEqual(parse_vi_number("208,8 nghìn tỷ", scale=True), 208_800_000_000_000)
        self.assertEqual(parse_vi_number("1,2 triệu", scale=True), 1_200_000)
        self.assertEqual(parse_vi_number("5 ngàn", scale=True), 5000)
        self.assertIsNone(parse_vi_number("36,15 tỷ"))  # scale words only when asked

    def test_extract_numbers(self):
        self.assertEqual(extract_numbers("1.009, 547, 436"), [1009, 547, 436])
        self.assertEqual(extract_numbers("2.423,3, 611,7"), [2423.3, 611.7])
        self.assertEqual(extract_numbers("≥5% 1 năm, 9-9,5% 1 năm"), [5, 1, 9, 9.5, 1])
        self.assertEqual(extract_numbers("giảm 6,02 usd/thùng, ngày 16/9/2019"), [6.02, 16, 9, 2019])
        self.assertEqual(extract_numbers("Tỉnh | Số ca\nHà Nội | 1.234\nTP.HCM | 2.567"), [1234, 2567])
        self.assertEqual(extract_numbers("208,8 nghìn tỷ đồng", scale=True), [208_800_000_000_000])
        self.assertEqual(extract_numbers("không có số"), [])


class MatchTests(unittest.TestCase):
    def test_done_when_example(self):
        self.assertTrue(fuzzy_match("Ha Noi", "Hà Nội"))

    def test_levenshtein(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertEqual(levenshtein("", "abc"), 3)
        self.assertEqual(levenshtein("abc", "abc"), 0)

    def test_similarity(self):
        self.assertEqual(similarity("TP.HCM", "tp hcm"), 1.0)
        self.assertEqual(match_key("TP.HCM"), "tp hcm")
        self.assertGreaterEqual(similarity("TPHCM", "TP.HCM"), 0.8)
        self.assertLess(similarity("Hà Nội", "Đà Nẵng"), 0.8)
        self.assertEqual(similarity("", ""), 1.0)

    def test_fuzzy_contains(self):
        table = "Tỉnh | Số ca\nHà Nội | 1.234\nTP.HCM | 2.567"
        self.assertTrue(fuzzy_contains(table, "ha noi"))
        self.assertTrue(fuzzy_contains(table, "TP HCM"))
        self.assertTrue(fuzzy_contains(table, "so ca"))
        self.assertTrue(fuzzy_contains(table, "Ha Nooi"))  # one typo
        self.assertFalse(fuzzy_contains(table, "Đà Nẵng"))
        self.assertFalse(fuzzy_contains("Tỉnh cao nhất", "ca"))  # whole words only
        self.assertEqual(best_window(table, "")[0], 0.0)


if __name__ == "__main__":
    unittest.main()
