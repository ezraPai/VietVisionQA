"""T-020 formatter (C8): offline, deterministic. One test per format problem found in T-016."""

import unittest

from src.agent.formatter import cleanup, format_answer, is_computed
from src.ids import ABSTAIN
from src.nlp.numbers import extract_numbers


def plan(answer_type="text", unit=None, ops=("lookup",)):
    return {"answer_type": answer_type, "unit": unit, "operations": list(ops)}


SUM = ("lookup", "lookup", "sum")
LIST_UNIT = plan("list", "ca", ("lookup", "sort", "filter"))


class HintTests(unittest.TestCase):
    def test_plain_value_hint_is_removed(self):  # 109934
        self.assertEqual(format_answer("3.201 (=3201)", plan("text")), "3.201")

    def test_hint_in_a_list_and_with_decimals(self):  # 110886
        self.assertEqual(format_answer("1.009 (=1009), 547, 104.793 (=104793)", plan("list")), "1.009, 547, 104.793")
        self.assertEqual(cleanup("46.7 (=46.7) và 2,5 (=2.5)"), "46.7 và 2,5")

    def test_a_note_that_is_not_a_hint_stays(self):
        self.assertEqual(format_answer("Hà Nội (=thủ đô)", plan("text")), "Hà Nội (=thủ đô)")


class UnitTests(unittest.TestCase):
    def test_computed_number_drops_unit(self):  # 102891
        self.assertEqual(format_answer("59422 tấn", plan("number", "tấn", SUM)), "59422")

    def test_computed_number_drops_percent(self):  # 106763, round
        self.assertEqual(format_answer("39%", plan("number", "%", ("lookup", "round"))), "39")

    def test_computed_percent_with_comma(self):  # 106759
        self.assertEqual(format_answer("16,91%", plan("number", "phần trăm", ("lookup", "lookup", "difference"))),
                         "16,91")

    def test_computed_count_drops_unit(self):  # 11093
        self.assertEqual(format_answer("5 năm", plan("number", "năm", ("lookup", "count"))), "5")

    def test_lookup_keeps_unit(self):  # 102888: gold is "~ 59.000 tấn gạo"
        self.assertEqual(format_answer("59.000 tấn", plan("number", "tấn")), "59.000 tấn")
        self.assertEqual(format_answer("~ 59.000 tấn gạo", plan("number", "tấn")), "~ 59.000 tấn gạo")

    def test_lookup_percent_word_becomes_sign(self):
        self.assertEqual(format_answer("36,5 phần trăm", plan("number", "%")), "36,5%")

    def test_computed_drops_approximation_mark(self):
        self.assertEqual(format_answer("~ 120 ca", plan("number", "ca", SUM)), "120")

    def test_restated_question_reduces_to_the_value(self):  # T-016 v1 style
        sentence = "Số lượng gạo được xuất cấp cho các địa phương là 59.000 tấn."
        self.assertEqual(format_answer(sentence, plan("number", "tấn")), "59.000 tấn")
        self.assertEqual(format_answer("Tổng là 59422 tấn.", plan("number", "tấn", SUM)), "59422")

    def test_is_computed(self):
        self.assertTrue(is_computed(plan(ops=("lookup", "round"))))
        self.assertFalse(is_computed(plan(ops=("lookup", "filter", "sort", "compare", "argmax_argmin"))))
        self.assertFalse(is_computed({}))


class DecimalAndThousandsTests(unittest.TestCase):
    def test_decimal_point_becomes_comma(self):  # 106759 in v1
        self.assertEqual(format_answer("16.91", plan("number", None, SUM)), "16,91")
        self.assertEqual(format_answer("145.1%", plan("number", "%", ("lookup", "percent_change"))), "145,1")
        self.assertEqual(format_answer("36.5%", plan("number", "%")), "36,5%")

    def test_single_dot_with_three_digits_is_thousands_and_stays(self):
        self.assertEqual(format_answer("1.234", plan("number")), "1.234")

    def test_comma_decimal_stays(self):
        self.assertEqual(format_answer("31,89", plan("number", None, SUM)), "31,89")

    def test_thousands_dot_removed_for_computed_only(self):
        self.assertEqual(format_answer("59.422", plan("number", None, SUM)), "59422")
        self.assertEqual(format_answer("59.422", plan("number")), "59.422")

    def test_lookup_integer_is_grouped_but_a_year_is_not(self):
        self.assertEqual(format_answer("1250000 ca", plan("number", "ca")), "1.250.000 ca")
        self.assertEqual(format_answer("2020", plan("number")), "2020")
        self.assertEqual(format_answer("278", plan("number")), "278")

    def test_negative_number(self):
        self.assertEqual(format_answer("-2.5%", plan("number", "%", SUM)), "-2,5")


class ListTests(unittest.TestCase):
    def test_labels_and_units_removed_from_a_numeric_list(self):  # 109928
        raw = ("TP. Hồ Chí Minh 1.997, Bình Dương 496, Đồng Nai 189, Cần Thơ 119, Tiền Giang 79, "
               "Đà Nẵng 76, Vĩnh Long 50, Hà Nội 46, Bình Thuận 46, An Giang 17")
        self.assertEqual(format_answer(raw, LIST_UNIT), "1.997, 496, 189, 119, 79, 76, 50, 46, 46, 17")

    def test_units_removed_too(self):
        self.assertEqual(format_answer("1.997 ca, 496 ca", LIST_UNIT), "1.997, 496")

    def test_list_without_plan_unit_keeps_its_labels(self):
        raw = "2 ca tử vong, 2.758 ca mắc mới"
        self.assertEqual(format_answer(raw, plan("list")), raw)

    def test_item_with_two_numbers_leaves_the_list_alone(self):
        raw = "Quận 7 120, Quận 1 80"
        self.assertEqual(format_answer(raw, LIST_UNIT), raw)

    def test_separators_and_bullets(self):
        self.assertEqual(format_answer("ngủ màn; hun khói", plan("list")), "ngủ màn, hun khói")
        self.assertEqual(format_answer("- ngủ màn\n- hun khói", plan("list")), "ngủ màn, hun khói")

    def test_text_list_is_otherwise_untouched(self):
        raw = "Hải Phòng, Đà Nẵng, Cần Thơ"
        self.assertEqual(format_answer(raw, plan("list")), raw)


class CleanupTests(unittest.TestCase):
    def test_markdown(self):
        self.assertEqual(format_answer("**39**", plan("number", None, SUM)), "39")
        self.assertEqual(format_answer("`da`", plan("text")), "da")
        self.assertEqual(format_answer("## Kết luận", plan("text")), "Kết luận")

    def test_only_the_first_line_of_a_text_answer(self):  # 106865 in v1
        self.assertEqual(format_answer("CHỦ ĐỘNG PHÒNG CHỐNG\nGiải thích thêm.", plan("text")), "CHỦ ĐỘNG PHÒNG CHỐNG")

    def test_answer_prefix_and_quotes(self):
        self.assertEqual(format_answer("Đáp án: \"da\"", plan("text")), "da")

    def test_whitespace_and_nfc(self):
        self.assertEqual(format_answer("  Hà   Nội \n", plan("text")), "Hà Nội")
        self.assertEqual(format_answer("Hậ Noi", plan("text")), "Hậ Noi")

    def test_empty_plan_only_cleans(self):  # B1 and B2 have no plan
        self.assertEqual(format_answer("**59422 tấn** (=59422)", {}), "59422 tấn")
        self.assertEqual(format_answer("16.91%", {}), "16.91%")
        self.assertEqual(format_answer("16.91%", None), "16.91%")

    def test_none_gives_empty_string(self):
        self.assertEqual(format_answer(None, plan("number")), "")


class DateAndYesNoTests(unittest.TestCase):
    def test_zero_padding_removed(self):
        self.assertEqual(format_answer("02/11/2021", plan("date")), "2/11/2021")
        self.assertEqual(format_answer("(Số liệu cập nhật đến ngày 02/11/2021)", plan("date")),
                         "(Số liệu cập nhật đến ngày 2/11/2021)")

    def test_iso_and_long_forms(self):
        self.assertEqual(format_answer("2021-11-02", plan("date")), "2/11/2021")
        self.assertEqual(format_answer("ngày 2 tháng 11 năm 2021", plan("date")), "2/11/2021")
        self.assertEqual(format_answer("tháng 6 năm 1990", plan("date")), "6/1990")

    def test_month_year_is_not_misread_as_day_month(self):
        self.assertEqual(format_answer("6/1990", plan("date")), "6/1990")

    def test_a_date_inside_a_text_answer_is_left_alone(self):  # 106756 is text
        self.assertEqual(format_answer("(Số liệu cập nhật đến ngày 2/11/2021)", plan("text")),
                         "(Số liệu cập nhật đến ngày 2/11/2021)")

    def test_yes_no_is_not_remapped(self):  # train golds say "đúng"/"chẵn", rarely "có"
        self.assertEqual(format_answer("Có", plan("yes_no")), "Có")
        self.assertEqual(format_answer("**Đúng**", plan("yes_no")), "Đúng")


class SafetyTests(unittest.TestCase):
    def test_abstain_passes_through(self):
        for p in (plan("number", "tấn", SUM), plan("text"), plan("list", "ca"), {}):
            self.assertEqual(format_answer(ABSTAIN, p), ABSTAIN)
        self.assertEqual(format_answer(f" {ABSTAIN}\n", plan("text")), f" {ABSTAIN}\n")

    def test_unparseable_number_gets_light_cleanup_only(self):
        for raw in ("khoảng 5 đến 7 năm", "Năm 2020 có 5 người", "9-9,5", "không rõ"):
            self.assertEqual(format_answer(f"**{raw}**", plan("number", "năm", SUM)), raw)

    def test_long_sentence_around_the_number_is_not_guessed(self):
        raw = "Có 5 người trong số đó đã được tiêm vaccine ở khu vực phía bắc, và 3 người ở phía nam"
        self.assertEqual(format_answer(raw, plan("number", "người", SUM)), raw)

    def test_numeric_values_never_change(self):
        cases = [
            ("59422 tấn", plan("number", "tấn", SUM)), ("59.000 tấn", plan("number", "tấn")),
            ("16.91 phần trăm", plan("number", "phần trăm", SUM)), ("145.1%", plan("number", "%", SUM)),
            ("36.5%", plan("number", "%")), ("1250000 ca", plan("number", "ca")), ("1.234", plan("number")),
            ("59.422", plan("number", None, SUM)), ("0.5", plan("number")), ("0,125", plan("number", None, SUM)),
            ("1.997 ca, 496 ca", LIST_UNIT), ("TP. Hồ Chí Minh 1.997, Bình Dương 496", LIST_UNIT),
            ("3.201 (=3201)", plan("number", "ca")), ("02/11/2021", plan("date")), ("2021-11-02", plan("date")),
            ("-2.5%", plan("number", "%", SUM)), ("~ 59.000 tấn gạo", plan("number", "tấn")),
        ]
        for raw, p in cases:
            before = extract_numbers(cleanup(raw))
            after = extract_numbers(format_answer(raw, p))
            self.assertEqual(sorted(after), sorted(before), f"{raw!r} -> {format_answer(raw, p)!r}")

    def test_deterministic(self):
        p = plan("number", "tấn", SUM)
        self.assertEqual(format_answer("59422 tấn", p), format_answer("59422 tấn", p))


if __name__ == "__main__":
    unittest.main()
