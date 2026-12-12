"""T-026 development regressions with scripted model replies and real tool validation."""

import json
import unittest

from test_reasoner import FakeClient, TOOL_CALL, text_reply, tool_reply

from src.agent.llm import CallResult, load_prompt
from src.agent.reasoner import default_tools, reason
from src.eval.run_config import ROOT, load_run
from src.ids import ABSTAIN
from src.tools.calculate import calculate_tool


VERIFY = load_prompt("verify_v1").text
LIST_ITEMS = [
    "chỉ số tổng thể", "nền kinh tế", "chất lượng cuộc sống",
    "thu nhập tiêu chuẩn", "chứng khoán", "lao động",
]


def region(rid, text, bbox, *, kind="text", origin="vlm"):
    return {"region_id": rid, "kind": kind, "bbox": bbox, "text": text, "origin": origin}


def image(image_id, width, height, *regions):
    return {"image_id": image_id, "summary": "", "width": width, "height": height, "regions": regions}


def verdict(supported, reason, *claims):
    return text_reply(json.dumps({
        "supported": supported, "reason": reason,
        "claims": [{"item": item, "region_ids": ids} for item, ids in claims],
    }, ensure_ascii=False))


def plan(image_id, kind, answer_type, *operations):
    return {"images_needed": [image_id], "targets": [], "type": kind, "answer_type": answer_type,
            "operations": list(operations), "answerable": True}


class ScopeVerificationTests(unittest.TestCase):
    def run_case(self, question, case_plan, evidence, replies, **kwargs):
        client = FakeClient(replies)
        result = reason(question, case_plan, evidence, client, verify_text=VERIFY, **kwargs)
        self.assertEqual(client.replies, [])
        return result, client

    def test_44192_list_requires_every_cited_vietnamese_item(self):
        image_id = "vig_4467"
        bbox = [17, 229, 917, 692]
        evidence = image(image_id, 952, 1450, region(f"{image_id}_r03", "", bbox, kind="chart"))
        rid = f"{image_id}_c01"
        answer = ", ".join(LIST_ITEMS)
        crop = ("crop_and_ask", {"image_id": image_id, "bbox": bbox, "question": "Đọc toàn bộ chú giải tiếng Việt."})
        for content, claims, expected in (
            (answer, LIST_ITEMS, answer),
            (answer, LIST_ITEMS[:-1], ABSTAIN),
            (answer.replace("chứng khoán", "health"), LIST_ITEMS[:4] + ["health", "lao động"], ABSTAIN),
        ):
            with self.subTest(content=content, claims=claims):
                crop_box = []

                def crop_tool(args, *, region_id):
                    crop_box.append(args["bbox"])
                    return region(region_id, answer, bbox, kind="chart", origin="crop")

                result, client = self.run_case(
                    "Những yếu tố nào được liệt kê trong chú giải biểu đồ đường?",
                    plan(image_id, "extractive", "list", "lookup"), evidence,
                    [tool_reply(crop), text_reply(f"{content}\ncited_regions: [{rid}]"),
                     verdict(True, "Checked the cited legend.", *((item, [rid]) for item in claims))],
                    tools=default_tools(crop_tool),
                )
                self.assertEqual(result.pred_raw, expected, result.error)
                self.assertEqual(crop_box, [bbox])
                self.assertEqual(result.usage.n_calls, 3)
                self.assertNotIn("tools", client.requests[-1])
                self.assertNotIn("gold", client.requests[-1]["messages"][-1]["content"])

    def test_60170_checks_range_even_after_answer_only_finalization(self):
        image_id, rid = "vig_6355", "vig_6355_r05"
        evidence = image(image_id, 1750, 1908, region(rid, "Thấp từ: 18° - 21°C", [411, 205, 760, 242]))
        p = plan(image_id, "extractive", "number", "lookup")
        question = "Theo dự báo cho Hà Nội, nhiệt độ thấp nhất là bao nhiêu?"
        for answer, check, expected in (
            ("18 °C", verdict(False, "The requested field is a range. The 21°C endpoint is missing."), ABSTAIN),
            ("18° - 21°C", verdict(True, "Both endpoints are in the low-temperature row.", ("18°", [rid]), ("21°C", [rid])),
             "18° - 21°C"),
        ):
            with self.subTest(answer=answer):
                truncated = CallResult(http=200, message={"content": ""}, finish_reason="length")
                result, client = self.run_case(
                    question, p, evidence, [truncated, text_reply(f"{answer}\ncited_regions: [{rid}]"), check],
                    finalize_text=load_prompt("finalize_v1").text,
                )
                self.assertEqual(result.pred_raw, expected, result.error)
                self.assertEqual(result.finalize_trigger, "length")
                self.assertIsNotNone(result.verification_trace)
                self.assertNotIn("tools", client.requests[1])
                self.assertNotIn("tools", client.requests[2])
                self.assertEqual(result.cited_regions, [rid] if expected != ABSTAIN else [])

    def test_16611_rejects_partial_panel_and_checks_the_distinct_item_count(self):
        image_id = "vig_1600"
        bbox = [0, 440, 1572, 2509]
        evidence = image(image_id, 1572, 3543, region(f"{image_id}_r03", "QUYỀN CỦA NGƯỜI TIÊU DÙNG", [523, 440, 1045, 478]))
        rid = f"{image_id}_c01"
        p = plan(image_id, "counting", "number", "filter", "count")
        question = "Có bao nhiêu biểu tượng hình tròn minh họa cho các quyền của người tiêu dùng?"
        coverage = [f"Biểu tượng {index}" for index in range(1, 9)]
        for box, answer, judge, expected in (
            ([665, 495, 904, 845], "3", verdict(False, "The crop only covers a local group."), ABSTAIN),
            (bbox, "8", verdict(True, "The entire rights panel is visible.", *((item, [rid]) for item in coverage)), "8"),
            (bbox, "8", verdict(True, "One label was repeated.", *((item, [rid]) for item in coverage[:-1] + coverage[:1])),
             ABSTAIN),
        ):
            with self.subTest(box=box, answer=answer, expected=expected):
                crop = ("crop_and_ask", {"image_id": image_id, "bbox": box, "question": "Liệt kê các biểu tượng hình tròn."})

                def crop_tool(args, *, region_id):
                    return region(region_id, ", ".join(coverage), box, kind="figure", origin="crop")

                result, client = self.run_case(
                    question, p, evidence, [tool_reply(crop), text_reply(f"{answer}\ncited_regions: [{rid}]"), judge],
                    tools=default_tools(crop_tool),
                )
                self.assertEqual(result.pred_raw, expected, result.error)
                sent = json.loads(client.requests[-1]["messages"][-1]["content"])
                self.assertEqual(sent["tool_calls"][0]["result"]["bbox"], box)

    def test_109613_requires_labeled_operands_and_the_calculated_value(self):
        image_id = "vig_14557"
        bbox = [29, 444, 1116, 998]
        rid = f"{image_id}_c01"
        wrong_rid = f"{image_id}_r04"
        wrong = "39,73 16,21"
        quotes = ["Dưới 5 tuổi, 1990-1993: 51,63 trên 1.000", "Dưới 5 tuổi, 2010-2014: 19,74 trên 1.000"]
        evidence = image(image_id, 1240, 1913, region(wrong_rid, wrong, bbox, kind="chart"))
        p = plan(image_id, "comparison", "number", "lookup", "difference")
        question = "Chênh lệch tuyệt đối của tỷ suất tử vong dưới 5 tuổi giữa hai giai đoạn là bao nhiêu?"
        bad_calc = ("calculate", {"expression": "39.73 - 16.21",
                                  "operands": [{"value": value, "region_id": wrong_rid, "quote": quote}
                                               for value, quote in zip([39.73, 16.21], wrong.split())]})
        crop = ("crop_and_ask", {"image_id": image_id, "bbox": bbox, "question": "Đọc hàng dưới 5 tuổi và hai giai đoạn."})
        good_calc = ("calculate", {"expression": "51.63 - 19.74",
                                   "operands": [{"value": value, "region_id": rid, "quote": quote}
                                                for value, quote in zip([51.63, 19.74], quotes)]})

        def crop_tool(args, *, region_id):
            return region(region_id, " | ".join(quotes), bbox, kind="chart", origin="crop")

        for answer, claims, expected in (
            ("31,89", [("51,63", [rid]), ("19,74", [rid])], "31,89"),
            ("23,52", [("51,63", [rid]), ("19,74", [rid])], ABSTAIN),
            ("31,89", [("51,63", [rid])], ABSTAIN),
        ):
            with self.subTest(answer=answer, claims=claims):
                called = []

                def calculate(args):
                    called.append(args)
                    return calculate_tool(args)

                result, client = self.run_case(
                    question, p, evidence,
                    [tool_reply(bad_calc), tool_reply(crop), tool_reply(good_calc),
                     text_reply(f"{answer}\ncited_regions: [{rid}]"),
                     verdict(True, "Checked the under-five rows.", *claims)],
                    tools={"calculate": calculate, "crop_and_ask": crop_tool},
                )
                self.assertEqual(called, [{"expression": "51.63 - 19.74"}])
                self.assertIn("source label", result.tool_calls[0]["result"]["error"])
                self.assertEqual(result.tool_calls[-1]["result"], {"value": 31.89})
                self.assertEqual(result.pred_raw, expected, result.error)
                self.assertTrue(all(TOOL_CALL.is_valid(entry) for entry in result.tool_calls))
                definitions = {tool["function"]["name"]: tool["function"] for tool in client.requests[0]["tools"]}
                self.assertIn("operands", definitions["calculate"]["parameters"]["required"])

    def test_t026_configs_use_the_same_fixed_plans_and_leave_historical_hash_intact(self):
        baseline = load_run(ROOT / "configs/evidence_verification_baseline.yaml")
        candidate = load_run(ROOT / "configs/evidence_verification.yaml")
        self.assertEqual(baseline.question_ids, ["44192", "60170", "16611", "109613"])
        self.assertEqual(candidate.fixed_plans, baseline.fixed_plans)
        self.assertEqual(candidate.question_ids, baseline.question_ids)
        self.assertEqual(candidate.settings["evidence"], "perc_v1")
        self.assertNotIn("evidence_selection", candidate.settings)
        self.assertNotEqual(candidate.config_hash, baseline.config_hash)
        self.assertEqual(load_run(ROOT / "configs/reasoned_answer_gate_t020.yaml").config_hash, "e6145dda")
