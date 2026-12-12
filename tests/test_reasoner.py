"""C6 reasoner with a scripted fake client. No network."""

import copy
import json
import re
import tempfile
import unittest
from pathlib import Path

from src.agent.api_schema import ROOT, full_validator, load_schemas
from src.agent.llm import BudgetExceeded, CallResult
from src.agent.reasoner import (EvidenceError, TARGETS_V1, annotate_numbers, crop_unavailable, load_evidence,
                                match_targets, parse_final, reason, render_evidence, select_regions)
from src.tools.calculate import calculate_tool

SCHEMAS, REGISTRY = load_schemas()
TOOL_CALL = full_validator(SCHEMAS["tools.schema.json"], REGISTRY)


def spec_evidence() -> dict:
    spec = (ROOT / "SPEC.md").read_text(encoding="utf-8")
    section = spec.split("## 3. Interfaces", 1)[1].split("\n## 4.", 1)[0]
    return json.loads(re.findall(r"```json\n(.*?)\n```", section, re.S)[0])


EV = spec_evidence()
PLAN = {"type": "numeric_aggregation", "images_needed": ["vig_123"], "targets": ["số ca", "Hà Nội", "TP.HCM"],
        "operations": ["lookup", "lookup", "sum"], "answer_type": "number", "unit": "ca", "answerable": True}


def tool_reply(*calls, content=""):
    tcs = [{"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": a if isinstance(a, str) else json.dumps(a)}}
           for i, (n, a) in enumerate(calls)]
    return CallResult(http=200, message={"role": "assistant", "content": content, "tool_calls": tcs},
                      tokens_in=10, tokens_out=5, cost_usd=0.001)


def text_reply(content):
    return CallResult(http=200, message={"role": "assistant", "content": content}, tokens_in=10, tokens_out=5,
                      cost_usd=0.001)


class FakeClient:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def chat(self, messages, **kw):
        self.requests.append({"messages": copy.deepcopy(messages), **kw})
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def run(replies, plan=PLAN, tools=None, **kw):
    client = FakeClient(replies)
    return reason("Tổng số ca của Hà Nội và TP.HCM?", plan, EV, client, tools, **kw), client


class ReasonerTests(unittest.TestCase):
    def test_calculate_call(self):
        r, client = run([tool_reply(("calculate", {"expression": "1234 + 2567"})),
                         text_reply("3.801\ncited_regions: [vig_123_r03]")])
        self.assertEqual(r.pred_raw, "3.801")
        self.assertEqual(r.cited_regions, ["vig_123_r03"])
        self.assertEqual(r.tool_calls, [{"tool": "calculate", "args": {"expression": "1234 + 2567"},
                                         "result": {"value": 3801}}])
        self.assertEqual((r.n_rounds, r.abstained, r.error, r.usage.n_calls), (1, False, None, 2))
        tool_msg = client.requests[1]["messages"][-1]
        self.assertEqual((tool_msg["role"], json.loads(tool_msg["content"])), ("tool", {"value": 3801}))
        self.assertEqual(client.requests[0]["tool_choice"], "auto")
        self.assertEqual({d["function"]["name"] for d in client.requests[0]["tools"]}, {"calculate", "crop_and_ask"})
        for call in r.tool_calls:
            self.assertEqual(list(TOOL_CALL.iter_errors(call)), [])
        self.assertEqual(r.trace["stage"], "reason")
        self.assertEqual(r.trace["messages"][-1]["content"], "3.801\ncited_regions: [vig_123_r03]")

    def test_evidence_in_system_message_with_plain_values(self):
        _, client = run([text_reply("x\ncited_regions: []")])
        system = client.requests[0]["messages"][0]["content"]
        self.assertIn("1.234 (=1234)", system)
        self.assertIn("2.567 (=2567)", system)
        self.assertIn("[vig_123_r03] table", system)
        self.assertIn("matches:", system)

    def test_invalid_argument_logged_as_error(self):
        r, client = run([tool_reply(("calculate", {"expression": ""})),
                         text_reply("?\ncited_regions: []")])
        call = r.tool_calls[0]
        self.assertEqual(call["args"], {"expression": ""})
        self.assertIn("invalid arguments", call["result"]["error"])
        self.assertEqual(json.loads(client.requests[1]["messages"][-1]["content"]), call["result"])
        self.assertEqual(list(TOOL_CALL.iter_errors(call)), [])

    def test_unparsable_arguments_logged(self):
        r, _ = run([tool_reply(("calculate", "{not json")), text_reply("a\ncited_regions: []")])
        self.assertEqual(r.tool_calls[0]["args"], {"_unparsed": "{not json"})
        self.assertIn("error", r.tool_calls[0]["result"])

    def test_extra_property_rejected_and_args_kept(self):
        r, _ = run([tool_reply(("calculate", {"expression": "1+1", "x": 1})), text_reply("a\ncited_regions: []")])
        self.assertEqual(r.tool_calls[0]["args"], {"expression": "1+1", "x": 1})
        self.assertIn("error", r.tool_calls[0]["result"])

    def test_rejected_expression_logged(self):
        r, _ = run([tool_reply(("calculate", {"expression": "__import__('os')"})), text_reply("a\ncited_regions: []")])
        self.assertIn("error", r.tool_calls[0]["result"])

    def test_max_rounds_cutoff(self):
        loop = [tool_reply(("calculate", {"expression": "1+1"}))] * 3
        r, client = run(loop + [text_reply("2\ncited_regions: []")])
        self.assertEqual(r.n_rounds, 3)
        self.assertEqual(len(r.tool_calls), 3)
        self.assertEqual([q["tool_choice"] for q in client.requests], ["auto", "auto", "auto", "none"])
        self.assertEqual((r.pred_raw, r.error), ("2", None))

    def test_max_rounds_param(self):
        r, client = run([tool_reply(("calculate", {"expression": "1+1"})), text_reply("2")], max_rounds=1)
        self.assertEqual([q["tool_choice"] for q in client.requests], ["auto", "none"])

    def test_tool_call_after_none_is_error(self):
        r, _ = run([tool_reply(("calculate", {"expression": "1+1"}))] * 4)
        self.assertIsNotNone(r.error)
        self.assertEqual(r.n_rounds, 3)

    def test_unanswerable_plan_skips_llm(self):
        client = FakeClient([])
        r = reason("q", dict(PLAN, answerable=False), EV, client)
        self.assertEqual((r.pred_raw, r.abstained, r.error), ("<ABSTAIN>", True, None))
        self.assertEqual(client.requests, [])

    def test_model_abstains(self):
        r, _ = run([text_reply("<ABSTAIN>\ncited_regions: []")])
        self.assertEqual((r.pred_raw, r.abstained, r.cited_regions), ("<ABSTAIN>", True, []))

    def test_unknown_citation_dropped(self):
        r, _ = run([text_reply("3.801\ncited_regions: [vig_123_r03, vig_123_r99, vig_123_c01]")])
        self.assertEqual(r.cited_regions, ["vig_123_r03"])
        self.assertEqual(r.dropped_citations, ["vig_123_r99", "vig_123_c01"])

    def test_failed_crop_stops_tools_and_attempts_one_grounded_answer(self):
        attempted = []

        def oom(args, *, region_id):
            attempted.append(args)
            raise RuntimeError("CUDA out of memory during crop model loading")

        crop = ("crop_and_ask", {"image_id": "vig_123", "bbox": [1, 1, 10, 10], "question": "What is visible?"})
        r, client = run([
            tool_reply(crop, crop), text_reply("42\ncited_regions: [vig_123_r03]"),
        ], tools={"crop_and_ask": oom}, stop_after_crop_failure=True)
        self.assertEqual(len(attempted), 1)
        self.assertIn("CUDA out of memory", r.tool_calls[0]["result"]["error"])
        self.assertIn("skipped", r.tool_calls[1]["result"]["error"])
        self.assertTrue(all(TOOL_CALL.is_valid(entry) for entry in r.tool_calls))
        self.assertEqual(r.pred_raw, "42")
        self.assertEqual(r.cited_regions, ["vig_123_r03"])
        self.assertEqual(len(client.requests), 2)
        self.assertNotIn("tools", client.requests[-1])
        self.assertNotIn("tool_choice", client.requests[-1])
        self.assertEqual([msg["role"] for msg in client.requests[-1]["messages"]], ["system", "user", "user"])
        self.assertEqual(r.fallback_trace["messages"][:-1], client.requests[-1]["messages"])

    def test_crop_fallback_abstains_if_no_answer_or_valid_citation(self):
        crop = ("crop_and_ask", {"image_id": "vig_123", "bbox": [1, 1, 10, 10], "question": "What is visible?"})
        for reply in (text_reply("guess"), CallResult(http=200, finish_reason="length"), tool_reply(crop)):
            with self.subTest(reply=reply):
                r, _ = run([tool_reply(crop), reply], stop_after_crop_failure=True)
                self.assertEqual(r.pred_raw, "<ABSTAIN>")
                self.assertTrue(r.abstained)
                self.assertEqual(r.cited_regions, [])
                if reply.finish_reason == "length":
                    self.assertIn("finish_reason=length", r.error)

    def test_stub_crop_error(self):
        args = {"image_id": "vig_123", "bbox": [112, 1180, 1540, 1310], "question": "Số ca của TP.HCM?"}
        r, _ = run([tool_reply(("crop_and_ask", args)), text_reply("a\ncited_regions: [vig_123_c01]")])
        self.assertEqual(r.tool_calls, [{"tool": "crop_and_ask", "args": args,
                                         "result": {"error": "crop_and_ask is not available yet"}}])
        self.assertEqual(r.cited_regions, [])  # a failed crop creates no region
        self.assertEqual(r.dropped_citations, ["vig_123_c01"])
        self.assertEqual(list(TOOL_CALL.iter_errors(r.tool_calls[0])), [])

    def test_pluggable_crop_and_numbering(self):
        seen = []

        def crop(args, region_id=None):
            seen.append(region_id)
            return {"region_id": region_id, "kind": "table", "bbox": args["bbox"], "text": "TP.HCM | 2.567",
                    "origin": "crop"}

        args = {"image_id": "vig_123", "bbox": [112, 1180, 1540, 1310], "question": "q"}
        r, _ = run([tool_reply(("crop_and_ask", args), ("crop_and_ask", args)),
                    text_reply("2567\ncited_regions: [vig_123_c02, vig_123_r03]")],
                   tools={"calculate": calculate_tool, "crop_and_ask": crop})
        self.assertEqual(seen, ["vig_123_c01", "vig_123_c02"])
        self.assertEqual(r.cited_regions, ["vig_123_c02", "vig_123_r03"])
        for call in r.tool_calls:
            self.assertEqual(list(TOOL_CALL.iter_errors(call)), [])

    def test_crop_unknown_image_and_bad_bbox(self):
        bad_image = {"image_id": "vig_999", "bbox": [0, 0, 1, 1], "question": "q"}
        bad_bbox = {"image_id": "vig_123", "bbox": [0, 0, 1], "question": "q"}
        r, _ = run([tool_reply(("crop_and_ask", bad_image), ("crop_and_ask", bad_bbox)), text_reply("a")])
        self.assertTrue(all("error" in c["result"] for c in r.tool_calls))
        self.assertIn("unknown image_id", r.tool_calls[0]["result"]["error"])

    def test_tool_ablation_hides_definition(self):
        _, client = run([text_reply("a")], tools={"calculate": calculate_tool})
        self.assertEqual([d["function"]["name"] for d in client.requests[0]["tools"]], ["calculate"])

    def test_tool_exception_becomes_error(self):
        def boom(args, region_id=None):
            raise RuntimeError("kaboom")

        args = {"image_id": "vig_123", "bbox": [0, 0, 1, 1], "question": "q"}
        r, _ = run([tool_reply(("crop_and_ask", args)), text_reply("a")],
                   tools={"calculate": calculate_tool, "crop_and_ask": boom})
        self.assertIn("kaboom", r.tool_calls[0]["result"]["error"])

    def test_pred_raw_not_formatted(self):
        r, _ = run([text_reply("**3.801 ca**\ncited_regions: ['vig_123_r03']")])
        self.assertEqual(r.pred_raw, "**3.801 ca**")
        self.assertEqual(r.cited_regions, ["vig_123_r03"])

    def test_no_content_reports_finish_reason(self):
        cut = CallResult(http=200, message={"role": "assistant", "content": None}, finish_reason="length")
        r, _ = run([cut])
        self.assertEqual(r.error, "no final answer (finish_reason=length)")
        self.assertIsNone(r.pred_raw)

    def test_http_error_and_budget(self):
        r, _ = run([CallResult(http=500, error="boom")])
        self.assertIn("500", r.error)
        self.assertIsNone(r.pred_raw)
        with self.assertRaises(BudgetExceeded):
            run([BudgetExceeded("stop")])

    def test_reasoning_details_passed_back(self):
        first = tool_reply(("calculate", {"expression": "1+1"}))
        first.message["reasoning_details"] = [{"type": "reasoning.text", "text": "t"}]
        _, client = run([first, text_reply("2")])
        self.assertEqual(client.requests[1]["messages"][-2]["reasoning_details"], [{"type": "reasoning.text", "text": "t"}])


FINALIZE = "FINALIZE: answer now from the evidence shown."
CALC = ("calculate", {"expression": "1234 + 2567"})


def cut():
    return CallResult(http=200, message={"role": "assistant", "content": None}, finish_reason="length",
                      tokens_in=100, tokens_out=8192, cost_usd=0.01)


class FinalizeTests(unittest.TestCase):
    """T-024: one bounded answer-only call after a truncated reply or a tool request at the final step."""

    def finalized(self, replies, **kw):
        return run(replies, finalize_text=FINALIZE, finalize_max_tokens=1234, **kw)

    def assert_answer_only(self, request):
        self.assertNotIn("tools", request)
        self.assertNotIn("tool_choice", request)
        self.assertEqual(request["max_tokens"], 1234)

    def test_truncated_first_call_then_fallback_answers(self):
        r, client = self.finalized([cut(), text_reply("3.801\ncited_regions: [vig_123_r03]")], max_tokens=8192)
        self.assertEqual((r.pred_raw, r.cited_regions, r.error, r.abstained), ("3.801", ["vig_123_r03"], None, False))
        self.assertEqual(r.finalize_trigger, "length")
        self.assertEqual(len(client.requests), 2)
        self.assertEqual(client.requests[0]["max_tokens"], 8192)
        self.assertIn("tools", client.requests[0])
        self.assert_answer_only(client.requests[1])
        sent = client.requests[1]["messages"]
        self.assertEqual([m["role"] for m in sent], ["system", "user", "user"])
        self.assertTrue(sent[2]["content"].startswith(FINALIZE))
        self.assertEqual(r.fallback_trace["messages"][:-1], sent)
        self.assertEqual((r.fallback_usage.n_calls, r.fallback_usage.tokens_in, r.usage.n_calls), (1, 10, 2))

    def test_tool_call_at_final_step_then_fallback_answers(self):
        loop = [tool_reply(CALC)] * 3 + [tool_reply(("calculate", {"expression": "1+1"}))]
        r, client = self.finalized(loop + [text_reply("3.801\ncited_regions: [vig_123_r03]")])
        self.assertEqual((r.pred_raw, r.cited_regions, r.error), ("3.801", ["vig_123_r03"], None))
        self.assertEqual(r.finalize_trigger, "tool_call")
        self.assertEqual(len(client.requests), 5)
        self.assertEqual(client.requests[3]["tool_choice"], "none")
        self.assert_answer_only(client.requests[4])
        sent = client.requests[4]["messages"]
        self.assertEqual([m["role"] for m in sent], ["system", "user", "user"])  # no earlier assistant turns
        self.assertIn('{"value": 3801}', sent[2]["content"])

    def test_tool_call_written_as_text_then_fallback_answers(self):
        leaked = "<tool_call>\n<function=crop_and_ask>\n<parameter=image_id>\nvig_123\n</parameter>\n</function>\n</tool_call>"
        loop = [tool_reply(CALC)] * 3 + [text_reply(leaked)]
        r, client = self.finalized(loop + [text_reply("3.801\ncited_regions: [vig_123_r03]")])
        self.assertEqual((r.pred_raw, r.cited_regions, r.error), ("3.801", ["vig_123_r03"], None))
        self.assertEqual(r.finalize_trigger, "tool_call")
        self.assertEqual(len(client.requests), 5)
        self.assert_answer_only(client.requests[4])
        r, client = run(loop)  # finalize off: unchanged, the text is the answer
        self.assertEqual((r.finalize_trigger, len(client.requests)), (None, 4))

    def test_fallback_failures_abstain_with_stable_cause(self):
        for reply, cause in ((cut(), "finalize: length"), (tool_reply(CALC), "finalize: tool_call"),
                             (CallResult(http=500, error="boom"), "finalize: http 500: boom")):
            with self.subTest(cause=cause):
                r, client = self.finalized([cut(), reply])
                self.assertEqual((r.pred_raw, r.abstained, r.cited_regions), ("<ABSTAIN>", True, []))
                self.assertEqual(r.error, cause)
                self.assertEqual(len(client.requests), 2)  # never a second extra call
                self.assertIsNotNone(r.fallback_trace)

    def test_fallback_without_valid_citation_abstains(self):
        for content in ("3.801", "<ABSTAIN>", "3.801\ncited_regions: [vig_123_r99]"):
            with self.subTest(content=content):
                r, _ = self.finalized([cut(), text_reply(content)])
                self.assertEqual((r.pred_raw, r.abstained, r.cited_regions, r.error), ("<ABSTAIN>", True, [], None))

    def test_normal_path_makes_no_extra_call(self):
        r, client = self.finalized([text_reply("3.801\ncited_regions: [vig_123_r03]")])
        self.assertEqual((r.pred_raw, r.error, r.finalize_trigger), ("3.801", None, None))
        self.assertEqual(len(client.requests), 1)
        self.assertIsNone(r.fallback_trace)
        self.assertIsNone(r.fallback_usage)

    def test_truncated_reply_with_final_line_is_not_refinalized(self):
        done = CallResult(http=200, message={"role": "assistant", "content": "3.801\ncited_regions: [vig_123_r03]"},
                          finish_reason="length")
        r, client = self.finalized([done])
        self.assertEqual((r.pred_raw, len(client.requests)), ("3.801", 1))

    def test_off_by_default_keeps_old_errors(self):
        r, client = run([cut()])
        self.assertEqual((r.error, len(client.requests)), ("no final answer (finish_reason=length)", 1))
        r, _ = run([tool_reply(CALC)] * 4)
        self.assertEqual(r.error, "model still called tools after the final tool_choice=none request")

    def test_crop_failure_uses_the_same_helper(self):
        crop = ("crop_and_ask", {"image_id": "vig_123", "bbox": [1, 1, 10, 10], "question": "q"})
        r, client = self.finalized([tool_reply(crop), text_reply("42\ncited_regions: [vig_123_r03]")],
                                   stop_after_crop_failure=True)
        self.assertEqual((r.pred_raw, r.finalize_trigger, len(client.requests)), ("42", "crop", 2))
        self.assertIn("Crop recovery failed", client.requests[1]["messages"][2]["content"])
        self.assertNotIn("max_tokens", client.requests[1])  # T-023 behaviour unchanged


class EvidenceTests(unittest.TestCase):
    def test_load_and_prompt_version_param(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "perc_v2"
            d.mkdir()
            (d / "vig_123.json").write_text(json.dumps(EV, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(load_evidence(["vig_123"], "perc_v2", Path(tmp))["vig_123"]["summary"], EV["summary"])
            with self.assertRaises(EvidenceError) as ctx:
                load_evidence(["vig_123"], "perc_v1", Path(tmp))
            self.assertIn("perc_v1", str(ctx.exception))
            self.assertIn("not found", str(ctx.exception))

    def test_invalid_and_mismatched(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "perc_v1"
            d.mkdir()
            (d / "vig_123.json").write_text('{"image_id": "vig_123"}', encoding="utf-8")
            (d / "vig_124.json").write_text(json.dumps(EV), encoding="utf-8")
            (d / "vig_125.json").write_text("{broken", encoding="utf-8")
            for image_id in ("vig_123", "vig_124", "vig_125"):
                with self.assertRaises(EvidenceError):
                    load_evidence([image_id], "perc_v1", Path(tmp))

    def test_annotate_numbers(self):
        self.assertEqual(annotate_numbers("Hà Nội | 1.234"), "Hà Nội | 1.234 (=1234)")
        self.assertEqual(annotate_numbers("36,15 tỷ"), "36,15 (=36.15) tỷ")
        self.assertEqual(annotate_numbers("46.7 và 845 và 2023"), "46.7 và 845 và 2023")
        self.assertEqual(annotate_numbers("29.01.2023"), "29.01.2023")
        self.assertEqual(annotate_numbers("1.234,5"), "1.234,5 (=1234.5)")

    def test_match_targets_ignores_diacritics(self):
        found = match_targets(EV["regions"], ["ha noi", "Bình Dương"])
        self.assertEqual(found, {"vig_123_r03": ["ha noi"]})
        self.assertIn("matches: ha noi", render_evidence({"vig_123": EV}, ["ha noi"]))

    def test_parse_final(self):
        self.assertEqual(parse_final("42\ncited_regions: [a_r01, \"b_r02\"]"), ("42", ["a_r01", "b_r02"]))
        self.assertEqual(parse_final("only answer"), ("only answer", []))
        self.assertEqual(crop_unavailable({}), {"error": "crop_and_ask is not available yet"})


# --------------------------------------------------------------------------- T-025 evidence selection

def synth(regions, width=1000, height=5000, summary="Bản tin về các tỉnh"):
    return {"image_id": "syn_1", "source": {"type": "image", "path": "x.jpg", "page": None, "dpi": None},
            "width": width, "height": height, "summary": summary, "model": "m", "prompt_version": "perc_v1",
            "regions": [{"region_id": f"syn_1_r{i:02d}", "kind": kind, "bbox": bbox, "text": text, "origin": "vlm"}
                        for i, (kind, bbox, text) in enumerate(regions, 1)]}


def filler(n, y0, x0=0, x1=1000, tag="Đoạn"):
    """Unrelated text blocks stacked below ``y0``, far from everything else."""
    return [("text", [x0, y0 + 120 * i, x1, y0 + 120 * i + 60], f"{tag} {i} " + "chữ " * 60) for i in range(n)]


SEL_PLAN = {"type": "extractive", "images_needed": ["syn_1"], "targets": ["địa điểm"], "operations": ["lookup"],
            "answer_type": "text", "unit": None, "answerable": True}
LIST_PLAN = dict(SEL_PLAN, answer_type="list", targets=["địa điểm", "Cà Mau"])
NOTE = re.compile(r"^note: (\d+) of (\d+) regions omitted", re.M)


def selected(ev, plan, question="Địa điểm nào?"):
    info = {}
    text = render_evidence({"syn_1": ev}, plan["targets"], selection="targets_v1", plan=plan, question=question,
                           info_out=info)
    return text, info["syn_1"]


def ids(text):
    return re.findall(r"^\[(syn_1_[rc]\d+)\]", text, re.M)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        # items far apart (400 px, the neighbour gap is about 150 px): only the list rule can keep them all
        self.items = [("text", [100, 200 + 400 * i, 600, 250 + 400 * i], f"Tỉnh số {i}" + (" Cà Mau" if i == 3 else ""))
                      for i in range(6)]
        self.regions = [("title", [0, 0, 1000, 150], "Danh sách địa điểm"), *self.items, *filler(40, 2800)]

    def test_list_question_keeps_every_item(self):
        ev = synth(self.regions)
        text, info = selected(ev, LIST_PLAN, "Kể tên các địa điểm?")
        self.assertEqual(info["mode"], "selected")
        for i in range(6):
            self.assertIn(f"Tỉnh số {i}", text)
        self.assertGreater(info["n_omitted"], 20)
        self.assertNotIn("Đoạn 39", text)
        single, _ = selected(ev, dict(LIST_PLAN, answer_type="text"), "Địa điểm ở đâu?")  # no list scope: neighbours only
        self.assertNotIn("Tỉnh số 5", single)
        self.assertIn("Tỉnh số 3 Cà Mau", single)

    def test_range_question_keeps_both_endpoints(self):
        regions = [("title", [0, 0, 1000, 150], "Nhiệt độ"), ("text", [100, 200, 500, 260], "Thấp nhất 18°C"),
                   ("text", [100, 270, 500, 330], "Cao nhất 21°C"), ("text", [100, 340, 500, 400], "Hà Nội"),
                   *filler(40, 1500)]
        plan = dict(SEL_PLAN, targets=["Hà Nội", "nhiệt độ"], answer_type="text")
        text, info = selected(synth(regions), plan, "Nhiệt độ từ bao nhiêu đến bao nhiêu ở Hà Nội?")
        self.assertEqual(info["mode"], "selected")
        self.assertIn("18°C", text)
        self.assertIn("21°C", text)

    def test_empty_chart_region_kept_as_header(self):
        regions = [("title", [0, 0, 1000, 150], "Địa điểm"), ("chart", [100, 2500, 900, 2900], ""),
                   ("text", [100, 200, 500, 260], "Địa điểm A"), ("text", [100, 270, 500, 330], "Địa điểm B"),
                   *filler(40, 400)]
        text, info = selected(synth(regions), SEL_PLAN)
        self.assertEqual(info["mode"], "selected")
        self.assertIn("[syn_1_r02] chart bbox=[100, 2500, 900, 2900]", text)
        self.assertNotIn("Đoạn 39", text)

    def test_weak_match_falls_back_to_full(self):
        ev = synth([*self.regions])
        plan = dict(SEL_PLAN, targets=["không có trong ảnh"])
        text, info = selected(ev, plan)
        self.assertEqual((info["mode"], info["reason"], info["n_omitted"]), ("full", "weak_match", 0))
        self.assertEqual(text, render_evidence({"syn_1": ev}, plan["targets"]))
        self.assertNotIn("omitted", text)

    def test_short_evidence_falls_back_to_full(self):
        ev = synth([("title", [0, 0, 100, 50], "Địa điểm"), ("text", [0, 60, 100, 110], "Địa điểm A")])
        self.assertEqual(selected(ev, SEL_PLAN)[1]["reason"], "short")

    def test_region_ids_unchanged_and_note(self):
        ev = synth(self.regions)
        text, info = selected(ev, LIST_PLAN, "Kể tên các địa điểm?")
        original = [r["region_id"] for r in ev["regions"]]
        shown = ids(text)
        self.assertEqual(shown, [i for i in original if i in shown])  # same IDs, same order
        self.assertLess(len(shown), len(original))
        m = NOTE.search(text)
        self.assertEqual((int(m.group(1)), int(m.group(2))), (info["n_omitted"], len(original)))
        self.assertIn("crop_and_ask can read any area of this image (1000x5000 px)", text)
        self.assertEqual(info["n_omitted"], len(original) - len(shown))

    def test_selection_off_is_byte_identical(self):
        golden = ("image_id: vig_123 (1654x2339 px)\nsummary: Infographic on 2023 dengue cases by province\n"
                  "[vig_123_r03] table bbox=[112, 840, 1540, 1310] matches: ha noi\n"
                  "Tỉnh | Số ca\nHà Nội | 1.234 (=1234)\nTP.HCM | 2.567 (=2567)")
        self.assertEqual(render_evidence({"vig_123": EV}, ["ha noi"]), golden)
        self.assertEqual(render_evidence({"vig_123": EV}, ["ha noi"], selection=None), golden)
        ev = synth(self.regions)
        self.assertEqual(render_evidence({"syn_1": ev}, ["địa điểm"]),
                         render_evidence({"syn_1": ev}, ["địa điểm"], selection=None, plan=LIST_PLAN, question="q"))
        client = FakeClient([text_reply("x\ncited_regions: []")])
        reason("q", dict(PLAN, targets=["ha noi"]), EV, client)
        system = client.requests[0]["messages"][0]["content"]
        self.assertTrue(system.endswith("\n" + golden))
        flagged = FakeClient([text_reply("x\ncited_regions: []")])
        reason("q", dict(PLAN, targets=["ha noi"]), EV, flagged, evidence_selection=None)
        self.assertEqual(flagged.requests[0]["messages"], client.requests[0]["messages"])

    def test_unknown_selection_rejected_and_reason_records_info(self):
        with self.assertRaises(ValueError):
            render_evidence({"syn_1": synth(self.regions)}, [], selection="nope")
        ev = synth(self.regions)
        client = FakeClient([text_reply("Tỉnh số 1\ncited_regions: [syn_1_r03]")])
        r = reason("Kể tên các địa điểm?", LIST_PLAN, ev, client, evidence_selection="targets_v1")
        self.assertEqual(r.evidence_selection["syn_1"]["mode"], "selected")
        self.assertEqual(r.cited_regions, ["syn_1_r03"])
        omitted = next(rid for rid in (x["region_id"] for x in ev["regions"]) if rid not in client.requests[0]["messages"][0]["content"])
        client2 = FakeClient([text_reply(f"x\ncited_regions: [{omitted}]")])
        r2 = reason("Kể tên các địa điểm?", LIST_PLAN, ev, client2, evidence_selection="targets_v1")
        self.assertEqual(r2.cited_regions, [omitted])  # citing an omitted region is still valid
        self.assertEqual(TARGETS_V1["min_matches"], 2)
        self.assertIsNone(select_regions(ev, dict(LIST_PLAN, targets=["xyz"]), "q")[0])


if __name__ == "__main__":
    unittest.main()
