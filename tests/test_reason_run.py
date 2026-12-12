"""T-016 runner: selection, plan reuse, rough match, summary. No network."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.agent import reason_run
from src.agent.llm import CallResult
from src.agent.reasoner import EvidenceError
from src.agent.reason_run import (questions_from_answers, questions_from_e03, rough_match, run, select_questions,
                                  summarize)
from test_reasoner import EV, PLAN, FakeClient, text_reply, tool_reply


class RoughMatchTests(unittest.TestCase):
    def test_exact_ignores_case_space_and_edge_punctuation(self):
        self.assertTrue(rough_match("  Hà  Nội. ", ["hà nội"])["exact"])
        self.assertFalse(rough_match("Ha Noi", ["Hà Nội"])["exact"])

    def test_contains_and_number(self):
        m = rough_match("Tổng là 3801 ca", ["3.801"])
        self.assertFalse(m["exact"])
        self.assertTrue(m["number"])
        self.assertTrue(rough_match("Tổng là 3.801 ca", ["3.801"])["contains"])

    def test_no_match(self):
        self.assertEqual(rough_match("abc", ["xyz"]), {"exact": False, "contains": False, "number": False})
        self.assertEqual(rough_match(None, ["xyz"]), {"exact": False, "contains": False, "number": False})


def question(qid="1", plan=None):
    q = {"qid": qid, "question": "Tổng số ca của Hà Nội và TP.HCM?", "gold": ["3.801"], "image_ids": ["vig_123"]}
    if plan is not None:
        q["plan"] = plan
    return q


def plan_reply():
    return CallResult(http=200, message={"role": "assistant", "content": json.dumps(PLAN)}, tokens_in=10,
                      tokens_out=5, cost_usd=0.001, latency_s=1.0, provider="X")


class FinalizeRecordTests(unittest.TestCase):
    def cut(self):
        return CallResult(http=200, message={"role": "assistant", "content": None}, finish_reason="length",
                          tokens_in=100, tokens_out=8192, cost_usd=0.01, latency_s=5.0)

    def run_one(self, replies, **kw):
        client = FakeClient(replies)
        with mock.patch.object(reason_run, "load_evidence", return_value={"vig_123": EV}):
            return reason_run.run_question(dict(question(), plan=PLAN, plan_error=None), client,
                                           "reason_v2", "perc_v1", **kw), client

    def test_finalize_record_fields_and_usage_split(self):
        (rec, tr), client = self.run_one([self.cut(), text_reply("3801\ncited_regions: [vig_123_r03]")],
                                         finalize="finalize_v1", finalize_max_tokens=2048)
        self.assertEqual(rec["finalize_trigger"], "length")
        self.assertEqual(rec["prompt_versions"]["finalize"], "finalize_v1")
        self.assertEqual(rec["params"]["finalize_max_tokens"], 2048)
        self.assertEqual((rec["usage"]["finalize"]["tokens_in"], rec["usage"]["finalize"]["n_calls"]), (10, 1))
        self.assertEqual(rec["usage"]["reason"]["n_calls"], 2)
        self.assertEqual(rec["usage"]["total"], rec["usage"]["reason"])  # fallback counted once
        self.assertEqual((rec["pred"], rec["error"]), ("3801", None))
        self.assertEqual(len(tr["calls"]), 2)
        self.assertEqual(client.requests[1]["max_tokens"], 2048)
        self.assertIn("cited_regions", client.requests[1]["messages"][2]["content"])

    def test_off_by_default_leaves_record_unchanged(self):
        (rec, tr), client = self.run_one([self.cut()])
        self.assertNotIn("finalize_trigger", rec)
        self.assertNotIn("finalize", rec["usage"])
        self.assertNotIn("finalize", rec["prompt_versions"])
        self.assertEqual(rec["error"], "no final answer (finish_reason=length)")
        self.assertEqual(len(client.requests), 1)

    def test_prompt_text_from_config_wins(self):
        (rec, _), client = self.run_one([self.cut(), text_reply("x\ncited_regions: [vig_123_r03]")],
                                        finalize="finalize_v1", finalize_max_tokens=10,
                                        prompt_texts={"finalize": "CONFIG TEXT"})
        self.assertTrue(client.requests[1]["messages"][2]["content"].startswith("CONFIG TEXT"))

    def test_e03_adapter_takes_plan_and_gold_and_looks_up_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [{"qid": "7", "question": "q?", "gold": ["a"], "plan": PLAN, "pred": ""},
                    {"qid": "8", "question": "r?", "gold": ["b"], "plan": PLAN, "pred": ""}]
            results = Path(tmp) / "r.jsonl"
            results.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            labels = Path(tmp) / "labels.json"
            labels.write_text(json.dumps({"7": {"answer_source": "x", "image_id": "vig_9"}, "8": {"image_id": "vig_1"}}),
                              encoding="utf-8")
            self.assertEqual(questions_from_e03(results, ["7"], labels), [
                {"qid": "7", "question": "q?", "gold": ["a"], "image_ids": ["vig_9"], "plan": PLAN, "plan_error": None}])
            self.assertEqual(len(questions_from_e03(results, None, labels)), 2)


class RunTests(unittest.TestCase):
    def run_one(self, replies, q):
        client = FakeClient(replies)
        with mock.patch.object(reason_run, "load_evidence", return_value={"vig_123": EV}):
            return reason_run.run_question(q, client, "reason_v1", "perc_v1"), client

    def test_plans_then_reasons_and_logs(self):
        replies = [plan_reply(), tool_reply(("calculate", {"expression": "1234 + 2567"})),
                   text_reply("3801\ncited_regions: [vig_123_r03, nope]")]
        (rec, tr), client = self.run_one(replies, question())
        self.assertEqual(rec["pred_raw"], "3801")
        self.assertEqual(rec["pred"], "3801")
        self.assertEqual(rec["cited_regions"], ["vig_123_r03"])
        self.assertEqual(rec["dropped_citations"], ["nope"])
        self.assertEqual(rec["tool_calls"][0]["result"], {"value": 3801})
        self.assertEqual(rec["n_rounds"], 1)
        self.assertEqual([c["stage"] for c in tr["calls"]], ["plan", "reason"])
        total = rec["usage"]["total"]
        self.assertEqual(total["n_calls"], 3)
        self.assertAlmostEqual(total["cost_usd"], 0.003)
        self.assertEqual(rec["latency_s"], total["latency_s"])
        self.assertEqual(client.requests[0]["temperature"], 0.0)

    def test_pred_is_the_formatted_pred_raw(self):
        # PLAN is a sum with unit "ca": the formatter drops the unit and the plain-value hint.
        (rec, _), _ = self.run_one([text_reply("3.801 ca (=3801)\ncited_regions: [vig_123_r03]")], question(plan=PLAN))
        self.assertEqual(rec["pred_raw"], "3.801 ca (=3801)")
        self.assertEqual(rec["pred"], "3801")

    def test_pred_of_old_records_is_formatted_on_the_fly(self):
        old = {"pred_raw": "59422 tấn", "plan": {**PLAN, "unit": "tấn"}}
        self.assertEqual(reason_run.pred_of(old), "59422")
        self.assertEqual(reason_run.pred_of({"pred_raw": "x", "pred": "kept", "plan": PLAN}), "kept")
        self.assertIsNone(reason_run.pred_of({"pred_raw": None, "plan": PLAN}))
        self.assertEqual(reason_run.pred_of({"pred_raw": "<ABSTAIN>", "plan": None}), "<ABSTAIN>")

    def test_rough_match_uses_the_formatted_answer(self):
        rec = {"pred_raw": "59422 tấn", "plan": {**PLAN, "unit": "tấn"}, "gold": ["59422"], "abstained": False,
               "error": None, "tool_calls": [], "cited_regions": [], "dropped_citations": [], "n_rounds": 0,
               "latency_s": 0.0, "usage": {k: reason_run.EMPTY_USAGE for k in ("plan", "reason", "total")}}
        self.assertEqual(reason_run.stats([rec])["exact"], 1)

    def test_reused_plan_skips_planner(self):
        (rec, tr), client = self.run_one([text_reply("3801\ncited_regions: [vig_123_r03]")], question(plan=PLAN))
        self.assertEqual(len(client.requests), 1)
        self.assertEqual([c["stage"] for c in tr["calls"]], ["reason"])
        self.assertEqual(rec["usage"]["plan"]["cost_usd"], 0)

    def test_unanswerable_plan_abstains_without_a_call(self):
        (rec, _), client = self.run_one([], question(plan={**PLAN, "answerable": False}))
        self.assertTrue(rec["abstained"])
        self.assertEqual(rec["pred_raw"], "<ABSTAIN>")
        self.assertEqual(rec["pred"], "<ABSTAIN>")
        self.assertEqual(client.requests, [])

    def test_plan_failure_is_an_error_record(self):
        bad = CallResult(http=400, error="boom")
        (rec, _), _ = self.run_one([bad], question())
        self.assertIn("plan failed", rec["error"])
        self.assertIsNone(rec["pred_raw"])
        self.assertIsNone(rec["pred"])

    def test_missing_evidence_is_an_error_record(self):
        client = FakeClient([])
        with mock.patch.object(reason_run, "load_evidence", side_effect=EvidenceError("missing")):
            rec, _ = reason_run.run_question(question(plan=PLAN), client, "reason_v1", "perc_v1")
        self.assertEqual(rec["error"], "missing")

    def test_run_writes_answers_and_traces(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(reason_run, "load_evidence",
                                                                       return_value={"vig_123": EV}):
            path = Path(tmp) / "answers_x.jsonl"
            client = FakeClient([text_reply("3801\ncited_regions: [vig_123_r03]")])
            run([question(plan=PLAN)], client, "reason_v1", "perc_v1", path)
            answers = questions_from_answers(path)
            self.assertEqual(answers[0]["plan"], PLAN)
            self.assertEqual(answers[0]["gold"], ["3.801"])
            traces = [json.loads(l) for l in path.with_suffix(".traces.jsonl").read_text("utf-8").splitlines()]
            self.assertEqual([t["qid"] for t in traces], ["1"])


class SelectTests(unittest.TestCase):
    def test_skips_questions_without_valid_evidence(self):
        qs = [{"qid": str(i), "image_ids": [f"vig_{i}"]} for i in range(5)]

        def fake_load(ids, version):
            if ids == ["vig_1"] or ids == ["vig_3"]:
                raise EvidenceError("x")

        with mock.patch.object(reason_run, "load_course_questions", return_value=qs), \
                mock.patch.object(reason_run, "load_evidence", side_effect=fake_load):
            picked, skipped = select_questions(2, "perc_v1")
        self.assertEqual([q["qid"] for q in picked], ["0", "2"])
        self.assertEqual(skipped, ["1"])


class SummaryTests(unittest.TestCase):
    def records(self, prompt):
        with mock.patch.object(reason_run, "load_evidence", return_value={"vig_123": EV}):
            out = []
            for qid, text in (("1", "3801\ncited_regions: [vig_123_r03]"), ("2", "<ABSTAIN>")):
                rec, _ = reason_run.run_question(question(qid, plan=PLAN), FakeClient([text_reply(text)]), prompt,
                                                 "perc_v1")
                out.append(rec)
            return out

    def test_summary_counts_and_comparison(self):
        v1, v2 = self.records("reason_v1"), self.records("reason_v1")
        with mock.patch.object(reason_run, "ERROR_NOTES", Path("does-not-exist")):
            text = summarize([("v1", "a.jsonl", v1), ("v2", "b.jsonl", v2)])
        self.assertIn("| Answered / abstained / errored | 1 / 1 / 0 | 1 / 1 / 0 |", text)
        self.assertIn("1/1", text)  # non-abstained with citations
        self.assertIn("qids: 1, 2", text)
        self.assertIn("v2 pred", text)
        st = reason_run.stats(v1)
        self.assertEqual(st["number"], 1)


if __name__ == "__main__":
    unittest.main()
