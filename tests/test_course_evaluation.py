
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.agent.llm import BudgetExceeded, CallResult
from src.eval.course_evaluation import evidence_support
from src.eval.masking import mask_question
from src.eval.parallel import evaluate
from src.eval.questions import Question
from src.eval.run_config import RunConfig
from src.eval.single_pass import answer


PLAN = {"type": "numeric_lookup", "images_needed": ["vig_1"], "operations": ["lookup"], "answerable": True}
PHOTO = {"image_id": "vig_1", "width": 20, "height": 20, "summary": "A number", "source": {"path": "1.jpg"}, "regions": [
    {"region_id": "vig_1_r01", "bbox": [3, 4, 10, 11], "text": "Hà Nội: 1.234", "kind": "text"},
    {"region_id": "vig_1_r02", "bbox": [8, 9, 12, 12], "text": "Duplicate 1.234", "kind": "text"},
    {"region_id": "vig_1_r03", "bbox": [16, 16, 20, 20], "text": "Hải Phòng: 56", "kind": "text"},
]}


class M2SetupTests(unittest.TestCase):
    def test_single_pass_sends_one_call_without_plan_tools_or_gold(self):
        calls = []
        class Client:
            def chat(self, messages):
                calls.append(messages)
                return CallResult(http=200, finish_reason="stop", message={"content": "1234"})

        run = RunConfig({"system": "B2"}, ["q"], {"answer": "Use evidence."}, "12345678")
        row, trace = answer(Question("q", "1.jpg", "Hà Nội có bao nhiêu?", "1.234"), {"vig_1": PHOTO}, Client(), run)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], {"role": "user", "content": "Hà Nội có bao nhiêu?"})
        self.assertEqual((row["system"], row["plan"], row["tool_calls"]), ("B2", {}, []))
        self.assertEqual(trace["calls"][0]["stage"], "answer")

    def test_support_matches_vietnamese_number_tokens_and_every_operand(self):
        row = {"pred": "1234", "plan": PLAN, "abstained": False, "cited_regions": ["vig_1_r01"], "tool_calls": []}
        self.assertTrue(evidence_support(row, PHOTO)[0])
        row["pred"] = "234"
        self.assertFalse(evidence_support(row, PHOTO)[0])
        row["pred"] = "1290"
        row["tool_calls"] = [{"tool": "calculate", "args": {"expression": "1234 + 56"}, "result": {"value": 1290}}]
        self.assertFalse(evidence_support(row, PHOTO)[0])
        row["cited_regions"].append("vig_1_r03")
        self.assertTrue(evidence_support(row, PHOTO)[0])

    def test_parallel_budget_stop_keeps_results_from_the_inflight_batch(self):
        called = []
        saved = []

        def infer(item):
            called.append(item)
            if item == 0:
                raise BudgetExceeded("test")
            return item

        with self.assertRaises(BudgetExceeded):
            saved.extend(evaluate(range(4), infer, workers=2))
        self.assertEqual(sorted(called), [0, 1])
        self.assertEqual(saved, [1])

    def test_masking_passes_only_redacted_evidence_and_pixels_to_b3(self):
        opts = {"prompts": {"reason": "reason_v2", "plan": "plan_v1"}, "evidence": "perc_v1",
                "model": {"temperature": 0.0}, "max_rounds": 3}
        run = RunConfig(opts, ["q"], {}, "12345678")
        case = {"image_id": "vig_1", "plan": PLAN, "boxes": [(3, 4, 10, 11)], "cited_regions": ["vig_1_r01"]}

        def inspect(*args, **kwargs):
            evidence = kwargs["evidence_override"]["vig_1"]
            self.assertEqual(evidence["summary"], "")
            self.assertEqual([row["region_id"] for row in evidence["regions"]], ["vig_1_r03"])
            with Image.open(Path(kwargs["crop_image_dir"]) / "1.jpg") as image:
                self.assertEqual(image.getpixel((3, 4)), (127, 127, 127))
                self.assertEqual(image.getpixel((10, 11)), (255, 255, 255))
            return {}, {"qid": "q"}

        with (
            patch("src.eval.masking._load_image", return_value=Image.new("RGB", (20, 20), "white")),
            patch("src.eval.masking.run_question", side_effect=inspect),
            patch("src.eval.masking.result_from_reasoning", return_value={}),
        ):
            _, trace = mask_question(case, Question("q", "1.jpg", "How many?", "1234"), {"vig_1": PHOTO},
                                     None, run, None, None)
        self.assertEqual(trace["mask"]["bboxes"], [(3, 4, 10, 11)])
        self.assertEqual(PHOTO["summary"], "A number")


if __name__ == "__main__":
    unittest.main()

