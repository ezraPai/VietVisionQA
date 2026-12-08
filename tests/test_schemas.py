"""Validate the schemas in schemas/ and the examples in SPEC 3."""

import copy
import json
import re
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource


ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = {
    path.name: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "schemas").glob("*.schema.json"))
}
REGISTRY = Registry().with_resources(
    (name, Resource.from_contents(schema)) for name, schema in SCHEMAS.items()
)


def validator(name: str) -> Draft202012Validator:
    return Draft202012Validator(SCHEMAS[name], registry=REGISTRY)


def spec_examples() -> list[dict]:
    """JSON blocks in SPEC section 3, in order: evidence, plan, result."""
    spec = (ROOT / "SPEC.md").read_text(encoding="utf-8")
    section = spec.split("## 3. Interfaces", 1)[1].split("\n## 4.", 1)[0]
    return [json.loads(block) for block in re.findall(r"```json\n(.*?)\n```", section, re.S)]


EVIDENCE, PLAN, RESULT = spec_examples()


class SchemaTestCase(unittest.TestCase):
    def assertValid(self, name, instance):
        errors = [e.message for e in validator(name).iter_errors(instance)]
        self.assertEqual(errors, [], f"{name} rejected a valid instance")

    def assertInvalid(self, name, instance):
        self.assertFalse(validator(name).is_valid(instance), f"{name} accepted an invalid instance")


class MetaschemaTests(SchemaTestCase):
    def test_all_schemas_are_valid_draft_2020_12(self):
        self.assertEqual(
            sorted(SCHEMAS),
            ["evidence.schema.json", "plan.schema.json", "result.schema.json", "tools.schema.json"],
        )
        for schema in SCHEMAS.values():
            Draft202012Validator.check_schema(schema)


class SpecExampleTests(SchemaTestCase):
    def test_spec_examples_validate(self):
        self.assertValid("evidence.schema.json", EVIDENCE)
        self.assertValid("plan.schema.json", PLAN)
        self.assertValid("result.schema.json", RESULT)

    def test_t003_evidence_validates(self):
        path = ROOT / "results" / "qwan3_vl_smoke_output" / "evidence.json"
        self.assertValid("evidence.schema.json", json.loads(path.read_text(encoding="utf-8")))


class EvidenceTests(SchemaTestCase):
    def test_pdf_page_needs_page_and_dpi(self):
        evidence = copy.deepcopy(EVIDENCE)
        evidence["source"] = {"type": "pdf", "path": "a.pdf", "page": None, "dpi": None}
        self.assertInvalid("evidence.schema.json", evidence)
        evidence["source"].update(page=0, dpi=200)
        self.assertValid("evidence.schema.json", evidence)

    def test_region_id_follows_convention(self):
        evidence = copy.deepcopy(EVIDENCE)
        evidence["regions"][0]["region_id"] = "region3"
        self.assertInvalid("evidence.schema.json", evidence)


class PlanTests(SchemaTestCase):
    def test_operations_come_from_the_fixed_list(self):
        plan = copy.deepcopy(PLAN)
        plan["operations"] = ["filter", "count", "round", "other"]
        self.assertValid("plan.schema.json", plan)
        for bad in (["add"], ["banana"], ["Sum"]):
            plan["operations"] = bad
            self.assertInvalid("plan.schema.json", plan)

    def test_operations_match_spec_table(self):
        spec = (ROOT / "SPEC.md").read_text(encoding="utf-8")
        section = spec.split("### 3.2", 1)[1].split("### 3.3", 1)[0]
        in_spec = re.findall(r"^\| `(\w+)` \|", section, re.M)
        in_schema = SCHEMAS["plan.schema.json"]["properties"]["operations"]["items"]["enum"]
        self.assertEqual(in_spec, in_schema)

    def test_operations_hold_at_most_12_steps(self):
        plan = copy.deepcopy(PLAN)
        plan["operations"] = ["lookup"] * 12
        self.assertValid("plan.schema.json", plan)
        plan["operations"] = ["lookup"] * 13
        self.assertInvalid("plan.schema.json", plan)

    def test_images_needed_is_not_empty(self):
        for answerable in (True, False):
            plan = copy.deepcopy(PLAN)
            plan.update(images_needed=[], answerable=answerable)
            self.assertInvalid("plan.schema.json", plan)


class ToolCallTests(SchemaTestCase):
    def call(self, tool, args, result):
        return {"tool": tool, "args": args, "result": result}

    def test_successful_calls(self):
        for call in RESULT["tool_calls"]:
            self.assertValid("tools.schema.json", call)

    def test_failed_calls_are_logged(self):
        self.assertValid("tools.schema.json", self.call("calculate", {"expression": "1/0"}, {"error": "division by zero"}))
        self.assertValid("tools.schema.json", self.call("calculate", {"expr": "__import__('os')"}, {"error": "invalid arguments"}))
        self.assertValid("tools.schema.json", self.call("crop_and_ask", {}, {"error": "missing bbox"}))

    def test_empty_placeholders_are_rejected(self):
        self.assertInvalid("tools.schema.json", self.call("calculate", {}, {}))
        self.assertInvalid("tools.schema.json", self.call("calculate", {"expression": "1+1"}, {}))
        self.assertInvalid("tools.schema.json", self.call("calculate", {}, {"value": 2}))
        self.assertInvalid("tools.schema.json", self.call("calculate", {"expression": "1/0"}, {"error": ""}))

    def test_crop_output_must_be_a_crop_region(self):
        crop = copy.deepcopy(RESULT["tool_calls"][0])
        crop["result"]["origin"] = "vlm"
        self.assertInvalid("tools.schema.json", crop)
        crop = copy.deepcopy(RESULT["tool_calls"][0])
        crop["result"]["region_id"] = "vig_123_r09"
        self.assertInvalid("tools.schema.json", crop)

    def test_unknown_tool_is_rejected(self):
        self.assertInvalid("tools.schema.json", self.call("search_web", {"q": "x"}, {"error": "unknown tool"}))


class ResultTests(SchemaTestCase):
    def test_unanswerable_record(self):
        record = copy.deepcopy(RESULT)
        record.update(qid="d6_01", exp_id="E-06", gold=["<ABSTAIN>"], pred="<ABSTAIN>", anls=1.0,
                      abstained=True, cited_regions=[], tool_calls=[], plan={**PLAN, "answerable": False})
        self.assertValid("result.schema.json", record)

    def test_gold_must_hold_an_answer(self):
        for gold in ([], [""]):
            record = copy.deepcopy(RESULT)
            record["gold"] = gold
            self.assertInvalid("result.schema.json", record)

    def test_anls_must_be_a_number(self):
        record = copy.deepcopy(RESULT)
        record["anls"] = None
        self.assertInvalid("result.schema.json", record)

    def test_systems_without_planner_use_empty_plan(self):
        record = copy.deepcopy(RESULT)
        record.update(system="B1", plan={}, tool_calls=[], n_rounds=0)
        self.assertValid("result.schema.json", record)
        record["plan"] = {"type": "extractive"}
        self.assertInvalid("result.schema.json", record)

    def test_failed_tool_call_inside_record(self):
        record = copy.deepcopy(RESULT)
        record["tool_calls"].append({"tool": "calculate", "args": {"expression": "1/0"}, "result": {"error": "division by zero"}})
        self.assertValid("result.schema.json", record)


if __name__ == "__main__":
    unittest.main()
