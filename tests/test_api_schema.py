"""to_api_schema: the schemas sent to the API (T-004). No network."""

import copy
import json
import re
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from src.agent.api_schema import (
    SIZE_KEYWORDS,
    full_validator,
    load_schemas,
    plan_response_format,
    to_api_schema,
    tool_definitions,
)


ROOT = Path(__file__).resolve().parents[1]
SCHEMAS, REGISTRY = load_schemas()
TOOLS = SCHEMAS["tools.schema.json"]
DROP_VARIANTS = [(), SIZE_KEYWORDS]


def spec_examples() -> list[dict]:
    spec = (ROOT / "SPEC.md").read_text(encoding="utf-8")
    section = spec.split("## 3. Interfaces", 1)[1].split("\n## 4.", 1)[0]
    return [json.loads(block) for block in re.findall(r"```json\n(.*?)\n```", section, re.S)]


_, PLAN, RESULT = spec_examples()
TOOL_ARGS = {call["tool"]: call["args"] for call in RESULT["tool_calls"]}


def api_schemas(drop) -> dict[str, dict]:
    return {
        "plan": to_api_schema(SCHEMAS["plan.schema.json"], REGISTRY, drop),
        "crop_and_ask": to_api_schema(TOOLS["$defs"]["crop_and_ask_input"], REGISTRY, drop, base_uri=TOOLS["$id"]),
        "calculate": to_api_schema(TOOLS["$defs"]["calculate_input"], REGISTRY, drop, base_uri=TOOLS["$id"]),
    }


def full_input_validator(tool: str) -> Draft202012Validator:
    return full_validator({"$ref": f"tools.schema.json#/$defs/{tool}_input"}, REGISTRY)


def walk(node, path="#"):
    """Yield (path, dict) for every dict in a JSON value."""
    if isinstance(node, dict):
        yield path, node
        for key, value in node.items():
            yield from walk(value, f"{path}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from walk(value, f"{path}/{i}")


def object_schemas(schema):
    return [(p, n) for p, n in walk(schema) if n.get("type") == "object" and "properties" in n]


class ApiSchemaShapeTests(unittest.TestCase):
    def test_no_ref_or_defs_left(self):
        for drop in DROP_VARIANTS:
            for name, schema in api_schemas(drop).items():
                for path, node in walk(schema):
                    for key in ("$ref", "$defs", "$id", "$schema"):
                        self.assertNotIn(key, node, f"{name} {path} keeps {key}")

    def test_every_enum_and_const_has_a_type(self):
        for name, schema in api_schemas(()).items():
            for path, node in walk(schema):
                if "enum" in node or "const" in node:
                    self.assertIn("type", node, f"{name} {path}")
        plan = api_schemas(())["plan"]
        self.assertEqual(plan["properties"]["type"]["type"], "string")
        self.assertEqual(plan["properties"]["answer_type"]["type"], "string")

    def test_cross_file_bbox_is_inlined(self):
        bbox = api_schemas(())["crop_and_ask"]["properties"]["bbox"]
        self.assertEqual(bbox["type"], "array")
        self.assertEqual(bbox["items"]["type"], "integer")
        self.assertEqual((bbox["minItems"], bbox["maxItems"]), (4, 4))

    def test_additional_properties_and_required_preserved(self):
        sources = {
            "plan": SCHEMAS["plan.schema.json"],
            "crop_and_ask": TOOLS["$defs"]["crop_and_ask_input"],
            "calculate": TOOLS["$defs"]["calculate_input"],
        }
        for drop in DROP_VARIANTS:
            for name, schema in api_schemas(drop).items():
                self.assertIs(schema["additionalProperties"], False, name)
                self.assertEqual(schema["required"], sources[name]["required"], name)
                self.assertEqual(sorted(schema["required"]), sorted(schema["properties"]), name)
                for path, node in object_schemas(schema):
                    self.assertIs(node.get("additionalProperties"), False, f"{name} {path}")

    def test_drop_keywords_removes_keywords_everywhere(self):
        for name, schema in api_schemas(SIZE_KEYWORDS).items():
            for path, node in walk(schema):
                if path.endswith("/properties"):
                    continue  # keys here are property names
                for key in SIZE_KEYWORDS:
                    self.assertNotIn(key, node, f"{name} {path}")
        # Other constraints stay.
        plan = api_schemas(SIZE_KEYWORDS)["plan"]
        self.assertIn("enum", plan["properties"]["operations"]["items"])

    def test_property_named_like_a_keyword_is_kept(self):
        schema = {"type": "object", "properties": {"minimum": {"type": "integer", "minimum": 0}}}
        registry = Registry().with_resource("x", Resource.from_contents(schema | {"$schema": "https://json-schema.org/draft/2020-12/schema"}))
        out = to_api_schema(schema, registry, ["minimum"], base_uri="x")
        self.assertEqual(out["properties"], {"minimum": {"type": "integer"}})

    def test_source_schema_not_modified(self):
        before = copy.deepcopy(SCHEMAS)
        api_schemas(SIZE_KEYWORDS)
        self.assertEqual(SCHEMAS, before)

    def test_ref_with_siblings_merges(self):
        schema = {
            "$ref": "evidence.schema.json#/$defs/region",
            "properties": {"origin": {"const": "crop"}},
        }
        out = to_api_schema(schema, REGISTRY, base_uri=TOOLS["$id"])
        self.assertEqual(out["properties"]["origin"]["const"], "crop")
        self.assertEqual(out["properties"]["origin"]["enum"], ["vlm", "pdf_text_layer", "crop"])
        self.assertEqual(out["properties"]["bbox"]["items"]["type"], "integer")

    def test_ref_with_conflicting_sibling_is_rejected(self):
        # crop_and_ask_output narrows region_id with a second pattern; one schema cannot hold both.
        with self.assertRaises(ValueError):
            to_api_schema(TOOLS["$defs"]["crop_and_ask_output"], REGISTRY, base_uri=TOOLS["$id"])

    def test_recursive_ref_is_rejected(self):
        schema = {"$id": "rec", "type": "object", "properties": {"child": {"$ref": "#"}}}
        registry = Registry().with_resource("rec", Resource.from_contents(schema | {"$schema": "https://json-schema.org/draft/2020-12/schema"}))
        with self.assertRaises(ValueError):
            to_api_schema(schema, registry)


class SpecExamplesStillValidTests(unittest.TestCase):
    def test_plan_example(self):
        self.assertEqual(list(full_validator(SCHEMAS["plan.schema.json"], REGISTRY).iter_errors(PLAN)), [])
        self.assertEqual(list(full_validator(SCHEMAS["plan.schema.json"], REGISTRY).iter_errors(RESULT["plan"])), [])
        for drop in DROP_VARIANTS:
            api = Draft202012Validator(api_schemas(drop)["plan"])
            self.assertTrue(api.is_valid(PLAN))
            self.assertTrue(api.is_valid(RESULT["plan"]))

    def test_tool_args_examples(self):
        for tool, args in TOOL_ARGS.items():
            self.assertEqual(list(full_input_validator(tool).iter_errors(args)), [], tool)
            for drop in DROP_VARIANTS:
                self.assertTrue(Draft202012Validator(api_schemas(drop)[tool]).is_valid(args), tool)

    def test_full_schema_still_catches_what_api_schema_dropped(self):
        api = Draft202012Validator(api_schemas(SIZE_KEYWORDS)["plan"])
        plan = dict(PLAN, images_needed=[])
        self.assertTrue(api.is_valid(plan))
        self.assertFalse(full_validator(SCHEMAS["plan.schema.json"], REGISTRY).is_valid(plan))
        args = dict(TOOL_ARGS["crop_and_ask"], bbox=[1, 2, 3])
        self.assertFalse(full_input_validator("crop_and_ask").is_valid(args))

    def test_api_schemas_are_valid_draft_2020_12(self):
        for drop in DROP_VARIANTS:
            for schema in api_schemas(drop).values():
                Draft202012Validator.check_schema(schema)


class RequestHelpersTests(unittest.TestCase):
    def test_plan_response_format(self):
        rf = plan_response_format()
        self.assertEqual(rf["type"], "json_schema")
        self.assertEqual(rf["json_schema"]["name"], "plan")
        self.assertIs(rf["json_schema"]["strict"], True)
        self.assertEqual(rf["json_schema"]["schema"], api_schemas(())["plan"])

    def test_tool_definitions(self):
        tools = tool_definitions(SIZE_KEYWORDS)
        self.assertEqual([t["function"]["name"] for t in tools], ["calculate", "crop_and_ask"])
        self.assertEqual(tools[1]["function"]["parameters"], api_schemas(SIZE_KEYWORDS)["crop_and_ask"])
        self.assertNotIn("strict", tools[0]["function"])


if __name__ == "__main__":
    unittest.main()
