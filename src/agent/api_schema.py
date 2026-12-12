"""Derive the JSON Schemas sent to the LLM API from the repo schemas.

``schemas/*.schema.json`` stay the single source of truth and keep every
constraint. Structured output and function calling accept a narrower dialect,
so ``to_api_schema`` builds the API copy:

- every ``$ref`` (local and cross-file) is inlined;
- an ``enum`` or ``const`` without ``type`` gets the type of its values;
- keywords in ``drop_keywords`` are removed wherever they act as keywords
  (a property *named* ``minimum`` is kept);
- ``$schema``, ``$id``, ``$defs`` and ``$comment`` are removed.

``additionalProperties`` and ``required`` are kept as they are. Model output is
always validated against the FULL repo schema (``full_validator``), because the
API may ignore constraints it does not enforce.
"""

import copy
import json
from collections.abc import Iterable
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012


ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = ROOT / "schemas"

# Keywords that hold one subschema, a list of subschemas, or a name -> subschema map.
_ONE = ("items", "not", "if", "then", "else", "contains", "propertyNames",
        "additionalProperties", "unevaluatedProperties", "unevaluatedItems")
_LIST = ("allOf", "anyOf", "oneOf", "prefixItems")
_MAP = ("properties", "patternProperties", "dependentSchemas")
_REMOVED = ("$schema", "$id", "$defs", "$comment")
_MAX_REF_DEPTH = 32

# Size and range keywords that strict structured output may reject or ignore.
SIZE_KEYWORDS = ("minLength", "maxLength", "minItems", "maxItems", "minimum",
                 "maximum", "exclusiveMinimum", "exclusiveMaximum")


def load_schemas(schema_dir: Path = SCHEMA_DIR) -> tuple[dict[str, dict], Registry]:
    """Load ``*.schema.json`` keyed by file name, and a registry that resolves cross-file refs."""
    schemas = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(schema_dir.glob("*.schema.json"))
    }
    registry = Registry().with_resources(
        (name, Resource.from_contents(schema, default_specification=DRAFT202012))
        for name, schema in schemas.items()
    )
    return schemas, registry


def full_validator(schema: dict, registry: Registry) -> Draft202012Validator:
    """Validator for the FULL repo schema (all constraints)."""
    return Draft202012Validator(schema, registry=registry)


def _json_type(values: list) -> str | list[str] | None:
    types = []
    for value in values:
        if isinstance(value, bool):
            name = "boolean"
        elif isinstance(value, int):
            name = "integer"
        elif isinstance(value, float):
            name = "number"
        elif isinstance(value, str):
            name = "string"
        elif value is None:
            name = "null"
        elif isinstance(value, list):
            name = "array"
        else:
            name = "object"
        if name not in types:
            types.append(name)
    if "integer" in types and "number" in types:
        types.remove("integer")
    if not types:
        return None
    return types[0] if len(types) == 1 else types


def _merge(base: dict, extra: dict, where: str) -> dict:
    """Merge a $ref target with its sibling keywords. Property schemas merge keyword by keyword."""
    merged = dict(base)
    for key, value in extra.items():
        if key not in merged:
            merged[key] = value
        elif key in _MAP:
            props = dict(merged[key])
            for name, sub in value.items():
                props[name] = _merge(props[name], sub, f"{where}/{key}/{name}") if name in props else sub
            merged[key] = props
        elif merged[key] != value:
            raise ValueError(f"Conflicting {key!r} next to $ref at {where}")
    return merged


def to_api_schema(schema: dict, registry: Registry, drop_keywords: Iterable[str] = (),
                  base_uri: str | None = None) -> dict:
    """Return an API-ready copy of ``schema``. ``schema`` itself is not modified.

    ``base_uri`` defaults to the schema's ``$id``; pass it when ``schema`` is a
    subschema (for example a ``$defs`` entry) that contains relative refs.
    """
    drop = frozenset(drop_keywords)
    if base_uri is None:
        base_uri = schema.get("$id", "")
    resolver = registry.resolver(base_uri=base_uri)
    return _convert(copy.deepcopy(schema), resolver, drop, stack=(), where="#")


def _convert(node, resolver, drop, stack, where):
    if isinstance(node, bool) or not isinstance(node, dict):
        return node

    if "$ref" in node:
        ref = node["$ref"]
        if len(stack) >= _MAX_REF_DEPTH:
            raise ValueError(f"$ref chain deeper than {_MAX_REF_DEPTH} at {where} (recursive schema?)")
        resolved = resolver.lookup(ref)
        siblings = {k: v for k, v in node.items() if k != "$ref"}
        target = _convert(copy.deepcopy(resolved.contents), resolved.resolver, drop,
                          stack + (ref,), f"{where} -> {ref}")
        node = _merge(target, _convert(siblings, resolver, drop, stack, where), where) if siblings else target
        return node

    out = {}
    for key, value in node.items():
        if key in drop or key in _REMOVED:
            continue
        if key in _ONE and isinstance(value, dict):
            out[key] = _convert(value, resolver, drop, stack, f"{where}/{key}")
        elif key in _LIST and isinstance(value, list):
            out[key] = [_convert(v, resolver, drop, stack, f"{where}/{key}/{i}") for i, v in enumerate(value)]
        elif key in _MAP and isinstance(value, dict):
            out[key] = {n: _convert(v, resolver, drop, stack, f"{where}/{key}/{n}") for n, v in value.items()}
        else:
            out[key] = copy.deepcopy(value)

    if "type" not in out:
        if "enum" in out:
            inferred = _json_type(out["enum"])
        elif "const" in out:
            inferred = _json_type([out["const"]])
        else:
            inferred = None
        if inferred is not None:
            out["type"] = inferred
    return out


def plan_response_format(drop_keywords: Iterable[str] = (), strict: bool = True) -> dict:
    """``response_format`` for the planner (SPEC 3.2, C5)."""
    schemas, registry = load_schemas()
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "plan",
            "strict": strict,
            "schema": to_api_schema(schemas["plan.schema.json"], registry, drop_keywords),
        },
    }


TOOL_DESCRIPTIONS = {
    "calculate": "Evaluate an arithmetic expression and return its value. Allowed: numbers, + - * / // % **, "
                 "parentheses, round(x, n), abs, min, max. Write plain numbers with '.' as the decimal point and no "
                 "thousands separators (1234.5, not 1.234,5). Use it for every computation; do not compute in your head.",
    "crop_and_ask": "Ask the vision model to look again at one region of an image. bbox is "
                    "[x0, y0, x1, y1] in absolute pixels of that image. Returns a new region with its text.",
}


def tool_definitions(drop_keywords: Iterable[str] = (), strict: bool | None = None, *,
                     grounded_calculation: bool = False) -> list[dict]:
    """``tools`` for the reasoner (SPEC 3.3, C6), parameters derived from tools.schema.json."""
    schemas, registry = load_schemas()
    tools_schema = schemas["tools.schema.json"]
    tools = []
    for name in ("calculate", "crop_and_ask"):
        schema_name = "grounded_calculate_input" if grounded_calculation and name == "calculate" else f"{name}_input"
        sub = tools_schema["$defs"][schema_name]
        function = {
            "name": name,
            "description": TOOL_DESCRIPTIONS[name],
            "parameters": to_api_schema(sub, registry, drop_keywords, base_uri=tools_schema["$id"]),
        }
        if schema_name == "grounded_calculate_input":
            function["description"] += " Quote each operand with its label, period and unit when present."
        if strict is not None:
            function["strict"] = strict
        tools.append({"type": "function", "function": function})
    return tools
