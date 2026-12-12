"""B3 checks for scoped answers and grounded arithmetic."""

import ast
import json
import re
from math import isclose

from src.agent.formatter import COMPUTE_OPS
from src.nlp.numbers import extract_numbers, iter_numbers, parse_vi_number
from src.nlp.text import fold, nfc
from src.tools.calculate import CalculateError, parse_expression


SCOPE_INSTRUCTIONS = (
    "Before answering, check the scope of the question. Read the whole relevant chart legend or visual panel "
    "for lists, counts and comparisons. Inspect nearby cached entries first. If the visible evidence only "
    "covers part of the panel, use crop_and_ask on the complete relevant panel within the tool budget. "
    "Name the exact labels, series, date and units in the Vietnamese crop question, and ask for every requested "
    "item or row. For a visual count, ask for the distinct objects and where they appear. "
    "Copy Vietnamese labels with diacritics. If the requested field is printed as a range, retain both endpoints. "
    "Before calculate, bind each operand to a quoted region with its label, date and unit where present. "
    "If they are ambiguous or conflict, request a crop of the labeled entries before calculating. Use the "
    "operation asked in the question. Cite every needed span or operand. Reply <ABSTAIN> when evidence remains incomplete."
)
ARITHMETIC_OPS = COMPUTE_OPS - {"count"}
_LIST_SEPARATOR = re.compile(r",\s+|\s*;\s*")


def _normalized(text: str) -> str:
    return " ".join(nfc(text).casefold().split())


def _literal(node: ast.AST) -> int | float | None:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _literal(node.operand)
        if value is not None:
            return -value if isinstance(node.op, ast.USub) else value
    return None


def _data_values(node: ast.AST, operations: set[str]):
    """Yield source literals, excluding rounding precision, scale factors and mean divisors."""
    literal = _literal(node)
    if literal is not None:
        yield literal
    elif isinstance(node, ast.BinOp):
        for left, right in ((node.left, node.right), (node.right, node.left)):
            value = _literal(left)
            if isinstance(node.op, ast.Mult) and value in (100, 1000, 10000) and _literal(right) is None:
                continue  # explicit conversion of a computed fraction or quantity
            if left is node.right and isinstance(node.op, ast.Div) and "average" in operations:
                if type(value) is int and value >= 2 and isinstance(right, ast.BinOp):
                    continue
            yield from _data_values(left, operations)
    elif isinstance(node, ast.Call):
        args = node.args[:1] if isinstance(node.func, ast.Name) and node.func.id == "round" else node.args
        for arg in args:
            yield from _data_values(arg, operations)
    elif isinstance(node, ast.UnaryOp):
        yield from _data_values(node.operand, operations)


def _quoted(text: str, source: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(text) + r"(?!\w)", _normalized(source)))


def calculation_error(args: dict, regions: dict, prior_calls: list[dict], plan: dict) -> str | None:
    """Check quoted data against what the reasoner actually saw before invoking calculate."""
    try:
        values = set(_data_values(parse_expression(args["expression"]).body, set(plan.get("operations") or [])))
    except (CalculateError, RecursionError) as exc:
        return str(exc)
    grounded = {call["result"]["value"] for call in prior_calls
                if call["tool"] == "calculate" and "value" in call["result"]}
    for operand in args.get("operands", []):
        region = regions.get(operand["region_id"])
        quote = _normalized(operand["quote"])
        if not region or not quote or not _quoted(quote, region["text"]):
            return "Operand quote must come from a visible evidence region."
        if not any(ch.isalpha() for ch in quote) or operand["value"] not in extract_numbers(quote, scale=True):
            return "Quote each operand exactly as printed, including its source label or table context."
        if operand["value"] not in values:
            return "Each cited operand must appear in the calculation expression."
        grounded.add(operand["value"])
    if not values or values - grounded:
        return "Cite a visible source quote for every data operand in the expression."
    return None


def needs_verification(plan: dict, question: str, tool_calls: list[dict]) -> bool:
    return (plan.get("answer_type") in {"list", "number"}
            or plan.get("type") in {"comparison", "counting"}
            or bool(re.search(r"\b(?:liet ke|ke ten|khoang|chu giai)\b|\btu\b.*\bden\b", fold(question)))
            or any(call["tool"] == "calculate" for call in tool_calls))


def verification_messages(prompt: str, question: str, plan: dict, candidate: str, cited: list[str],
                          evidence: str, tool_calls: list[dict]) -> list[dict]:
    payload = {
        "question": question,
        "plan": plan,
        "candidate": candidate,
        "cited_regions": cited,
        "evidence": evidence,
        "tool_calls": tool_calls,
    }
    return [{"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def verification_error(verdict, candidate: str, cited: list[str], plan: dict,
                       tool_calls: list[dict], regions: dict) -> str | None:
    if (not isinstance(verdict, dict) or type(verdict.get("supported")) is not bool
            or not isinstance(verdict.get("reason"), str) or not verdict["reason"].strip()):
        return "The verifier returned an incomplete verdict."
    if not verdict["supported"]:
        return verdict["reason"].strip()[:500]
    claims = verdict.get("claims")
    if not isinstance(claims, list) or not claims:
        return "The verifier did not identify any supported claims."
    operand_claims = set()
    items = []
    for claim in claims:
        if (not isinstance(claim, dict) or not isinstance(claim.get("item"), str)
                or not claim["item"].strip() or not isinstance(claim.get("region_ids"), list)
                or not claim["region_ids"] or any(not isinstance(rid, str) or rid not in cited
                                                  for rid in claim["region_ids"])):
            return "Each verified claim needs a visible citation in the answer."
        item = _normalized(claim["item"])
        if plan.get("answer_type") == "list" and not any(
            _quoted(item, regions[rid]["text"]) for rid in claim["region_ids"]
        ):
            return "A list item is missing from its cited evidence."
        items.append(item)
        value = parse_vi_number(item, scale=True)
        if value is not None:
            operand_claims.update((rid, value) for rid in claim["region_ids"])
    if plan.get("answer_type") == "list":
        expected = [_normalized(item) for item in _LIST_SEPARATOR.split(candidate)]
        if items != expected or len(items) != len(set(items)):
            return "The verifier did not support every item in the answer."
    if plan.get("type") == "counting" or "count" in plan.get("operations", []):
        numbers = extract_numbers(candidate)
        if len(numbers) != 1 or numbers[0] != len(items) or len(items) != len(set(items)):
            return "The count is not supported by that many distinct verified items."
    calculations = [entry for entry in tool_calls if entry["tool"] == "calculate" and "value" in entry["result"]]
    if set(plan.get("operations", [])) & ARITHMETIC_OPS and not calculations:
        return "The requested calculation did not complete with grounded operands."
    if calculations:
        final = calculations[-1]
        if not _matches_calculation(candidate, final["result"]["value"]):
            return "The answer does not match the last successful calculation."
        if not _required_operands(calculations, plan) <= operand_claims:
            return "The verifier did not support every cited operand of the final calculation."
    return None


def _matches_calculation(candidate: str, computed: int | float) -> bool:
    numbers = list(iter_numbers(candidate))
    if len(numbers) != 1:
        return False
    value, start, end = numbers[0]
    token = candidate[start:end]
    if isclose(value, computed, rel_tol=1e-12):
        return True
    # The prompt uses plain decimals for arithmetic. Also accept rounding in Vietnamese notation.
    decimal = re.fullmatch(r"[-+]?[0-9]+[.,]([0-9]+)", token)
    if decimal:
        digits = len(decimal[1])
        return isclose(float(token.replace(",", ".")), round(computed, digits), rel_tol=1e-12)
    return value == round(computed)


def _required_operands(calculations: list[dict], plan: dict) -> set[tuple[str, int | float]]:
    """Find each source value and region used by the last calculation, including intermediate results."""
    by_value = {}
    for entry in calculations:
        args = entry["args"]
        operands = args.get("operands", [])
        quoted_values = {operand["value"] for operand in operands}
        sources = {(operand["region_id"], operand["value"]) for operand in operands}
        literals = set(_data_values(parse_expression(args["expression"]).body, set(plan.get("operations", []))))
        for value in literals - quoted_values:
            sources.update(by_value.get(value, set()))
        by_value[entry["result"]["value"]] = sources
    return sources
