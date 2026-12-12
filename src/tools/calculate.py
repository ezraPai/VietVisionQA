"""``calculate`` tool (SPEC 3.3, C7, D-05): a safe arithmetic evaluator. Never ``eval()``.

Allowed: int and float literals, ``+ - * / // % **``, unary ``+``/``-``, parentheses, and the
functions ``round``, ``abs``, ``min``, ``max``. Everything else (names, attributes, strings,
other calls, comparisons, ``1,234``, booleans) is rejected with a message the model can act on.

Numbers must be plain: ``1234.5``, not ``1.234,5``. A Vietnamese ``1.234`` would be read as
one point two three four, so the reasoner converts evidence numbers with
``src.nlp.numbers.parse_vi_number`` before writing an expression.
"""

import ast
import math
import operator

MAX_LENGTH = 500          # characters
MAX_NODES = 300           # AST nodes
MAX_DEPTH = 100           # nesting (a flat sum of n terms is n deep)
MAX_EXPONENT = 100        # |b| in a ** b
MAX_MAGNITUDE = 1e18      # |value| of any intermediate result
SIGNIFICANT_DIGITS = 12   # float noise: 0.1 + 0.2 -> 0.3

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_TRANSLATE = str.maketrans({"−": "-", "×": "*", "÷": "/", "–": "-"})


class CalculateError(ValueError):
    """The expression is not allowed or cannot be computed. The message is shown to the model."""


def _round(value, ndigits=None):
    if ndigits is None:
        return round(value)
    if not isinstance(ndigits, int) or not 0 <= ndigits <= 12:
        raise CalculateError("round() takes a whole number of digits between 0 and 12")
    return round(value, ndigits)


def _min_max(fn):
    def call(*args):
        if not args:
            raise CalculateError(f"{fn.__name__}() needs at least one number")
        return fn(args)
    return call


_FUNCTIONS = {"round": _round, "abs": abs, "min": _min_max(min), "max": _min_max(max)}


def _check_magnitude(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise CalculateError("result is not a finite number")
    if abs(value) > MAX_MAGNITUDE:
        raise CalculateError(f"intermediate result exceeds {MAX_MAGNITUDE:.0e}")
    return value


def _evaluate(node: ast.AST, depth: int = 0):
    if depth > MAX_DEPTH:
        raise CalculateError("expression is nested too deeply")
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculateError(f"only numbers are allowed, got {node.value!r}")
        return _check_magnitude(node.value)
    if isinstance(node, ast.BinOp):
        op = _BINOPS.get(type(node.op))
        if op is None:
            hint = " (use ** for powers)" if isinstance(node.op, ast.BitXor) else ""
            raise CalculateError(f"operator {type(node.op).__name__} is not allowed{hint}")
        left = _evaluate(node.left, depth + 1)
        right = _evaluate(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalculateError(f"exponent larger than {MAX_EXPONENT}")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise CalculateError("division by zero")
        try:
            result = op(left, right)
        except (OverflowError, ValueError, ZeroDivisionError) as exc:
            raise CalculateError(str(exc)) from None
        if isinstance(result, complex):
            raise CalculateError("result is not a real number")
        return _check_magnitude(result)
    if isinstance(node, ast.UnaryOp):
        op = _UNARY.get(type(node.op))
        if op is None:
            raise CalculateError(f"operator {type(node.op).__name__} is not allowed")
        return _check_magnitude(op(_evaluate(node.operand, depth + 1)))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            name = node.func.id if isinstance(node.func, ast.Name) else ast.unparse(node.func)
            raise CalculateError(f"function {name!r} is not allowed; use round, abs, min or max")
        if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
            raise CalculateError("functions take plain positional numbers only")
        args = [_evaluate(a, depth + 1) for a in node.args]
        try:
            return _check_magnitude(_FUNCTIONS[node.func.id](*args))
        except TypeError as exc:
            raise CalculateError(f"{node.func.id}(): {exc}") from None
    if isinstance(node, ast.Tuple):
        raise CalculateError("commas are not allowed: write 1234.5, not 1,234.5 or 1.234,5")
    if isinstance(node, ast.Name):
        raise CalculateError(f"names are not allowed ({node.id!r}); use numbers only")
    raise CalculateError(f"{type(node).__name__} is not allowed in an arithmetic expression")


def _clean(value):
    if isinstance(value, float):
        value = float(f"{value:.{SIGNIFICANT_DIGITS}g}")
        if value.is_integer():
            return int(value)
    return value


def parse_expression(expression: str) -> ast.Expression:
    """Parse a bounded expression using the calculator notation."""
    if not isinstance(expression, str) or not expression.strip():
        raise CalculateError("expression must be a non-empty string")
    if len(expression) > MAX_LENGTH:
        raise CalculateError(f"expression longer than {MAX_LENGTH} characters")
    text = expression.translate(_TRANSLATE).strip()
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise CalculateError(f"not a valid arithmetic expression: {exc.msg}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise CalculateError(f"expression has more than {MAX_NODES} parts")
    return tree


def calculate(expression: str) -> int | float:
    """Evaluate an arithmetic expression. Raises CalculateError with a readable message."""
    return _clean(_evaluate(parse_expression(expression)))


def calculate_tool(args) -> dict:
    """Tool entry point (SPEC 3.3, D-08): ``{"value": v}`` or ``{"error": message}``. Never raises."""
    if not isinstance(args, dict) or set(args) != {"expression"}:
        return {"error": 'arguments must be exactly {"expression": "<arithmetic>"}'}
    try:
        return {"value": calculate(args["expression"])}
    except CalculateError as exc:
        return {"error": str(exc)}
    except (RecursionError, MemoryError):
        return {"error": "expression is too complex"}
