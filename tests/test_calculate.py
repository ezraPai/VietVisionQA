"""T-015: calculate safe evaluator (SPEC 3.3, C7). No network."""

import unittest

from src.agent.api_schema import full_validator, load_schemas
from src.tools.calculate import CalculateError, calculate, calculate_tool

SCHEMAS, REGISTRY = load_schemas()
TOOL_CALL = full_validator(SCHEMAS["tools.schema.json"], REGISTRY)


class ArithmeticTests(unittest.TestCase):
    def test_spec_example(self):
        self.assertEqual(calculate_tool({"expression": "1234 + 2567"}), {"value": 3801})

    def test_operations(self):
        cases = {
            "2567 - 1234": 1333,
            "2567 / 1234 * 100": 208.022690438,
            "round(2567 / 1234, 2)": 2.08,
            "round(2567 / (1234 + 2567) * 100, 2)": 67.53,
            "(1234 + 2567) / 2": 1900.5,
            "(2567 - 1234) / 1234 * 100": 108.022690438,
            "2 ** 10": 1024,
            "7 // 2": 3,
            "7 % 4": 3,
            "-5 + +3": -2,
            "abs(-3.5)": 3.5,
            "max(1234, 2567, 845)": 2567,
            "min(1234, 2567, 845)": 845,
            "round(1234.5678)": 1235,
            "−5 × 3 ÷ 3": -5,
            "1e3 + 1": 1001,
        }
        for expression, value in cases.items():
            self.assertEqual(calculate(expression), value, expression)

    def test_long_flat_sum_is_allowed(self):
        self.assertEqual(calculate(" + ".join(["12.5"] * 40)), 500)

    def test_float_noise_and_int_results(self):
        self.assertEqual(calculate("0.1 + 0.2"), 0.3)
        self.assertIsInstance(calculate("3801 / 1"), int)
        self.assertIsInstance(calculate("1.5 * 2"), int)
        self.assertIsInstance(calculate("1 / 3"), float)


class RejectionTests(unittest.TestCase):
    def assertRejected(self, expression, fragment=""):
        with self.assertRaises(CalculateError, msg=expression) as ctx:
            calculate(expression)
        self.assertIn(fragment, str(ctx.exception))

    def test_non_arithmetic_input(self):
        for expression in (
            '__import__("os").system("echo hi")',
            "open('x')",
            "x + 1",
            "().__class__",
            "[1, 2]",
            "{1: 2}",
            "'a' * 3",
            "lambda: 1",
            "[x for x in range(3)]",
            "1 if 1 else 2",
            "1 < 2",
            "True + 1",
            "1j * 2",
            "round(1, ndigits=2)",
            "max(*[1, 2])",
            "sum([1, 2])",
            "math.sqrt(4)",
        ):
            self.assertRejected(expression)

    def test_messages_help_the_model(self):
        self.assertRejected("1,234 + 1", "commas are not allowed")
        self.assertRejected("2 ^ 3", "use ** for powers")
        self.assertRejected("10 / 0", "division by zero")
        self.assertRejected("10 % 0", "division by zero")
        self.assertRejected("x + 1", "names are not allowed")
        self.assertRejected("sqrt(4)", "use round, abs, min or max")
        self.assertRejected("1 +", "not a valid arithmetic expression")

    def test_resource_limits(self):
        self.assertRejected("9 ** 999", "exponent")
        self.assertRejected("99 ** 99 ** 99")
        self.assertRejected("1e308 * 10")
        self.assertRejected("10 ** 19", "exceeds")
        self.assertRejected("+".join(["1"] * 150), "more than")
        self.assertRejected("-" * 120 + "1", "nested too deeply")
        self.assertRejected("1" * 600, "longer than")
        self.assertRejected("round(1.5, 20)", "between 0 and 12")
        self.assertRejected("max()", "at least one")
        self.assertRejected("", "non-empty")
        self.assertRejected("   ", "non-empty")


class ToolEntryTests(unittest.TestCase):
    def test_tool_never_raises(self):
        for args in ({"expression": "x"}, {"expression": ""}, {"expression": 5}, {"expr": "1"}, {}, "1+1", None,
                     {"expression": "1", "extra": 2}, {"expression": "(" * 2000}):
            result = calculate_tool(args)
            self.assertEqual(list(result), ["error"], args)
            self.assertTrue(result["error"])

    def test_logged_calls_validate_against_tools_schema(self):
        ok_args = {"expression": "1234 + 2567"}
        ok = {"tool": "calculate", "args": ok_args, "result": calculate_tool(ok_args)}
        self.assertEqual(list(TOOL_CALL.iter_errors(ok)), [])
        bad_args = {"expression": "x + 1"}
        failed = {"tool": "calculate", "args": bad_args, "result": calculate_tool(bad_args)}
        self.assertEqual(list(TOOL_CALL.iter_errors(failed)), [])


if __name__ == "__main__":
    unittest.main()
