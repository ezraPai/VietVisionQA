"""C5 planner with a scripted fake client. No network."""

import json
import unittest

from src.agent.llm import BudgetExceeded, CallResult
from src.agent.planner import plan, plan_warnings

GOOD = {"type": "numeric_aggregation", "images_needed": ["vig_123"], "targets": ["số ca"],
        "operations": ["lookup", "lookup", "sum"], "answer_type": "number", "unit": "ca", "answerable": True}


def reply(content, http=200, cost=0.001):
    message = {"role": "assistant", "content": content}
    return CallResult(http=http, message=message, tokens_in=10, tokens_out=5, cost_usd=cost, provider="fake",
                      error=None if http == 200 else "boom")


class FakeClient:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def chat(self, messages, **kw):
        self.requests.append({"messages": list(messages), **kw})
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def run(replies, **kw):
    client = FakeClient(replies)
    return plan("Tổng số ca?", ["vig_123"], client, **kw), client


class PlannerTests(unittest.TestCase):
    def test_valid_first_try(self):
        r, client = run([reply(json.dumps(GOOD))])
        self.assertEqual(r.plan, GOOD)
        self.assertTrue(r.valid_first_try)
        self.assertEqual((r.retries, r.error, r.errors), (0, None, []))
        self.assertEqual(r.usage.n_calls, 1)
        rf = client.requests[0]["response_format"]
        self.assertEqual((rf["type"], rf["json_schema"]["strict"]), ("json_schema", True))
        self.assertEqual(r.trace["stage"], "plan")
        self.assertEqual(r.trace["messages"][0]["role"], "system")
        self.assertIn("vig_123", r.trace["messages"][1]["content"])

    def test_invalid_then_fixed(self):
        bad = dict(GOOD, type="arithmetic")
        r, client = run([reply(json.dumps(bad)), reply(json.dumps(GOOD))])
        self.assertEqual(r.plan, GOOD)
        self.assertFalse(r.valid_first_try)
        self.assertEqual((r.retries, r.error), (1, None))
        self.assertIn("arithmetic", client.requests[1]["messages"][-1]["content"])
        self.assertEqual(r.usage.n_calls, 2)
        self.assertEqual(len(r.trace["messages"]), 5)

    def test_retries_exhausted(self):
        r, client = run([reply("not json")] * 3)
        self.assertIsNone(r.plan)
        self.assertEqual((r.retries, len(client.requests)), (2, 3))
        self.assertIsNotNone(r.error)
        self.assertTrue(r.errors)

    def test_images_needed_outside_list_retried(self):
        wrong = dict(GOOD, images_needed=["vig_999"])
        r, client = run([reply(json.dumps(wrong)), reply(json.dumps(GOOD))])
        self.assertEqual(r.plan, GOOD)
        self.assertEqual(r.retries, 1)
        self.assertIn("vig_999", client.requests[1]["messages"][-1]["content"])

    def test_images_needed_outside_list_exhausted(self):
        wrong = dict(GOOD, images_needed=["vig_999"])
        r, _ = run([reply(json.dumps(wrong))] * 3)
        self.assertIsNone(r.plan)
        self.assertIn("vig_999", r.error)

    def test_http_error_no_retry(self):
        r, client = run([reply(None, http=404)])
        self.assertIsNone(r.plan)
        self.assertEqual(len(client.requests), 1)
        self.assertIn("404", r.error)

    def test_budget_propagates(self):
        client = FakeClient([BudgetExceeded("stop")])
        with self.assertRaises(BudgetExceeded):
            plan("q", ["vig_123"], client)

    def test_other_exception_becomes_error(self):
        r, _ = run([RuntimeError("kaboom")])
        self.assertIsNone(r.plan)
        self.assertIn("kaboom", r.error)

    def test_repeat_warning(self):
        looping = dict(GOOD, operations=["lookup"] * 12)
        r, _ = run([reply(json.dumps(looping))])
        self.assertEqual(r.plan, looping)
        self.assertEqual(r.error, None)
        self.assertEqual(len(r.warnings), 2)
        self.assertEqual(plan_warnings(GOOD), [])

    def test_temperature_and_max_tokens_passed(self):
        _, client = run([reply(json.dumps(GOOD))], temperature=0.3, max_tokens=99)
        self.assertEqual((client.requests[0]["temperature"], client.requests[0]["max_tokens"]), (0.3, 99))


if __name__ == "__main__":
    unittest.main()
