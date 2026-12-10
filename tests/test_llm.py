"""Shared OpenRouter layer. No network: httpx.MockTransport only."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

from src.agent.llm import (Budget, BudgetExceeded, MissingKeyError, OpenRouterClient, complete_validated,
                           load_env, load_prompt, parse_json, trace)


def ok_response(content="hi", cost=0.001, provider="kt"):
    return httpx.Response(200, json={
        "provider": provider,
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": cost,
                  "completion_tokens_details": {"reasoning_tokens": 2}}})


def make_client(handler, budget=None, **kw):
    sleeps = []
    client = OpenRouterClient("test-key", budget=budget, transport=httpx.MockTransport(handler),
                              sleep=sleeps.append, **kw)
    client.sleeps = sleeps
    return client


class RequestBodyTests(unittest.TestCase):
    def test_body_fields(self):
        seen = []

        def handler(request):
            seen.append(json.loads(request.content))
            return ok_response()

        client = make_client(handler, temperature=0.0, max_tokens=123)
        result = client.chat([{"role": "user", "content": "x"}], response_format={"type": "json_object"})
        body = seen[0]
        self.assertNotIn("seed", body)
        self.assertEqual(body["provider"], {"require_parameters": True})
        self.assertEqual(body["usage"], {"include": True})
        self.assertEqual(body["temperature"], 0.0)
        self.assertEqual(body["max_tokens"], 123)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual((result.tokens_in, result.tokens_out, result.reasoning_tokens), (10, 5, 2))
        self.assertEqual((result.cost_usd, result.provider, result.http), (0.001, "kt", 200))
        self.assertNotIn("test-key", json.dumps(body))

    def test_seed_refused(self):
        client = make_client(lambda r: ok_response())
        with self.assertRaises(ValueError):
            client.chat([], seed=42)

    def test_temperature_override(self):
        seen = []
        client = make_client(lambda r: (seen.append(json.loads(r.content)), ok_response())[1])
        client.chat([], temperature=0.7)
        self.assertEqual(seen[0]["temperature"], 0.7)


class RetryTests(unittest.TestCase):
    def test_429_then_ok_honours_retry_after(self):
        responses = [httpx.Response(429, json={"error": {"message": "slow"}}, headers={"Retry-After": "7"}),
                     ok_response(cost=0.002)]
        client = make_client(lambda r: responses.pop(0), budget=Budget(1.0))
        result = client.chat([{"role": "user", "content": "x"}])
        self.assertTrue(result.ok)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(client.sleeps, [7.0])
        self.assertAlmostEqual(client.budget.spent, 0.002)
        self.assertEqual(client.budget.reserved, 0)

    def test_5xx_exhausted(self):
        n = []
        client = make_client(lambda r: (n.append(1), httpx.Response(503, json={"error": "down"}))[1])
        result = client.chat([])
        self.assertFalse(result.ok)
        self.assertEqual((len(n), result.http), (4, 503))
        self.assertEqual(client.sleeps, [2.0, 4.0, 8.0])

    def test_network_error_retried(self):
        n = []

        def handler(request):
            n.append(1)
            if len(n) == 1:
                raise httpx.ConnectError("boom")
            return ok_response()

        client = make_client(handler)
        self.assertTrue(client.chat([]).ok)
        self.assertEqual(len(n), 2)

    def test_400_not_retried(self):
        n = []
        client = make_client(lambda r: (n.append(1), httpx.Response(400, json={"error": "bad"}))[1])
        result = client.chat([])
        self.assertEqual((len(n), result.http), (1, 400))
        self.assertIsNotNone(result.error)

    def test_error_inside_200(self):
        client = make_client(lambda r: httpx.Response(200, json={"error": {"message": "upstream"}}),
                             transport_retries=0)
        result = client.chat([])
        self.assertFalse(result.ok)
        self.assertIn("upstream", result.error)


class BudgetTests(unittest.TestCase):
    def test_stop_before_sending(self):
        n = []
        client = make_client(lambda r: (n.append(1), ok_response())[1], budget=Budget(0.0001), max_tokens=4096)
        with self.assertRaises(BudgetExceeded):
            client.chat([{"role": "user", "content": "x"}])
        self.assertEqual(n, [])
        self.assertEqual((client.budget.spent, client.budget.reserved), (0, 0))

    def test_spent_accumulates_and_blocks(self):
        client = make_client(lambda r: ok_response(cost=0.01), budget=Budget(0.03), max_tokens=100)
        for _ in range(3):
            client.chat([{"role": "user", "content": "x"}])
        self.assertAlmostEqual(client.budget.spent, 0.03)
        with self.assertRaises(BudgetExceeded):
            client.chat([{"role": "user", "content": "x"}])


class ValidationRetryTests(unittest.TestCase):
    @staticmethod
    def check(content):
        value = parse_json(content)
        return value, ([] if isinstance(value, dict) and "ok" in value else ["missing ok"])

    def test_fixed_on_retry(self):
        replies = ["nope", '{"ok": 1}']
        seen = []

        def handler(request):
            seen.append(json.loads(request.content)["messages"])
            return ok_response(replies.pop(0))

        result = complete_validated(make_client(handler), [{"role": "user", "content": "q"}], self.check)
        self.assertTrue(result.valid)
        self.assertEqual(result.value, {"ok": 1})
        self.assertEqual(len(result.calls), 2)
        retry = seen[1]
        self.assertEqual(retry[-2], {"role": "assistant", "content": "nope"})
        self.assertIn("missing ok", retry[-1]["content"])
        self.assertEqual(result.messages[-1]["content"], '{"ok": 1}')

    def test_exhausted_after_two_retries(self):
        client = make_client(lambda r: ok_response("nope"))
        result = complete_validated(client, [{"role": "user", "content": "q"}], self.check)
        self.assertFalse(result.valid)
        self.assertIsNone(result.value)
        self.assertEqual(len(result.calls), 3)
        self.assertEqual(result.errors, ["missing ok"])

    def test_http_error_not_retried_with_feedback(self):
        client = make_client(lambda r: httpx.Response(404, json={"error": "no"}))
        result = complete_validated(client, [], self.check)
        self.assertEqual(len(result.calls), 1)
        self.assertTrue(result.errors[0].startswith("HTTP 404"))


class MiscTests(unittest.TestCase):
    def test_load_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text('# c\nOPENROUTER_API_KEY="abc123"\n', encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(load_env(path), "abc123")
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "from-env"}, clear=True):
                self.assertEqual(load_env(path), "from-env")
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(MissingKeyError):
                    load_env(Path(tmp) / "missing.env")

    def test_load_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "plan_v9.txt").write_text("hello\n", encoding="utf-8")
            prompt = load_prompt("plan_v9", Path(tmp))
            self.assertEqual((prompt.text, prompt.version), ("hello", "plan_v9"))

    def test_trace_is_copy(self):
        messages = [{"role": "user", "content": "a"}]
        t = trace("plan", messages)
        messages[0]["content"] = "changed"
        self.assertEqual(t, {"stage": "plan", "messages": [{"role": "user", "content": "a"}]})

    def test_parse_json(self):
        self.assertEqual(parse_json('{"a": 1}'), {"a": 1})
        self.assertEqual(parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_json('text {"a": 1} more'), {"a": 1})
        self.assertIsNone(parse_json("nothing"))


if __name__ == "__main__":
    unittest.main()
