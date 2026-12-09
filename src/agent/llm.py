"""Shared OpenRouter layer for the planner (C5) and the reasoner (C6).

Rules from D-10: every request sets ``provider.require_parameters``, never sends ``seed``;
outputs are validated in Python against the FULL repo schemas, with at most 2 retries that
append the validation error. The API key is read from the environment and never logged.
"""

import copy
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx

from src.agent.api_schema import ROOT

DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
RETRYABLE_STATUS = (408, 429, 500, 502, 503, 504)
PROMPT_DIR = ROOT / "prompts"


class MissingKeyError(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


# --------------------------------------------------------------------------- env, prompts

def load_env(path: Path = ROOT / ".env") -> str:
    """Load ``.env`` (existing environment variables win) and return the API key. Never prints it."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip().strip('"').strip("'")
            if value:
                os.environ.setdefault(key.strip(), value)
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise MissingKeyError("OPENROUTER_API_KEY is not set (environment or .env)")
    return key


@dataclass(frozen=True)
class Prompt:
    text: str
    version: str


def load_prompt(name: str, prompt_dir: Path = PROMPT_DIR) -> Prompt:
    """``prompts/<name>.txt`` -> text and version (the name)."""
    return Prompt(text=(prompt_dir / f"{name}.txt").read_text(encoding="utf-8").rstrip("\n"), version=name)


# --------------------------------------------------------------------------- budget

class Budget:
    """Hard USD cap. Reserve the worst-case cost before a call, settle with the real cost after."""

    def __init__(self, limit_usd: float, spent: float = 0.0):
        self.limit = limit_usd
        self.spent = spent
        self.reserved = 0.0
        self._lock = threading.Lock()

    @property
    def remaining(self) -> float:
        return self.limit - self.spent - self.reserved

    def reserve(self, amount: float) -> None:
        with self._lock:
            if self.spent + self.reserved + amount > self.limit:
                raise BudgetExceeded(
                    f"Budget stop: spent ${self.spent:.4f}, reserved ${self.reserved:.4f}, "
                    f"next call may cost ${amount:.4f}, limit ${self.limit:.4f}")
            self.reserved += amount

    def settle(self, reserved: float, cost: float) -> None:
        with self._lock:
            self.reserved -= reserved
            self.spent += cost


# --------------------------------------------------------------------------- client

@dataclass
class CallResult:
    http: int | None
    data: dict | None = None
    message: dict = field(default_factory=dict)
    finish_reason: str | None = None
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    provider: str | None = None
    error: str | None = None
    attempts: int = 1

    @property
    def ok(self) -> bool:
        return self.http == 200 and self.error is None


class OpenRouterClient:
    def __init__(self, api_key: str, *, model: str = DEFAULT_MODEL, temperature: float = 0.0,
                 max_tokens: int = 4096, budget: Budget | None = None, base_url: str = DEFAULT_BASE_URL,
                 transport: httpx.BaseTransport | None = None,
                 max_price: tuple[float, float] = (0.75e-6, 3.30e-6),
                 transport_retries: int = 3, sleep: Callable[[float], None] = time.sleep):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.budget = budget or Budget(float("inf"))
        self.max_price = max_price  # (in, out) $/token of the dearest endpoint, for the worst case
        self.transport_retries = transport_retries
        self.sleep = sleep
        self.http = httpx.Client(
            base_url=base_url, transport=transport,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(300.0, connect=30.0))

    def close(self) -> None:
        self.http.close()

    def body(self, messages: list[dict], *, temperature: float | None = None,
             max_tokens: int | None = None, **extra) -> dict:
        if "seed" in extra:
            raise ValueError("seed must never be sent (D-10)")
        return {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "provider": {"require_parameters": True},
            "usage": {"include": True},
            **extra,
        }

    def _worst_case(self, body: dict) -> float:
        chars = len(json.dumps(body, ensure_ascii=False))
        return chars * self.max_price[0] + body["max_tokens"] * self.max_price[1]  # 1 token >= 1 char

    def _cost(self, data: dict) -> float:
        usage = data.get("usage") or {}
        if usage.get("cost") is not None:
            return float(usage["cost"])
        return (usage.get("prompt_tokens", 0) * self.max_price[0]
                + usage.get("completion_tokens", 0) * self.max_price[1])

    def chat(self, messages: list[dict], **kw) -> CallResult:
        """POST /chat/completions with transport retries. Raises only BudgetExceeded."""
        body = self.body(messages, **kw)
        reserve = self._worst_case(body)
        self.budget.reserve(reserve)
        cost, latency = 0.0, 0.0
        try:
            for attempt in range(self.transport_retries + 1):
                status, data, error, retry_after = None, None, None, None
                start = time.perf_counter()
                try:
                    resp = self.http.post("/chat/completions", json=body)
                    status = resp.status_code
                    retry_after = resp.headers.get("retry-after")
                    try:
                        data = resp.json()
                    except ValueError:
                        error = f"HTTP {status}: {resp.text[:500]}"
                except httpx.HTTPError as exc:
                    error = f"{type(exc).__name__}: {exc}"
                latency += time.perf_counter() - start
                if isinstance(data, dict) and "error" in data:
                    error = json.dumps(data["error"], ensure_ascii=False)[:1000]
                elif status is not None and status != 200 and error is None:
                    error = f"HTTP {status}"
                if status == 200 and error is None and isinstance(data, dict):
                    cost += self._cost(data)
                retryable = status in RETRYABLE_STATUS or status is None
                if error is not None and retryable and attempt < self.transport_retries:
                    try:
                        wait = float(retry_after) if retry_after else 2.0 ** (attempt + 1)
                    except ValueError:
                        wait = 2.0 ** (attempt + 1)
                    self.sleep(min(wait, 30.0))
                    continue
                return self._result(status, data, error, latency, cost, attempt + 1)
        finally:
            self.budget.settle(reserve, cost)
        raise AssertionError("unreachable")

    @staticmethod
    def _result(status, data, error, latency, cost, attempts) -> CallResult:
        choice = {}
        if isinstance(data, dict) and data.get("choices"):
            choice = data["choices"][0] or {}
        usage = (data or {}).get("usage") or {} if isinstance(data, dict) else {}
        return CallResult(
            http=status, data=data if isinstance(data, dict) else None,
            message=choice.get("message") or {}, finish_reason=choice.get("finish_reason"),
            latency_s=round(latency, 3), tokens_in=usage.get("prompt_tokens") or 0,
            tokens_out=usage.get("completion_tokens") or 0,
            reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
            cost_usd=cost, provider=data.get("provider") if isinstance(data, dict) else None,
            error=error, attempts=attempts)


# --------------------------------------------------------------------------- usage

@dataclass
class Usage:
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    n_calls: int = 0
    providers: list = field(default_factory=list)
    http: list = field(default_factory=list)

    def add(self, call: CallResult) -> None:
        self.latency_s = round(self.latency_s + call.latency_s, 3)
        self.tokens_in += call.tokens_in
        self.tokens_out += call.tokens_out
        self.reasoning_tokens += call.reasoning_tokens
        self.cost_usd += call.cost_usd
        self.n_calls += 1
        self.providers.append(call.provider)
        self.http.append(call.http)


def sum_usage(calls: list[CallResult]) -> Usage:
    usage = Usage()
    for call in calls:
        usage.add(call)
    return usage


# --------------------------------------------------------------------------- validation

def parse_json(content: str | None):
    """Parse a JSON value from model text: bare, fenced, or the outermost ``{...}``. None if it fails."""
    if not content:
        return None
    try:
        return json.loads(content)
    except ValueError:
        pass
    fenced = re.search(r"```(?:json)?\s*(.*?)```", content, re.S)
    candidate = fenced.group(1) if fenced else content[content.find("{"): content.rfind("}") + 1]
    try:
        return json.loads(candidate)
    except ValueError:
        return None


def schema_errors(validator, instance) -> list[str]:
    return [f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}"
            for e in validator.iter_errors(instance)]


@dataclass
class Validated:
    value: object
    errors: list[str]
    messages: list[dict]
    calls: list[CallResult]

    @property
    def valid(self) -> bool:
        return not self.errors and bool(self.calls) and self.calls[-1].ok


def complete_validated(client, messages: list[dict], check: Callable[[str | None], tuple[object, list[str]]],
                       *, max_retries: int = 2, **body_extra) -> Validated:
    """Call, validate with ``check(content) -> (value, errors)``, retry at most ``max_retries`` times.

    Each retry appends the model's output and the validation errors. An HTTP error is not
    retried with feedback (a new message would not fix it). ``messages`` in the result includes
    the final assistant reply.
    """
    messages = list(messages)
    calls: list[CallResult] = []
    value, errors = None, ["no attempt"]
    for _ in range(max_retries + 1):
        call = client.chat(messages, **body_extra)
        calls.append(call)
        content = call.message.get("content")
        if not call.ok:
            errors = [f"HTTP {call.http}: {call.error}"]
            break
        messages.append({"role": "assistant", "content": content or ""})
        value, errors = check(content)
        if not errors:
            break
        if len(calls) <= max_retries:
            messages.append({"role": "user", "content": "Your answer was rejected:\n- " + "\n- ".join(errors)
                             + "\nReturn the corrected JSON object only."})
    return Validated(value if not errors else None, errors, messages, calls)


# --------------------------------------------------------------------------- traces

def trace(stage: str, messages: list[dict]) -> dict:
    """SPEC 3.5 call record: every message verbatim. Writing the JSONL file is T-019."""
    return {"stage": stage, "messages": copy.deepcopy(messages)}
