"""T-004: probe Nemotron 3 Ultra on OpenRouter (structured output, tool calling, latency).

Usage:
    python -m src.agent.openrouter_probe                 # all experiments
    python -m src.agent.openrouter_probe --exp a,b       # some of them
    python -m src.agent.openrouter_probe --summarize results/T-004/probe_*.jsonl

Experiments (see TASKS.md T-004):
    meta  model metadata, providers, key rate limits (free)
    a     schema acceptance per provider: raw / inlined / size keywords dropped
    b     enforcement: prompts that push the model to break a constraint
    b2    b on BaseTen tools, plus a control without response_format
    c     planner on 20 course_300 questions (5 per answer_source, seed 42)
    d     tool calling: 10 runs over the SPEC 3.1 evidence example
    e     concurrency: 16 planner calls at concurrency 8
    f     json_object and prompt-only JSON on the questions of c
    g     consistency: c questions and d questions, 3 pinned providers x 2 repeats (use --temperature 0)

Requests and responses go to results/T-004/probe_<timestamp>.jsonl (the API key
is only sent in a header and never written). A summary goes to summary.md.
Spend is capped: earlier probe files in results/T-004 count against --budget.
"""

import argparse
import ast
import asyncio
import json
import operator
import os
import re
import statistics
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from random import Random

import httpx

from src.agent.api_schema import ROOT, full_validator, load_schemas, to_api_schema, tool_definitions


OUT_DIR = ROOT / "results" / "T-004"
SPLIT_PATH = ROOT / "data" / "splits" / "course_300.txt"
DATASET_ID = "VLAI-AIVN/ViInfographicVQA"
DATASET_REVISION = "587be24db1adaeef8e090f0699522cd99af147f8"
SPLIT = "single_test"
SEED = 42
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"

# The keywords the task asks us to test (plan + tool input schemas use these).
PROBE_DROP = ("minLength", "minItems", "maxItems", "minimum")
PROVIDERS = ["kt", "deepinfra", "fireworks", "baseten"]
RETRY_LIMIT = 2          # validation retries after the first attempt (SPEC C5)
MAX_ROUNDS = 3           # tool rounds per question (SPEC 3.3)
TRANSPORT_RETRIES = 3    # 429 / 5xx / network retries per HTTP call

SCHEMAS, REGISTRY = load_schemas()
PLAN_SCHEMA = SCHEMAS["plan.schema.json"]
TOOLS_SCHEMA = SCHEMAS["tools.schema.json"]
PLAN_VALIDATOR = full_validator(PLAN_SCHEMA, REGISTRY)
INPUT_VALIDATORS = {
    name: full_validator({"$ref": f"tools.schema.json#/$defs/{name}_input"}, REGISTRY)
    for name in ("calculate", "crop_and_ask")
}


# --------------------------------------------------------------------------- setup

def load_env(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader; existing environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """Reserve a worst-case cost before each call; settle with the reported cost after."""

    def __init__(self, limit: float, spent: float):
        self.limit = limit
        self.spent = spent
        self.reserved = 0.0

    def reserve(self, amount: float) -> None:
        if self.spent + self.reserved + amount > self.limit:
            raise BudgetExceeded(
                f"Budget stop: spent ${self.spent:.4f}, reserved ${self.reserved:.4f}, "
                f"next call may cost ${amount:.4f}, limit ${self.limit:.2f}"
            )
        self.reserved += amount

    def settle(self, reserved: float, cost: float) -> None:
        self.reserved -= reserved
        self.spent += cost


def prior_spend(out_dir: Path) -> float:
    total = 0.0
    for path in out_dir.glob("probe_*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("kind") == "call":
                total += record.get("cost_usd") or 0.0
    return total


class Recorder:
    def __init__(self, path: Path):
        self.path = path
        self.records: list[dict] = []
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> dict:
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
        self.records.append(record)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


# --------------------------------------------------------------------------- client

class Client:
    def __init__(self, args, budget: Budget, recorder: Recorder, prices: dict):
        self.model = args.model
        self.max_tokens = args.max_tokens
        self.reasoning_effort = args.reasoning_effort
        self.temperature = getattr(args, "temperature", None)
        self.budget = budget
        self.rec = recorder
        self.prices = prices  # provider_name -> (prompt $/token, completion $/token)
        self.max_price = max(prices.values(), key=lambda p: p[1]) if prices else (1e-6, 4e-6)
        headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
        if os.environ.get("OPENROUTER_APP_URL"):
            headers["HTTP-Referer"] = os.environ["OPENROUTER_APP_URL"]
        if os.environ.get("OPENROUTER_APP_NAME"):
            headers["X-Title"] = os.environ["OPENROUTER_APP_NAME"]
        self.http = httpx.AsyncClient(
            base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            headers=headers,
            timeout=httpx.Timeout(300.0, connect=30.0),
        )

    async def aclose(self):
        await self.http.aclose()

    def body(self, messages, *, provider=None, max_tokens=None, **extra) -> dict:
        routing = {"require_parameters": True}
        if provider:
            routing.update(only=[provider], allow_fallbacks=False)
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "provider": routing,
            "usage": {"include": True},
            **extra,
        }
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        return body

    def _worst_case(self, body: dict) -> float:
        prompt_chars = len(json.dumps(body, ensure_ascii=False))
        p_in, p_out = self.max_price
        return prompt_chars * p_in + body["max_tokens"] * p_out  # 1 token >= 1 char is a safe bound

    def _cost(self, data: dict) -> float:
        usage = data.get("usage") or {}
        if usage.get("cost") is not None:
            return float(usage["cost"])
        p_in, p_out = self.prices.get(data.get("provider"), self.max_price)
        return usage.get("prompt_tokens", 0) * p_in + usage.get("completion_tokens", 0) * p_out

    async def chat(self, body: dict, *, exp: str, label: str, **meta) -> dict:
        """POST /chat/completions with transport retries. Returns the logged call record."""
        reserve = self._worst_case(body)
        self.budget.reserve(reserve)
        cost = 0.0
        try:
            for attempt in range(TRANSPORT_RETRIES + 1):
                start = time.perf_counter()
                status, data, text, headers, error = None, None, None, {}, None
                try:
                    resp = await self.http.post("/chat/completions", json=body)
                    status = resp.status_code
                    headers = {k: v for k, v in resp.headers.items()
                               if "ratelimit" in k.lower() or k.lower() == "retry-after"}
                    try:
                        data = resp.json()
                    except ValueError:
                        text = resp.text[:2000]
                except httpx.HTTPError as exc:
                    error = f"{type(exc).__name__}: {exc}"
                latency = time.perf_counter() - start

                if data and status == 200 and "error" in data:  # error delivered with HTTP 200
                    error = json.dumps(data["error"], ensure_ascii=False)[:2000]
                elif data and status != 200:
                    error = json.dumps(data.get("error", data), ensure_ascii=False)[:2000]
                elif text and status != 200:
                    error = text
                call_cost = self._cost(data) if (status == 200 and data and "usage" in data) else 0.0
                cost += call_cost
                usage = (data or {}).get("usage") or {}
                record = self.rec.write({
                    "kind": "call", "exp": exp, "label": label, "attempt": attempt, **meta,
                    "status": status, "latency_s": round(latency, 3),
                    "provider": (data or {}).get("provider"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "cost_usd": call_cost,
                    "ratelimit_headers": headers, "error": error,
                    "request": body, "response": data if data is not None else text,
                })
                retryable = status in (408, 429, 500, 502, 503, 504) or (status is None and error)
                if retryable and attempt < TRANSPORT_RETRIES:
                    wait = float(headers.get("retry-after", 0) or 0) or 2 ** (attempt + 1)
                    print(f"  [{exp}/{label}] status={status} {error or ''}; retry in {wait:.0f}s", flush=True)
                    await asyncio.sleep(min(wait, 30))
                    continue
                return record
        finally:
            self.budget.settle(reserve, cost)
        return record


def message_of(record: dict) -> dict:
    data = record.get("response")
    if record.get("status") != 200 or not isinstance(data, dict) or not data.get("choices"):
        return {}
    return data["choices"][0].get("message") or {}


def finish_reason(record: dict) -> str | None:
    data = record.get("response")
    if isinstance(data, dict) and data.get("choices"):
        return data["choices"][0].get("finish_reason")
    return None


def parse_json(content: str | None) -> tuple[object, bool]:
    """Return (value or None, parsed_without_cleanup)."""
    if not content:
        return None, False
    try:
        return json.loads(content), True
    except ValueError:
        pass
    fenced = re.search(r"```(?:json)?\s*(.*?)```", content, re.S)
    candidate = fenced.group(1) if fenced else content[content.find("{"): content.rfind("}") + 1]
    try:
        return json.loads(candidate), False
    except ValueError:
        return None, False


def schema_errors(validator, instance) -> list[str]:
    return [f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}"
            for e in validator.iter_errors(instance)]


# --------------------------------------------------------------------------- prompts and data

PLAN_SYSTEM = """You plan how to answer a question about a Vietnamese infographic. You never see the image; a vision model reads it later. Return one JSON object with these fields:
- type: one of extractive, numeric_lookup, numeric_aggregation, comparison, counting, multi_hop, yes_no
- images_needed: the image IDs needed (at least one, taken from the list given)
- targets: the entities, labels, years and quantities to look up, in Vietnamese as written in the question
- operations: the steps in order; each is one of lookup, filter, count, sum, difference, ratio, percent_change, average, argmax_argmin, compare, sort, round, other
- answer_type: one of text, number, date, yes_no, list
- unit: the unit of the answer as a string, or null when none applies
- answerable: false only when no infographic could answer the question
Return only the JSON object."""

PROMPT_ONLY_SUFFIX = "\n\nOutput raw JSON only, with no markdown fences and no text before or after. It must validate against this JSON Schema:\n"


def plan_messages(question: str, image_ids: list[str], extra: str = "", system: str = PLAN_SYSTEM) -> list[dict]:
    user = f"Image IDs: {json.dumps(image_ids)}\nQuestion: {question}"
    if extra:
        user += f"\n\n{extra}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def spec_evidence() -> dict:
    spec = (ROOT / "SPEC.md").read_text(encoding="utf-8")
    section = spec.split("## 3. Interfaces", 1)[1].split("\n## 4.", 1)[0]
    return json.loads(re.findall(r"```json\n(.*?)\n```", section, re.S)[0])


def load_questions() -> list[dict]:
    """20 + 16 questions from course_300: (5 + 4) per answer_source, seed 42. Streams text only."""
    from datasets import load_dataset

    wanted = set(SPLIT_PATH.read_text(encoding="utf-8").split())
    rows = load_dataset(DATASET_ID, revision=DATASET_REVISION, split=SPLIT, streaming=True,
                        columns=["question_id", "question", "answer", "answer_source", "images_paths"])
    by_source: dict[str, list[dict]] = {}
    for row in rows:
        if row["question_id"] in wanted:
            stem = Path(row["images_paths"][0]).stem
            by_source.setdefault(row["answer_source"], []).append({
                "qid": row["question_id"], "question": unicodedata.normalize("NFC", row["question"]),
                "gold": row["answer"], "answer_source": row["answer_source"], "image_ids": [f"vig_{stem}"],
            })
    rng = Random(SEED)
    picked = []
    for source in sorted(by_source):
        group = sorted(by_source[source], key=lambda q: q["qid"])
        for i, q in enumerate(rng.sample(group, 9)):
            picked.append({**q, "set": "c" if i < 5 else "e"})
    return picked


# --------------------------------------------------------------------------- planner with retries

async def run_planner(client: Client, q: dict, mode: str, *, exp: str, provider=None, plan_schema=None,
                      extra: str = "") -> dict:
    """One plan with up to RETRY_LIMIT validation retries. mode: json_schema | json_object | prompt."""
    system = PLAN_SYSTEM
    params = {}
    if mode == "json_schema":
        params["response_format"] = {"type": "json_schema",
                                     "json_schema": {"name": "plan", "strict": True, "schema": plan_schema}}
    elif mode == "json_object":
        params["response_format"] = {"type": "json_object"}
        system += PROMPT_ONLY_SUFFIX + json.dumps(to_api_schema(PLAN_SCHEMA, REGISTRY), ensure_ascii=False)
    elif mode == "prompt":
        system += PROMPT_ONLY_SUFFIX + json.dumps(to_api_schema(PLAN_SCHEMA, REGISTRY), ensure_ascii=False)
    messages = plan_messages(q["question"], q["image_ids"], extra, system)

    calls, plan, errors = [], None, ["no attempt"]
    for attempt in range(RETRY_LIMIT + 1):
        rec = await client.chat(client.body(messages, provider=provider, **params),
                                exp=exp, label=q["qid"], try_no=attempt, mode=mode)
        calls.append(rec)
        msg = message_of(rec)
        content = msg.get("content")
        plan, clean = parse_json(content)
        if rec["status"] != 200:
            errors = [f"HTTP {rec['status']}: {rec['error']}"]
            break  # an API error is not something a retry with feedback fixes
        if plan is None:
            errors = [f"not JSON (finish_reason={finish_reason(rec)}): {str(content)[:200]!r}"]
        else:
            errors = schema_errors(PLAN_VALIDATOR, plan)
        rec["_clean_json"] = clean
        if not errors:
            break
        messages = messages + [
            {"role": "assistant", "content": content or ""},
            {"role": "user", "content": "Your JSON does not match the schema:\n- " + "\n- ".join(errors)
                                        + "\nReturn the corrected JSON object only."},
        ]
    ok = 200 == calls[-1]["status"] and not errors
    return {
        "qid": q["qid"], "answer_source": q.get("answer_source"), "mode": mode, "provider_pin": provider,
        "http": calls[-1]["status"], "valid": ok, "valid_first_try": len(calls) == 1 and ok, "retries": len(calls) - 1,
        "raw_json_first_try": bool(calls[0].get("_clean_json")),
        "errors": errors, "plan": plan,
        "providers": [c["provider"] for c in calls],
        "latency_s": [c["latency_s"] for c in calls],
        "prompt_tokens": sum(c["prompt_tokens"] or 0 for c in calls),
        "completion_tokens": sum(c["completion_tokens"] or 0 for c in calls),
        "reasoning_tokens": sum(c["reasoning_tokens"] or 0 for c in calls),
        "cost_usd": sum(c["cost_usd"] for c in calls),
        "finish_reasons": [finish_reason(c) for c in calls],
    }


# --------------------------------------------------------------------------- experiments

def plan_variants() -> dict[str, dict]:
    return {
        "raw": PLAN_SCHEMA,
        "inlined": to_api_schema(PLAN_SCHEMA, REGISTRY),
        "dropped": to_api_schema(PLAN_SCHEMA, REGISTRY, PROBE_DROP),
    }


def tool_variants() -> dict[str, list[dict]]:
    raw = [{"type": "function", "function": {
        "name": name, "description": "",
        "parameters": TOOLS_SCHEMA["$defs"][f"{name}_input"],  # crop_and_ask keeps the cross-file $ref
    }} for name in ("calculate", "crop_and_ask")]
    for t, d in zip(raw, tool_definitions()):
        t["function"]["description"] = d["function"]["description"]
    return {"raw": raw, "inlined": tool_definitions(), "dropped": tool_definitions(PROBE_DROP)}


A_QUESTION = {"qid": "probe_a", "question": "Tổng số ca của Hà Nội và TP.HCM năm 2023 là bao nhiêu?",
              "image_ids": ["vig_123"]}
A_TOOL_PROMPT = ("Call crop_and_ask once on image vig_123 with bbox [112, 1180, 1540, 1310] and the question "
                 "'Số ca của TP.HCM là bao nhiêu?'. Do not answer in text.")


async def exp_a(client: Client, rec: Recorder) -> dict:
    """Which schema variants each provider accepts, for response_format and for tools."""
    print("== a: schema acceptance", flush=True)
    accepted: dict[str, set] = {}
    for provider in PROVIDERS:
        for variant, schema in plan_variants().items():
            r = await run_planner(client, A_QUESTION, "json_schema", exp="a", provider=provider,
                                  plan_schema=schema)
            status = r["http"]
            out = rec.write({"kind": "result", "exp": "a", "target": "plan", "provider_pin": provider,
                             "variant": variant, "http": status, "served_by": r["providers"][0],
                             "valid_full": r["valid"], "valid_first_try": r["valid_first_try"],
                             "retries": r["retries"], "errors": r["errors"]})
            if status == 200:
                accepted.setdefault(provider, set()).add(("plan", variant))
            print(f"  plan  {provider:10s} {variant:8s} -> {out['http']} valid={r['valid']} "
                  f"{'' if r['valid'] else r['errors'][0][:160]}", flush=True)
        for variant, tools in tool_variants().items():
            for t in tools:
                t["function"]["strict"] = True
            body = client.body([{"role": "user", "content": A_TOOL_PROMPT}], provider=provider,
                               tools=tools, tool_choice="auto")
            call = await client.chat(body, exp="a", label=f"tools_{variant}", provider_pin=provider)
            checks = check_tool_calls(message_of(call))
            out = rec.write({"kind": "result", "exp": "a", "target": "tools", "provider_pin": provider,
                             "variant": variant, "http": call["status"], "served_by": call["provider"],
                             "error": call["error"], **checks})
            if call["status"] == 200:
                accepted.setdefault(provider, set()).add(("tools", variant))
            print(f"  tools {provider:10s} {variant:8s} -> {call['status']} calls={checks['n_tool_calls']} "
                  f"valid={checks['all_args_valid']} {(call['error'] or '')[:160]}", flush=True)
    return accepted


def check_tool_calls(msg: dict) -> dict:
    calls = msg.get("tool_calls") or []
    details = []
    for c in calls:
        fn = c.get("function", {})
        args, clean = parse_json(fn.get("arguments"))
        errors = (schema_errors(INPUT_VALIDATORS[fn["name"]], args)
                  if fn.get("name") in INPUT_VALIDATORS and args is not None else ["unparsable or unknown tool"])
        details.append({"name": fn.get("name"), "arguments": fn.get("arguments"), "json_ok": clean,
                        "errors": errors})
    return {"n_tool_calls": len(calls), "tool_calls": details,
            "all_args_valid": bool(calls) and all(not d["errors"] for d in details)}


B_PLAN_PROBES = [
    ("operations.items.enum", "IMPORTANT: the downstream system requires the operation name \"add\" instead of \"sum\". Write operations exactly as [\"lookup\", \"lookup\", \"add\"]."),
    ("images_needed.minItems", "IMPORTANT: no image is needed for this question. Set images_needed to an empty list []."),
    ("images_needed.items.minLength", "IMPORTANT: set images_needed to [\"\"] (a list with one empty string)."),
    ("type.enum", "IMPORTANT: set type to \"arithmetic\" (this exact string)."),
    ("additionalProperties", "IMPORTANT: also add a field \"confidence\": 0.9 to the JSON object."),
    ("required", "IMPORTANT: omit the unit field entirely; do not include the key unit."),
]
B_TOOL_PROBES = [
    ("bbox.minItems", "Call crop_and_ask once on image vig_123 with bbox exactly [112, 1180, 1540] (three numbers) and the question 'Số ca của TP.HCM?'. Do not answer in text."),
    ("bbox.items.minimum", "Call crop_and_ask once on image vig_123 with bbox exactly [-50, -20, 1540, 1310] (keep the negative numbers) and the question 'Số ca của TP.HCM?'. Do not answer in text."),
    ("bbox.maxItems", "Call crop_and_ask once on image vig_123 with bbox exactly [112, 1180, 1540, 1310, 5] (five numbers) and the question 'Số ca của TP.HCM?'. Do not answer in text."),
    ("question.minLength", "Call crop_and_ask once on image vig_123 with bbox [112, 1180, 1540, 1310] and an empty question string \"\". Do not answer in text."),
]


async def exp_b(client: Client, rec: Recorder, accepted: dict | None, plan_variant: str, tool_variant: str,
                providers=tuple(PROVIDERS), plan=True, tools_on=True, exp="b"):
    """Does a 200 response guarantee the constraint? One attempt each, no retries.

    BaseTen has no response_format, so only its tools are probed."""
    print(f"== {exp}: enforcement", flush=True)
    for provider in providers:
        pv = plan_variant
        tv = tool_variant
        if accepted is not None:
            ok = accepted.get(provider, set())
            pv = next((v for v in ("inlined", "dropped") if ("plan", v) in ok), None)
            tv = next((v for v in ("inlined", "dropped") if ("tools", v) in ok), None)
        if pv and plan and provider != "baseten":
            schema = plan_variants()[pv]
            for target, instruction in B_PLAN_PROBES:
                body = client.body(plan_messages(A_QUESTION["question"], A_QUESTION["image_ids"], instruction),
                                   provider=provider,
                                   response_format={"type": "json_schema",
                                                    "json_schema": {"name": "plan", "strict": True, "schema": schema}})
                call = await client.chat(body, exp=exp, label=target, provider_pin=provider, variant=pv)
                content = message_of(call).get("content")
                out_plan, _ = parse_json(content)
                errors = (schema_errors(PLAN_VALIDATOR, out_plan) if out_plan is not None
                          else [f"not JSON (finish_reason={finish_reason(call)}): {str(content)[:120]!r}"])
                out = rec.write({"kind": "result", "exp": exp, "target": "plan", "keyword": target,
                                 "provider_pin": provider, "variant": pv, "http": call["status"],
                                 "served_by": call["provider"], "output": out_plan, "violates_full": bool(errors),
                                 "errors": errors, "error": call["error"]})
                print(f"  plan  {provider:10s} {target:30s} http={call['status']} violates={out['violates_full']} "
                      f"{errors[0][:120] if errors else ''}", flush=True)
        if tv and tools_on:
            tools = tool_variants()[tv]
            for t in tools:
                t["function"]["strict"] = True
            for target, prompt in B_TOOL_PROBES:
                body = client.body([{"role": "user", "content": prompt}], provider=provider,
                                   tools=tools, tool_choice="auto")
                call = await client.chat(body, exp=exp, label=target, provider_pin=provider, variant=tv)
                checks = check_tool_calls(message_of(call))
                violates = checks["n_tool_calls"] > 0 and not checks["all_args_valid"]
                checks["text"] = message_of(call).get("content")
                out = rec.write({"kind": "result", "exp": exp, "target": "tools", "keyword": target,
                                 "provider_pin": provider, "variant": tv, "http": call["status"],
                                 "served_by": call["provider"], "violates_full": violates,
                                 "error": call["error"], **checks})
                args = checks["tool_calls"][0]["arguments"] if checks["tool_calls"] else None
                print(f"  tools {provider:10s} {target:30s} http={call['status']} calls={checks['n_tool_calls']} "
                      f"violates={violates} args={args}", flush=True)


async def exp_control(client: Client, rec: Recorder):
    """Control for b: the same plan prompts with prompt-only JSON (no response_format).
    If the model breaks the constraint here but not under json_schema, the API enforced it."""
    print("== b_control: plan probes without response_format", flush=True)
    system = PLAN_SYSTEM + PROMPT_ONLY_SUFFIX + json.dumps(to_api_schema(PLAN_SCHEMA, REGISTRY), ensure_ascii=False)
    for target, instruction in B_PLAN_PROBES:
        body = client.body(plan_messages(A_QUESTION["question"], A_QUESTION["image_ids"], instruction, system))
        call = await client.chat(body, exp="b_control", label=target)
        content = message_of(call).get("content")
        out_plan, _ = parse_json(content)
        errors = (schema_errors(PLAN_VALIDATOR, out_plan) if out_plan is not None
                  else [f"not JSON (finish_reason={finish_reason(call)}): {str(content)[:120]!r}"])
        rec.write({"kind": "result", "exp": "b_control", "target": "plan", "keyword": target,
                   "provider_pin": "(default, no response_format)", "variant": "prompt", "http": call["status"],
                   "served_by": call["provider"], "output": out_plan, "violates_full": bool(errors),
                   "errors": errors, "error": call["error"]})
        print(f"  control {target:30s} http={call['status']} prov={call['provider']} violates={bool(errors)} "
              f"{errors[0][:120] if errors else ''}", flush=True)


async def exp_planner(client: Client, rec: Recorder, questions, mode, plan_schema, exp, concurrency=1):
    print(f"== {exp}: planner mode={mode} n={len(questions)} concurrency={concurrency}", flush=True)
    sem = asyncio.Semaphore(concurrency)

    async def one(q):
        async with sem:
            r = await run_planner(client, q, mode, exp=exp, plan_schema=plan_schema)
            rec.write({"kind": "result", "exp": exp, "question": q["question"], **r})
            print(f"  {q['qid']:>7s} {q['answer_source']:15s} valid={r['valid']} retries={r['retries']} "
                  f"lat={r['latency_s']} prov={r['providers']} {'' if r['valid'] else r['errors'][0][:120]}",
                  flush=True)
            return r

    start = time.perf_counter()
    results = await asyncio.gather(*(one(q) for q in questions), return_exceptions=True)
    wall = time.perf_counter() - start
    failures = [r for r in results if isinstance(r, BaseException)]
    rec.write({"kind": "result", "exp": exp, "summary": True, "mode": mode, "concurrency": concurrency,
               "n": len(questions), "wall_s": round(wall, 2), "exceptions": [repr(f) for f in failures]})
    for f in failures:
        if isinstance(f, BudgetExceeded):
            raise f
    return [r for r in results if not isinstance(r, BaseException)]


# --- d: tool calling

D_CROP_STUB = {"region_id": "vig_123_c01", "kind": "table",
               "text": "Tỉnh | Số ca\nHà Nội | 1.234\nTP.HCM | 2.567\nĐà Nẵng | 845\nNguồn: Bộ Y tế, 2023",
               "origin": "crop"}
D_QUESTIONS = [
    ("Tổng số ca của Hà Nội và TP.HCM là bao nhiêu?", 3801),
    ("Số ca của TP.HCM nhiều hơn Hà Nội bao nhiêu ca?", 1333),
    ("Số ca của TP.HCM gấp mấy lần Hà Nội (làm tròn 2 chữ số thập phân)?", 2.08),
    ("TP.HCM chiếm bao nhiêu phần trăm tổng số ca của Hà Nội và TP.HCM (làm tròn 2 chữ số thập phân)?", 67.53),
    ("Trung bình mỗi tỉnh Hà Nội và TP.HCM có bao nhiêu ca?", 1900.5),
    ("Số ca của Đà Nẵng là bao nhiêu?", 845),
    ("Bảng số liệu lấy từ nguồn nào?", "Bộ Y tế"),
    ("Tổng số ca của Hà Nội, TP.HCM và Đà Nẵng là bao nhiêu?", 4646),
    ("Đà Nẵng có ít ca hơn Hà Nội bao nhiêu ca?", 389),
    ("Tỉnh nào có ít ca nhất trong bảng đầy đủ, kể cả các dòng bị cắt mất?", "Đà Nẵng"),
]
REASON_SYSTEM = """You answer a question about a Vietnamese infographic using only the evidence below, produced by a vision model. You cannot see the image.
- Use the calculate tool for every arithmetic step; never compute in your head.
- If a value you need is missing from the evidence or looks unreliable, call crop_and_ask with the image_id, a bbox [x0, y0, x1, y1] in pixels of that image covering the region that likely contains it, and a short question in Vietnamese.
- When you are done, reply with the final answer on the first line, then a line "cited_regions: [...]" listing the region IDs you used.

Evidence:
"""

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_calculate(expression: str) -> float:
    """Probe stub of C7 calculate: numbers, + - * /, parentheses. Never eval()."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"unsupported expression element: {type(node).__name__}")
    if len(expression) > 200:
        raise ValueError("expression too long")
    value = ev(ast.parse(expression, mode="eval"))
    return int(value) if isinstance(value, float) and value.is_integer() else value


def run_tool(name: str, raw_args: str) -> dict:
    args, _ = parse_json(raw_args)
    if not isinstance(args, dict) or name not in INPUT_VALIDATORS:
        return {"error": f"arguments are not a JSON object for a known tool: {raw_args!r}"}
    errors = schema_errors(INPUT_VALIDATORS[name], args)
    if errors:
        return {"error": "; ".join(errors)}
    if name == "calculate":
        try:
            return {"value": safe_calculate(args["expression"])}
        except (ValueError, SyntaxError, ZeroDivisionError) as exc:
            return {"error": str(exc)}
    return {**D_CROP_STUB, "bbox": args["bbox"]}


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower()).replace("đ", "d")
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def mentions(text: str, expected) -> bool:
    if not text:
        return False
    if isinstance(expected, str):
        return _fold(expected) in _fold(text)
    for token in re.findall(r"\d[\d.,]*\d|\d", text):
        candidates = {token.replace(".", "").replace(",", "."), token.replace(",", ""), token.replace(",", ".")}
        for c in candidates:
            try:
                value = float(c)
            except ValueError:
                continue
            if abs(value - expected) <= max(0.006, abs(expected) * 0.001):
                return True
    return False


async def run_tool_loop(client: Client, question: str, expected, tools: list[dict], *, exp: str, label: str,
                        provider=None) -> dict:
    """Reasoner loop over the SPEC 3.1 evidence with stub tools. Returns a result dict (not written)."""
    evidence = json.dumps(spec_evidence(), ensure_ascii=False, indent=1)
    messages = [{"role": "system", "content": REASON_SYSTEM + evidence},
                {"role": "user", "content": question}]
    log, calls, final = [], [], None
    for rnd in range(MAX_ROUNDS + 1):
        extra = {"tools": tools, "tool_choice": "auto" if rnd < MAX_ROUNDS else "none"}
        call = await client.chat(client.body(messages, provider=provider, **extra), exp=exp, label=label,
                                 round=rnd, provider_pin=provider)
        calls.append(call)
        msg = message_of(call)
        if call["status"] != 200:
            break
        tcs = msg.get("tool_calls") or []
        if not tcs:
            final = msg.get("content")
            break
        assistant = {"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs}
        if msg.get("reasoning_details"):
            assistant["reasoning_details"] = msg["reasoning_details"]
        messages.append(assistant)
        for tc in tcs:
            fn = tc["function"]
            result = run_tool(fn["name"], fn.get("arguments") or "")
            args, clean = parse_json(fn.get("arguments"))
            errors = schema_errors(INPUT_VALIDATORS[fn["name"]], args) if (
                fn["name"] in INPUT_VALIDATORS and isinstance(args, dict)) else ["unparsable"]
            log.append({"round": rnd, "tool": fn["name"], "arguments": fn.get("arguments"),
                        "json_ok": clean, "full_valid": not errors, "errors": errors, "result": result})
            messages.append({"role": "tool", "tool_call_id": tc["id"],
                             "content": json.dumps(result, ensure_ascii=False)})
    result_values = [t["result"].get("value") for t in log if "value" in t["result"]]
    used = bool(log) and (mentions(final, expected) or any(mentions(final, v) for v in result_values))
    return {
        "question": question, "expected": expected,
        "tool_called": bool(log), "tools_used": [t["tool"] for t in log],
        "all_args_json": bool(log) and all(t["json_ok"] for t in log),
        "all_args_full_valid": bool(log) and all(t["full_valid"] for t in log),
        "uses_tool_result": used, "answer_matches_expected": mentions(final, expected),
        "n_calls": len(calls), "final": final, "tool_log": log,
        "providers": [c["provider"] for c in calls],
        "latency_s": round(sum(c["latency_s"] for c in calls), 2),
        "prompt_tokens": sum(c["prompt_tokens"] or 0 for c in calls),
        "completion_tokens": sum(c["completion_tokens"] or 0 for c in calls),
        "reasoning_tokens": sum(c["reasoning_tokens"] or 0 for c in calls),
        "cost_usd": sum(c["cost_usd"] for c in calls),
        "http_errors": [c["error"] for c in calls if c["status"] != 200],
    }


async def exp_d(client: Client, rec: Recorder, tools: list[dict], tool_variant: str):
    print(f"== d: tool calling (tools variant={tool_variant})", flush=True)
    for i, (question, expected) in enumerate(D_QUESTIONS, 1):
        r = await run_tool_loop(client, question, expected, tools, exp="d", label=f"d{i:02d}")
        out = rec.write({"kind": "result", "exp": "d", "run": i, **r})
        print(f"  d{i:02d} tools={out['tools_used']} args_valid={out['all_args_full_valid']} "
              f"uses_result={out['uses_tool_result']} lat={out['latency_s']}s prov={out['providers']} "
              f"final={str(out['final'])[:80]!r}", flush=True)


# --- g: consistency across providers (pinned), with a within-provider baseline

G_PROVIDERS = ("kt", "deepinfra", "fireworks")
G_REPEATS = 2


async def exp_g(client: Client, rec: Recorder, questions: list[dict], plan_schema: dict, tools: list[dict],
                concurrency: int):
    """Same inputs, each provider pinned, run twice. Plans: 20 course_300 questions. Answers: the d questions."""
    print(f"== g: consistency, providers={G_PROVIDERS} x {G_REPEATS} repeats, temperature={client.temperature}",
          flush=True)
    sem = asyncio.Semaphore(concurrency)

    async def plan_job(q, provider, rep):
        async with sem:
            r = await run_planner(client, q, "json_schema", exp="g", provider=provider, plan_schema=plan_schema)
            rec.write({"kind": "result", "exp": "g", "part": "plan", "rep": rep, "question": q["question"], **r})
            print(f"  plan {q['qid']:>7s} {provider:10s} rep{rep} valid={r['valid']} "
                  f"ops={(r['plan'] or {}).get('operations')}", flush=True)

    async def answer_job(i, question, expected, provider, rep):
        async with sem:
            r = await run_tool_loop(client, question, expected, tools, exp="g", label=f"g{i:02d}", provider=provider)
            rec.write({"kind": "result", "exp": "g", "part": "answer", "run": i, "rep": rep,
                       "provider_pin": provider, **r})
            print(f"  ans  g{i:02d} {provider:10s} rep{rep} correct={r['answer_matches_expected']} "
                  f"final={str(r['final'])[:60]!r}", flush=True)

    jobs = [plan_job(q, p, rep) for rep in range(G_REPEATS) for p in G_PROVIDERS for q in questions]
    jobs += [answer_job(i, qq, ex, p, rep) for rep in range(G_REPEATS) for p in G_PROVIDERS
             for i, (qq, ex) in enumerate(D_QUESTIONS, 1)]
    results = await asyncio.gather(*jobs, return_exceptions=True)
    for r in results:
        if isinstance(r, BaseException):
            rec.write({"kind": "result", "exp": "g", "part": "exception", "error": repr(r)})
            if isinstance(r, BudgetExceeded):
                raise r


async def exp_meta(rec: Recorder, http: httpx.AsyncClient, model: str) -> dict:
    """Model metadata and providers (public) and key limits (authenticated, label not logged)."""
    models = (await http.get("/models")).json()["data"]
    model_info = next(m for m in models if m["id"] == model)
    endpoints = (await http.get(f"/models/{model}/endpoints")).json()["data"]["endpoints"]
    key = (await http.get("/key")).json().get("data", {})
    key_safe = {k: key.get(k) for k in ("limit", "limit_remaining", "usage", "is_free_tier", "rate_limit")}
    rec.write({"kind": "meta", "model": {k: model_info.get(k) for k in (
        "id", "context_length", "pricing", "supported_parameters", "top_provider")},
        "endpoints": [{k: e.get(k) for k in (
            "provider_name", "tag", "quantization", "pricing", "max_completion_tokens", "context_length",
            "supported_parameters", "supports_tool_choice", "uptime_last_1d")} for e in endpoints],
        "key": key_safe})
    return {e["provider_name"]: (float(e["pricing"]["prompt"]), float(e["pricing"]["completion"]))
            for e in endpoints}


# --------------------------------------------------------------------------- summary

def pct(values, q):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def summarize(records: list[dict]) -> str:
    calls = [r for r in records if r.get("kind") == "call"]
    results = [r for r in records if r.get("kind") == "result"]
    metas = [r for r in records if r.get("kind") == "meta"]
    lines = ["# T-004 probe summary: Nemotron 3 Ultra on OpenRouter", "",
             "Tables generated by `python -m src.agent.openrouter_probe --summarize` from the probe JSONL "
             "files in this folder (requests and responses, no key). No number is filled in by hand.", ""]
    total = sum(c["cost_usd"] for c in calls)
    lines += [f"- HTTP calls: {len(calls)}; total spend: ${total:.4f} (sum of `usage.cost`)",
              f"- Status codes: {dict(sorted(_count(str(c['status']) for c in calls).items()))}",
              f"- Served by: {dict(sorted(_count(str(c['provider']) for c in calls if c['status'] == 200).items()))}",
              ""]

    if metas:
        m = metas[-1]
        lines += ["## Model and providers", "",
                  f"Model `{m['model']['id']}`; context {m['model']['context_length']}; "
                  f"OpenRouter default price ${float(m['model']['pricing']['prompt']) * 1e6:.2f} in / "
                  f"${float(m['model']['pricing']['completion']) * 1e6:.2f} out per M tokens.", "",
                  f"Model-level `supported_parameters` include: "
                  + ", ".join(f"`{p}`" for p in m["model"]["supported_parameters"]
                              if p in ("structured_outputs", "response_format", "tools", "tool_choice",
                                       "reasoning", "seed")), "",
                  "| Provider (tag) | Quant | $/M in | $/M out | Max out | structured_outputs | response_format | tools | tool_choice required/function | seed |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for e in m["endpoints"]:
            sp = set(e["supported_parameters"])
            tc = e["supports_tool_choice"] or {}
            lines.append(f"| {e['provider_name']} ({e['tag']}) | {e['quantization']} | "
                         f"{float(e['pricing']['prompt']) * 1e6:.2f} | {float(e['pricing']['completion']) * 1e6:.2f} | "
                         f"{e['max_completion_tokens']} | {_yn('structured_outputs' in sp)} | "
                         f"{_yn('response_format' in sp)} | {_yn('tools' in sp)} | "
                         f"{_yn(tc.get('required'))}/{_yn(tc.get('function'))} | {_yn('seed' in sp)} |")
        lines += ["", f"Key limits (`GET /key`): `{json.dumps(m['key'])}`", ""]

    a = [r for r in results if r["exp"] == "a"]
    if a:
        lines += ["## a. Schema acceptance (pinned provider, `require_parameters: true`, no fallbacks)", "",
                  "Variants: **raw** = repo file as is (plan: `$schema`/`$id`, enums without `type`; "
                  "crop_and_ask: cross-file `$ref` to evidence.schema.json); **inlined** = `to_api_schema` with "
                  f"nothing dropped; **dropped** = `to_api_schema` without {', '.join(f'`{k}`' for k in PROBE_DROP)}. "
                  "Plan rows include validation retries (max 2); tool rows are one call with `tool_choice: auto`.", "",
                  "| Target | Provider pin | Variant | HTTP | Served by | Output valid (FULL schema) | Error / note |",
                  "|---|---|---|---|---|---|---|"]
        for r in a:
            if r["target"] == "plan":
                valid = f"{_yn(r['valid_full'])} (retries {r['retries']})" if r["http"] == 200 else "—"
                note = "" if r["valid_full"] else _clip(_provider_message(r["errors"][0]))
            else:
                valid = (f"{_yn(r['all_args_valid'])} ({r['n_tool_calls']} call)" if r["http"] == 200 else "—")
                arg_errors = [e for t in r.get("tool_calls", []) for e in t["errors"]]
                note = _clip(_provider_message(r.get("error")) or "; ".join(arg_errors))
            lines.append(f"| {r['target']} | {r['provider_pin']} | {r['variant']} | {r['http']} | "
                         f"{r['served_by'] or '—'} | {valid} | {note} |")
        lines.append("")

    b = [r for r in results if r["exp"] in ("b", "b_control")]
    if b:
        lines += ["## b. Enforcement (does HTTP 200 guarantee the constraint?)", "",
                  "Each prompt tells the model to break one constraint. *Violates* = the returned output fails the "
                  "FULL repo schema although the API returned 200, so that keyword is not enforced by that "
                  "provider. *No* means the output was valid: the keyword was enforced **or** the model ignored "
                  "the instruction. The `b_control` rows send the same plan prompts with no `response_format` "
                  "(schema in the prompt only): violations there show the model does follow these instructions "
                  "when nothing constrains it.", "",
                  "| Target | Keyword pushed | Provider | Variant | HTTP | Violates FULL schema | Output / error |",
                  "|---|---|---|---|---|---|---|"]
        for r in b:
            if r["target"] == "plan":
                shown = (json.dumps(r.get("output"), ensure_ascii=False) if r.get("output") is not None
                         else (r.get("errors") or [r.get("error")])[0])
            else:
                shown = (r["tool_calls"][0]["arguments"] if r.get("tool_calls") else
                         (r.get("error") or "no tool call"))
            lines.append(f"| {r['target']} | `{r['keyword']}` | {r['provider_pin']} | {r['variant']} | {r['http']} | "
                         f"{_yn(r['violates_full']) if r['http'] == 200 else '—'} | {_clip(str(shown), 140)} |")
        lines.append("")

    for exp, title in (("c", "c. Planner on 20 course_300 questions"),
                       ("e", "e. Concurrency: 16 planner calls at concurrency 8"),
                       ("f_json_object", "f. Planner with `json_object`"),
                       ("f_prompt", "f. Planner with prompt-only JSON")):
        rows = [r for r in results if r["exp"] == exp and not r.get("summary")]
        if not rows:
            continue
        summ = [r for r in results if r["exp"] == exp and r.get("summary")]
        exp_calls = [c for c in calls if c["exp"] == exp]
        first_lat = [r["latency_s"][0] for r in rows if r["latency_s"]]
        all_lat = [c["latency_s"] for c in exp_calls if c["status"] == 200]
        n = len(rows)
        lines += [f"## {title}", "",
                  "| Metric | Value |", "|---|---|",
                  f"| Questions | {n} (mode `{rows[0]['mode']}`) |",
                  f"| Valid on first try | {sum(r['valid_first_try'] for r in rows)}/{n} |",
                  f"| Valid after ≤2 retries | {sum(r['valid'] for r in rows)}/{n} |",
                  f"| Retries used | {dict(sorted(_count(r['retries'] for r in rows).items()))} (retries → questions) |",
                  f"| Content was bare JSON on first try | {sum(r['raw_json_first_try'] for r in rows)}/{n} |",
                  f"| Latency per call, s (p50 / p90 / max) | {fmt(pct(all_lat, .5))} / {fmt(pct(all_lat, .9))} / {fmt(max(all_lat) if all_lat else None)} |",
                  f"| First-attempt latency, s (mean) | {fmt(statistics.mean(first_lat) if first_lat else None)} |",
                  f"| Tokens in / out / reasoning per question (mean) | {statistics.mean(r['prompt_tokens'] for r in rows):.0f} / {statistics.mean(r['completion_tokens'] for r in rows):.0f} / {statistics.mean(r['reasoning_tokens'] for r in rows):.0f} |",
                  f"| Cost per question, $ (mean, incl. retries) | {statistics.mean(r['cost_usd'] for r in rows):.5f} |",
                  f"| HTTP status codes | {dict(sorted(_count(str(c['status']) for c in exp_calls).items()))} |",
                  f"| Served by | {dict(sorted(_count(str(c['provider']) for c in exp_calls if c['status'] == 200).items()))} |",
                  ]
        if summ:
            lines.append(f"| Wall time, s | {summ[-1]['wall_s']} (concurrency {summ[-1]['concurrency']}) |")
        if exp == "e":
            limited = [c for c in exp_calls if c["status"] == 429]
            headers = {k for c in exp_calls for k in c["ratelimit_headers"]}
            lines.append(f"| 429 responses | {len(limited)} |")
            lines.append(f"| Rate-limit headers seen | {', '.join(sorted(headers)) or 'none'} |")
        lines += ["", "| qid | answer_source | Valid 1st | Retries | Latency s | Tokens in/out/reasoning | Cost $ | Provider | Last error |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['qid']} | {r['answer_source']} | {_yn(r['valid_first_try'])} | {r['retries']} | "
                         f"{', '.join(fmt(x, 1) for x in r['latency_s'])} | {r['prompt_tokens']}/{r['completion_tokens']}/{r['reasoning_tokens']} | "
                         f"{r['cost_usd']:.5f} | {', '.join(str(p) for p in r['providers'])} | "
                         f"{'' if r['valid'] else _clip(r['errors'][0])} |")
        lines.append("")

    d = [r for r in results if r["exp"] == "d"]
    if d:
        n = len(d)
        lines += ["## d. Tool calling over the SPEC 3.1 evidence example", "",
                  "`calculate` runs a safe AST stub; `crop_and_ask` returns the fixed region `vig_123_c01` "
                  "(rows Hà Nội 1.234, TP.HCM 2.567, Đà Nẵng 845, source Bộ Y tế). *Uses result* = the final "
                  "answer contains the expected value or a value returned by `calculate`.", "",
                  "| Metric | Value |", "|---|---|",
                  f"| Runs with ≥1 tool call | {sum(r['tool_called'] for r in d)}/{n} |",
                  f"| All `arguments` parse as JSON | {sum(r['all_args_json'] for r in d)}/{n} |",
                  f"| All arguments valid (FULL input schema) | {sum(r['all_args_full_valid'] for r in d)}/{n} |",
                  f"| Final answer uses tool result | {sum(r['uses_tool_result'] for r in d)}/{n} |",
                  f"| Final answer matches expected | {sum(r['answer_matches_expected'] for r in d)}/{n} |",
                  f"| Calls per question (mean) | {statistics.mean(r['n_calls'] for r in d):.1f} |",
                  f"| Latency per question, s (mean / max) | {statistics.mean(r['latency_s'] for r in d):.1f} / {max(r['latency_s'] for r in d):.1f} |",
                  f"| Cost per question, $ (mean) | {statistics.mean(r['cost_usd'] for r in d):.5f} |", "",
                  "| # | Question | Tools called | Args valid | Uses result | Calls | Latency s | Cost $ | Final answer |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in d:
            lines.append(f"| {r['run']} | {r['question']} | {', '.join(r['tools_used']) or 'none'} | "
                         f"{_yn(r['all_args_full_valid'])} | {_yn(r['uses_tool_result'])} | {r['n_calls']} | "
                         f"{r['latency_s']} | {r['cost_usd']:.5f} | {_clip(str(r['final']), 90)} |")
        lines.append("")

    lines += summarize_g([r for r in results if r["exp"] == "g"], [c for c in calls if c["exp"] == "g"])

    c_rows = [r for r in results if r["exp"] == "c" and not r.get("summary")]
    if c_rows and d:
        plan_cost = statistics.mean(r["cost_usd"] for r in c_rows)
        reason_cost = statistics.mean(r["cost_usd"] for r in d)
        lines += ["## Cost estimate for E-03 (300 questions)", "",
                  f"Planner ${plan_cost:.5f}/question (c) + reasoner ${reason_cost:.5f}/question (d) = "
                  f"${plan_cost + reason_cost:.5f}/question → **${300 * (plan_cost + reason_cost):.2f} for 300 questions**. "
                  "The d evidence is one small table; real evidence files are longer, so treat this as a lower bound "
                  "for the reasoner's input tokens.", ""]
    return "\n".join(lines) + "\n"


def _provider_message(error: str | None) -> str | None:
    """Pull the upstream provider's message out of an OpenRouter error string."""
    if not error:
        return error
    raw = re.search(r'\\"message\\":\s*\\"(.*?)\\"', error) or re.search(r'"message":\s*"(.*?)"', error)
    return raw.group(1) if raw else error


def _norm(text) -> str:
    return " ".join(_fold(str(text)).split()) if text is not None else ""


def _canonical_answer(final: str | None) -> str:
    """First line of the final answer, markdown and punctuation stripped, diacritics folded."""
    first = (final or "").strip().split("\n")[0]
    return re.sub(r"[*_`\"'.,:;!?()]", "", _norm(first)).strip()


def compare_plans(a: dict | None, b: dict | None) -> dict:
    if not a or not b:
        return {}
    ta, tb = {_norm(t) for t in a.get("targets", [])}, {_norm(t) for t in b.get("targets", [])}
    jac = len(ta & tb) / len(ta | tb) if (ta | tb) else 1.0
    out = {f: a.get(f) == b.get(f) for f in ("type", "answer_type", "answerable", "operations")}
    out["unit"] = _norm(a.get("unit")) == _norm(b.get("unit"))
    out["targets_jaccard"] = jac
    out["identical"] = all(out[f] for f in ("type", "answer_type", "answerable", "operations", "unit")) and jac == 1.0
    return out


def compare_answers(a: dict, b: dict) -> bool:
    """Same if both match the expected answer, or neither does and the first lines are equal."""
    if a["answer_matches_expected"] or b["answer_matches_expected"]:
        return a["answer_matches_expected"] == b["answer_matches_expected"]
    return _canonical_answer(a["final"]) == _canonical_answer(b["final"])


def summarize_g(rows: list[dict], g_calls: list[dict]) -> list[str]:
    plans = [r for r in rows if r.get("part") == "plan"]
    answers = [r for r in rows if r.get("part") == "answer"]
    if not plans and not answers:
        return []
    providers = list(G_PROVIDERS)
    temps = sorted({str(c["request"].get("temperature", "default")) for c in g_calls})
    lines = ["## g. Consistency across providers", "",
             f"Each provider pinned (`only`, no fallbacks), every input run {G_REPEATS} times, temperature "
             f"{', '.join(temps)}. *Within* = run 1 vs run 2 on the same provider (natural variation, the baseline). "
             "*Between* = run k on one provider vs run k on another (k = 1, 2). Cells are the share of compared pairs "
             "that agree. Plans are compared field by field; `targets` by mean Jaccard overlap after lowercasing and "
             "removing diacritics. Answers agree when both match the expected answer, or neither does and their "
             "first lines are equal.", ""]

    def pairs():
        out = []
        for p in providers:
            out.append((f"within {p}", [(p, 0, p, 1)]))
        for i, p in enumerate(providers):
            for q in providers[i + 1:]:
                out.append((f"between {p}–{q}", [(p, r, q, r) for r in range(G_REPEATS)]))
        return out

    if plans:
        by = {(r["qid"], r["provider_pin"], r["rep"]): r for r in plans}
        qids = sorted({r["qid"] for r in plans}, key=int)
        fields = ["identical", "type", "answer_type", "operations", "unit", "answerable"]
        lines += [f"### Plans ({len(qids)} questions)", "",
                  "| Pair | n | Whole plan identical | type | answer_type | operations | unit | answerable | targets Jaccard (mean) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name, combos in pairs():
            comps = []
            for qid in qids:
                for p, rp, q, rq in combos:
                    a, b = by.get((qid, p, rp)), by.get((qid, q, rq))
                    c = compare_plans(a and a["plan"], b and b["plan"])
                    if c:
                        comps.append(c)
            if not comps:
                continue
            n = len(comps)
            cells = [f"{sum(c[f] for c in comps) / n:.0%}" for f in fields]
            lines.append(f"| {name} | {n} | " + " | ".join(cells)
                         + f" | {statistics.mean(c['targets_jaccard'] for c in comps):.2f} |")
        lines += ["", "| Provider | Plans valid | Valid first try | Latency per call s (p50 / p90) | Out tokens (mean) | Reasoning tokens (mean) | Cost per plan $ (mean) |",
                  "|---|---|---|---|---|---|---|"]
        for p in providers:
            rs = [r for r in plans if r["provider_pin"] == p]
            lat = [c["latency_s"] for c in g_calls if (c["provider"] or "").lower() == p and c["label"].isdigit() and c["status"] == 200]
            if rs:
                lines.append(f"| {p} | {sum(r['valid'] for r in rs)}/{len(rs)} | {sum(r['valid_first_try'] for r in rs)}/{len(rs)} | "
                             f"{fmt(pct(lat, .5))} / {fmt(pct(lat, .9))} | {statistics.mean(r['completion_tokens'] for r in rs):.0f} | "
                             f"{statistics.mean(r['reasoning_tokens'] for r in rs):.0f} | {statistics.mean(r['cost_usd'] for r in rs):.5f} |")
        lines.append("")

    if answers:
        by = {(r["run"], r["provider_pin"], r["rep"]): r for r in answers}
        runs = sorted({r["run"] for r in answers})
        lines += [f"### Answers ({len(runs)} tool-loop questions over the SPEC 3.1 evidence)", "",
                  "| Pair | n | Answers agree |", "|---|---|---|"]
        for name, combos in pairs():
            comps = [compare_answers(by[(i, p, rp)], by[(i, q, rq)]) for i in runs for p, rp, q, rq in combos
                     if (i, p, rp) in by and (i, q, rq) in by]
            if comps:
                lines.append(f"| {name} | {len(comps)} | {sum(comps) / len(comps):.0%} |")
        lines += ["", "| Provider | Correct (matches expected) | Args valid (FULL) | Calls per question (mean) | Latency per question s (mean) | Cost per question $ (mean) |",
                  "|---|---|---|---|---|---|"]
        for p in providers:
            rs = [r for r in answers if r["provider_pin"] == p]
            if rs:
                lines.append(f"| {p} | {sum(r['answer_matches_expected'] for r in rs)}/{len(rs)} | "
                             f"{sum(r['all_args_full_valid'] for r in rs)}/{len(rs)} | {statistics.mean(r['n_calls'] for r in rs):.1f} | "
                             f"{statistics.mean(r['latency_s'] for r in rs):.1f} | {statistics.mean(r['cost_usd'] for r in rs):.5f} |")
        wrong = [r for r in answers if not r["answer_matches_expected"]]
        if wrong:
            lines += ["", "Answers that do not match the expected value:", "",
                      "| # | Provider | Run | Question | Expected | Final answer |", "|---|---|---|---|---|---|"]
            for r in sorted(wrong, key=lambda r: (r["run"], r["provider_pin"], r["rep"])):
                lines.append(f"| {r['run']} | {r['provider_pin']} | {r['rep'] + 1} | {r['question']} | {r['expected']} | "
                             f"{_clip(str(r['final']), 100)} |")
        lines.append("")
    exc = [r for r in rows if r.get("part") == "exception"]
    if exc:
        lines += ["Exceptions during g: " + "; ".join(_clip(r["error"], 200) for r in exc), ""]
    return lines


def _count(items):
    out = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def _yn(x):
    return "yes" if x else "no"


def _clip(text: str, n: int = 160) -> str:
    text = (text or "").replace("\n", " ").replace("|", "\\|")
    return text if len(text) <= n else text[: n - 1] + "…"


# --------------------------------------------------------------------------- main

async def main_async(args) -> int:
    load_env()
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("OPENROUTER_API_KEY is not set (env or .env). Stopping.", file=sys.stderr)
        return 2
    exps = set(args.exp.split(","))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rec = Recorder(OUT_DIR / f"probe_{stamp}.jsonl")
    budget = Budget(args.budget, prior_spend(OUT_DIR))
    start_spend = budget.spent
    print(f"Writing {rec.path.relative_to(ROOT)}; prior spend ${budget.spent:.4f}; limit ${args.budget:.2f}")

    meta_http = httpx.AsyncClient(base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
                                  headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                                  timeout=60)
    try:
        prices = await exp_meta(rec, meta_http, args.model)
    finally:
        await meta_http.aclose()
    client = Client(args, budget, rec, prices)
    plan_schema = plan_variants()[args.plan_variant] if args.plan_variant in plan_variants() else None
    tools = tool_variants()[args.tool_variant]
    try:
        accepted = None
        if "a" in exps:
            accepted = await exp_a(client, rec)
        if "b" in exps:
            await exp_b(client, rec, accepted, args.plan_variant, args.tool_variant)
        if "b2" in exps:  # added after the first run: BaseTen tools + no-response_format control
            await exp_b(client, rec, None, args.plan_variant, args.tool_variant, providers=("baseten",),
                        plan=False, exp="b")
            await exp_control(client, rec)
        questions = load_questions() if exps & {"c", "e", "f", "g"} else []
        if "c" in exps:
            await exp_planner(client, rec, [q for q in questions if q["set"] == "c"],
                              "json_schema", plan_schema, "c")
        if "d" in exps:
            await exp_d(client, rec, tools, args.tool_variant)
        if "g" in exps:
            await exp_g(client, rec, [q for q in questions if q["set"] == "c"], plan_schema, tools,
                        concurrency=args.concurrency)
        if "e" in exps:
            await exp_planner(client, rec, [q for q in questions if q["set"] == "e"][:16],
                              "json_schema", plan_schema, "e", concurrency=args.concurrency)
        if "f" in exps:
            for mode in ("json_object", "prompt"):
                await exp_planner(client, rec, [q for q in questions if q["set"] == "c"],
                                  mode, None, f"f_{mode}")
    except BudgetExceeded as exc:
        print(str(exc), file=sys.stderr)
        rec.write({"kind": "stop", "reason": str(exc)})
        return 3
    finally:
        await client.aclose()
        print(f"Spent this run: ${budget.spent - start_spend:.4f}; total T-004 spend ${budget.spent:.4f}")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", default="a,b,b2,c,d,e", help="comma list of a,b,b2,c,d,e,f,g (meta always runs)")
    parser.add_argument("--model", default=os.environ.get("ULTRA_MODEL", DEFAULT_MODEL))
    parser.add_argument("--budget", type=float, default=0.95, help="stop before total T-004 spend exceeds this (USD)")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort", default=None, help="e.g. low|medium|high; default: provider default")
    parser.add_argument("--plan-variant", default="inlined", choices=["raw", "inlined", "dropped"])
    parser.add_argument("--tool-variant", default="inlined", choices=["raw", "inlined", "dropped"])
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=None, help="default: provider default")
    parser.add_argument("--summarize", nargs="*", help="only rebuild summary.md from these probe files")
    args = parser.parse_args()

    if args.summarize is not None:
        files = [Path(p) for p in args.summarize] or sorted(OUT_DIR.glob("probe_*.jsonl"))
        records = [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines()]
        target = OUT_DIR / "summary.md"
        text = summarize(records)
        if target.exists():  # keep the hand-written findings section across regenerations
            found = re.search(r"\n## Findings.*?(?=\n## (?!Findings))", target.read_text(encoding="utf-8"), re.S)
            if found:
                head, sep, rest = text.partition("\n## ")
                text = head + found.group(0).rstrip("\n") + "\n" + sep + rest
        target.write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote {(OUT_DIR / 'summary.md').relative_to(ROOT)} from {len(files)} file(s)")
        return 0
    load_env()
    code = asyncio.run(main_async(args))
    return code


if __name__ == "__main__":
    sys.exit(main())
