"""C5 planner (SPEC 3.2, T-014): question -> plan via strict structured output.

``plan`` never raises, except ``BudgetExceeded`` (a runner must stop on it). The plan is
validated in Python against the FULL ``plan.schema.json`` (D-10), plus ``images_needed`` must
be a subset of the given image IDs. Both kinds of failure trigger a retry (at most 2).
"""

import argparse
import json
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

from src.agent.api_schema import ROOT, full_validator, load_schemas, plan_response_format
from src.agent.llm import (Budget, BudgetExceeded, OpenRouterClient, Usage, complete_validated, load_env,
                           load_prompt, parse_json, schema_errors, sum_usage, trace)

_SCHEMAS, _REGISTRY = load_schemas()
PLAN_VALIDATOR = full_validator(_SCHEMAS["plan.schema.json"], _REGISTRY)
OUT_DIR = ROOT / "results" / "T-014"
SPLIT_PATH = ROOT / "data" / "splits" / "course_300.txt"


@dataclass
class PlanResult:
    plan: dict | None
    valid_first_try: bool = False
    retries: int = 0
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    trace: dict = field(default_factory=lambda: {"stage": "plan", "messages": []})
    usage: Usage = field(default_factory=Usage)
    error: str | None = None


def plan_warnings(plan: dict, repeat_warn: int = 6, run_warn: int = 4) -> list[str]:
    """D-11: many repeated steps are schema-valid but meaningless; flag, do not fail."""
    ops = plan.get("operations") or []
    warnings = []
    if len(ops) >= repeat_warn:
        warnings.append(f"{len(ops)} operations (>= {repeat_warn})")
    run, longest, op = 0, 0, None
    for current in ops:
        run = run + 1 if current == op else 1
        op = current
        longest = max(longest, run)
    if longest >= run_warn:
        warnings.append(f"operation repeated {longest} times in a row")
    return warnings


def plan(question: str, image_ids: list[str], client, *, prompt: str = "plan_v1", max_retries: int = 2,
         temperature: float | None = None, max_tokens: int | None = None, repeat_warn: int = 6,
         prompt_text: str | None = None) -> PlanResult:
    system = load_prompt(prompt).text if prompt_text is None else prompt_text.rstrip("\n")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Image IDs: {json.dumps(image_ids)}\nQuestion: {question}"}]
    allowed = set(image_ids)

    def check(content):
        value = parse_json(content)
        if not isinstance(value, dict):
            return None, [f"not a JSON object: {str(content)[:200]!r}"]
        errors = schema_errors(PLAN_VALIDATOR, value)
        extra = [i for i in value.get("images_needed", []) if isinstance(i, str) and i not in allowed]
        if extra:
            errors.append(f"images_needed: {extra} not in the given image IDs {sorted(allowed)}")
        return value, errors

    extra = {"response_format": plan_response_format()}
    if temperature is not None:
        extra["temperature"] = temperature
    if max_tokens is not None:
        extra["max_tokens"] = max_tokens
    try:
        out = complete_validated(client, messages, check, max_retries=max_retries, **extra)
    except BudgetExceeded:
        raise
    except Exception as exc:  # never raise to the caller
        return PlanResult(None, error=f"{type(exc).__name__}: {exc}", trace=trace("plan", messages))
    result = PlanResult(
        plan=out.value, valid_first_try=out.valid and len(out.calls) == 1, retries=len(out.calls) - 1,
        errors=out.errors, trace=trace("plan", out.messages), usage=sum_usage(out.calls),
        error=None if out.valid else "; ".join(out.errors))
    if out.value is not None:
        result.warnings = plan_warnings(out.value, repeat_warn)
    return result


# --------------------------------------------------------------------------- real run (T-014)

def load_course_questions(n: int = 20, with_gold: bool = False) -> list[dict]:
    """First ``n`` qids of course_300 (file order), text only, from the pinned dataset revision.

    ``with_gold`` adds ``gold`` (the dataset ``answer`` wrapped in a list, SPEC 3.4)."""
    from datasets import load_dataset

    from src.eval.course_split import COLUMNS, DATASET_ID, DATASET_REVISION, SPLIT
    from src.ids import dataset_image_id

    wanted = SPLIT_PATH.read_text(encoding="utf-8").split()[:n]
    rows = {}
    stream = load_dataset(DATASET_ID, revision=DATASET_REVISION, split=SPLIT, streaming=True,
                          columns=sorted(set(COLUMNS) | {"question"} | ({"answer"} if with_gold else set())))
    for row in stream:
        if row["question_id"] in wanted:
            rows[row["question_id"]] = {
                "qid": row["question_id"], "question": unicodedata.normalize("NFC", row["question"]),
                "image_ids": [dataset_image_id(row["images_paths"][0])]}
            if with_gold:
                rows[row["question_id"]]["gold"] = [unicodedata.normalize("NFC", str(row["answer"]))]
        if len(rows) == len(wanted):
            break
    return [rows[q] for q in wanted if q in rows]


def _pct(values, q):
    values = sorted(values)
    k = (len(values) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def summarize(records: list[dict], jsonl_name: str, model: str, temperature: float) -> str:
    n = len(records)
    valid = [r for r in records if r["valid"]]
    first = [r for r in records if r["valid_first_try"]]
    lat = [r["usage"]["latency_s"] for r in records]
    cost = [r["usage"]["cost_usd"] for r in records]
    types = Counter(r["plan"]["type"] for r in valid)
    ops = Counter(o for r in valid for o in r["plan"]["operations"])
    lines = ["# T-014 planner summary (plan_v1)", "",
             f"Generated by `python -m src.agent.planner` from `{jsonl_name}`. No number is filled in by hand.", "",
             f"Model `{model}`, temperature {temperature}, strict `json_schema`, `require_parameters: true`.", "",
             "| Metric | Value |", "|---|---|",
             f"| Questions | {n} (first {n} of `course_300.txt`) |",
             f"| Valid on first try | {len(first)}/{n} |",
             f"| Valid after retries | {len(valid)}/{n} |",
             f"| Retries used | {dict(sorted(Counter(r['retries'] for r in records).items()))} (retries → questions) |",
             f"| Failures | {n - len(valid)} |",
             f"| Total cost | ${sum(cost):.5f} (mean ${statistics.mean(cost):.5f} per question) |",
             f"| Latency per question, s (p50 / p90 / max) | {_pct(lat, .5):.2f} / {_pct(lat, .9):.2f} / {max(lat):.2f} |",
             f"| Tokens in / out per question (mean) | {statistics.mean(r['usage']['tokens_in'] for r in records):.0f} / "
             f"{statistics.mean(r['usage']['tokens_out'] for r in records):.0f} |",
             f"| Plans with warnings (D-11) | {sum(bool(r['warnings']) for r in records)} |",
             f"| Providers | {dict(Counter(str(p) for r in records for p in r['usage']['providers']))} |", "",
             "## Distribution of `type`", "", "| type | n |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in types.most_common()]
    lines += ["", "## Distribution of `operations` (all steps)", "", "| operation | n |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in ops.most_common()]
    lines += ["", "## Plans", "", "| qid | type | operations | answer_type | answerable | retries | warnings |",
              "|---|---|---|---|---|---|---|"]
    for r in records:
        p = r["plan"] or {}
        lines.append(f"| {r['qid']} | {p.get('type', '—')} | {', '.join(p.get('operations', []))} | "
                     f"{p.get('answer_type', '—')} | {p.get('answerable', '—')} | {r['retries']} | "
                     f"{'; '.join(r['warnings']) or ''} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="T-014: run the planner on the first N course_300 questions")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--budget", type=float, required=True, help="hard cap in USD")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    import os
    key = load_env()
    model = args.model or os.environ.get("ULTRA_MODEL") or "nvidia/nemotron-3-ultra-550b-a55b"
    budget = Budget(args.budget)
    client = OpenRouterClient(key, model=model, temperature=args.temperature, max_tokens=args.max_tokens,
                              budget=budget)
    questions = load_course_questions(args.n)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = OUT_DIR / f"plans_{stamp}.jsonl"
    records = []
    try:
        for q in questions:
            r = plan(q["question"], q["image_ids"], client)
            record = {"qid": q["qid"], "question": q["question"], "image_ids": q["image_ids"], "plan": r.plan,
                      "valid": r.error is None, "valid_first_try": r.valid_first_try, "retries": r.retries,
                      "errors": r.errors, "warnings": r.warnings, "usage": vars(r.usage), "trace": r.trace}
            records.append(record)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"{q['qid']:>7s} valid={record['valid']} retries={r.retries} cost=${r.usage.cost_usd:.5f}")
    except BudgetExceeded as exc:
        print(f"STOP: {exc}")
    finally:
        client.close()
    if records:
        (OUT_DIR / "summary.md").write_text(summarize(records, path.name, model, args.temperature),
                                            encoding="utf-8")
    print(f"spent ${budget.spent:.5f} of ${budget.limit:.2f}; wrote {path}")


if __name__ == "__main__":
    main()
