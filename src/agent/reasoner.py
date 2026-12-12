"""C6 reasoner (SPEC 3.3, 3.4, T-016): tool loop over cached evidence.

``reason`` never raises, except ``BudgetExceeded``. Tools are injected as ``{name: callable}``:
``calculate`` is called as ``fn(args)``; ``crop_and_ask`` as ``fn(args, region_id=...)`` where
``region_id`` comes from ``src.ids.crop_region_id`` (numbered per question). Every call is
validated against the FULL input schema before it runs. A failed call is logged with the
arguments as the model sent them and ``{"error": ...}``, and the same error goes back to the model.
"""

import argparse
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from src.agent.api_schema import ROOT, full_validator, load_schemas, tool_definitions
from src.agent.llm import (Budget, BudgetExceeded, CallResult, OpenRouterClient, Usage, load_env, load_prompt,
                           schema_errors, trace)
from src.ids import ABSTAIN, crop_region_id
from src.nlp.match import fuzzy_contains
from src.nlp.numbers import iter_numbers
from src.tools.calculate import calculate_tool

_SCHEMAS, _REGISTRY = load_schemas()
EVIDENCE_VALIDATOR = full_validator(_SCHEMAS["evidence.schema.json"], _REGISTRY)
INPUT_VALIDATORS = {
    name: full_validator({"$ref": f"tools.schema.json#/$defs/{name}_input"}, _REGISTRY)
    for name in ("calculate", "crop_and_ask")
}
CROP_OUTPUT_VALIDATOR = full_validator({"$ref": "tools.schema.json#/$defs/crop_and_ask_output"}, _REGISTRY)
EVIDENCE_DIR = ROOT / "cache" / "evidence"
CITED = re.compile(r"cited_regions\s*:\s*\[(.*?)\]", re.I | re.S)


class EvidenceError(Exception):
    """Evidence file is missing or invalid."""


# --------------------------------------------------------------------------- evidence

def load_evidence(image_ids: list[str], prompt_version: str, cache_dir: Path = EVIDENCE_DIR) -> dict[str, dict]:
    """Read ``<cache_dir>/<prompt_version>/<image_id>.json`` for each ID, validated against the schema."""
    out = {}
    for image_id in image_ids:
        path = Path(cache_dir) / prompt_version / f"{image_id}.json"
        try:
            evidence = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise EvidenceError(f"evidence file not found: {path}") from None
        except (OSError, ValueError) as exc:
            raise EvidenceError(f"evidence file unreadable: {path}: {exc}") from None
        errors = schema_errors(EVIDENCE_VALIDATOR, evidence)
        if errors:
            raise EvidenceError(f"evidence file invalid: {path}: {'; '.join(errors[:3])}")
        if evidence["image_id"] != image_id:
            raise EvidenceError(f"evidence file {path} holds image_id {evidence['image_id']!r}")
        out[image_id] = evidence
    return out


def annotate_numbers(text: str) -> str:
    """``1.234`` -> ``1.234 (=1234)``: show the plain value next to Vietnamese-formatted numbers."""
    out, last = [], 0
    for value, start, end in iter_numbers(text):
        token = text[start:end]
        bare = token.lstrip("-−+")
        if ("." in bare or "," in bare) and str(abs(value)) != bare:
            out.append(text[last:end])
            out.append(f" (={value})")
            last = end
    out.append(text[last:])
    return "".join(out)


def match_targets(regions: list[dict], targets: list[str]) -> dict[str, list[str]]:
    """``{region_id: [targets found in its text]}`` using diacritic-insensitive fuzzy matching (C4)."""
    found = {}
    for region in regions:
        hits = [t for t in targets if t.strip() and fuzzy_contains(region["text"], t)]
        if hits:
            found[region["region_id"]] = hits
    return found


def render_evidence(evidence_by_id: dict[str, dict], targets: list[str]) -> str:
    blocks = []
    for image_id, ev in evidence_by_id.items():
        matches = match_targets(ev["regions"], targets)
        lines = [f"image_id: {image_id} ({ev['width']}x{ev['height']} px)", f"summary: {ev['summary']}"]
        for region in ev["regions"]:
            head = f"[{region['region_id']}] {region['kind']} bbox={region['bbox']}"
            if region["region_id"] in matches:
                head += " matches: " + ", ".join(matches[region["region_id"]])
            lines.append(head)
            lines.append(annotate_numbers(region["text"]))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# --------------------------------------------------------------------------- tools

def crop_unavailable(args: dict, region_id: str | None = None) -> dict:
    """Fallback for runs without a configured crop model."""
    return {"error": "crop_and_ask is not available yet"}


def default_tools(crop_tool=None) -> dict:
    return {"calculate": calculate_tool,
            "crop_and_ask": crop_unavailable if crop_tool is None else crop_tool}


@dataclass
class ReasonResult:
    pred_raw: str | None
    cited_regions: list = field(default_factory=list)
    dropped_citations: list = field(default_factory=list)
    tool_calls: list = field(default_factory=list)
    n_rounds: int = 0
    abstained: bool = False
    trace: dict = field(default_factory=lambda: {"stage": "reason", "messages": []})
    fallback_trace: dict | None = None
    finalize_trigger: str | None = None  # "crop" (T-023), "length" or "tool_call" (T-024)
    fallback_usage: Usage | None = None  # the answer-only call alone; also counted in ``usage``
    usage: Usage = field(default_factory=Usage)
    error: str | None = None


def _parse_tool_args(raw_arguments) -> dict | None:
    try:
        args = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
    except ValueError:
        return None
    return args if isinstance(args, dict) else None


def _run_tool(name: str, raw_arguments, tools: dict, evidence_ids: set, crops: dict, crop_ids: set) -> tuple[dict, dict]:
    """Return (args as sent, result). Never raises except on budget exhaustion."""
    args = _parse_tool_args(raw_arguments)
    if args is None:
        return {"_unparsed": raw_arguments}, {"error": f"arguments are not a JSON object: {str(raw_arguments)[:200]!r}"}
    if name not in tools or name not in INPUT_VALIDATORS:
        return args, {"error": f"unknown tool {name!r}; available: {sorted(tools)}"}
    errors = schema_errors(INPUT_VALIDATORS[name], args)
    if errors:
        return args, {"error": "invalid arguments: " + "; ".join(errors)}
    try:
        if name == "crop_and_ask":
            if args["image_id"] not in evidence_ids:
                return args, {"error": f"unknown image_id {args['image_id']!r}; available: {sorted(evidence_ids)}"}
            rid = crop_region_id(args["image_id"], crops.get(args["image_id"], 0) + 1)
            result = tools[name](args, region_id=rid)
            if "error" not in result:
                errors = schema_errors(CROP_OUTPUT_VALIDATOR, result)
                if errors or result.get("region_id") != rid:
                    return args, {"error": "crop_and_ask returned an invalid region: " + "; ".join(errors or [f"region_id must be {rid}"])}
                crops[args["image_id"]] = crops.get(args["image_id"], 0) + 1
                crop_ids.add(rid)
            return args, result
        return args, tools[name](args)
    except BudgetExceeded:
        raise
    except Exception as exc:
        return args, {"error": f"{type(exc).__name__}: {exc}"}


def parse_final(text: str) -> tuple[str, list[str]]:
    """Answer = text before the last ``cited_regions: [...]`` line; IDs = its entries."""
    matches = list(CITED.finditer(text))
    if not matches:
        return text.strip(), []
    m = matches[-1]
    ids = [i for i in re.findall(r"[\w-]+", m.group(1))]
    return text[:m.start()].strip(), ids


CROP_FALLBACK_INSTRUCTION = (
    "Crop recovery failed. Give the final answer now using the available evidence "
    "and cite its region IDs. Reply <ABSTAIN> if the answer is unsupported. "
    "Use the same answer format and make no more tool calls.")
CROP_FALLBACK_ERRORS = {
    "length": "final answer after failed crop reached finish_reason=length",
    "tool_call": "model requested a tool during answer-only crop fallback",
    "http": "HTTP {http}: {error} during answer-only crop fallback",
}
FINALIZE_ERRORS = {"length": "finalize: length", "tool_call": "finalize: tool_call",
                   "http": "finalize: http {http}: {error}"}


def _answer_only(client, head: list[dict], tool_calls: list[dict], instruction: str, call_kw: dict,
                 errors: dict) -> tuple[str, str | None, str | None, list[dict], CallResult]:
    """One answer-only request: the original system and user messages, the successful tool results
    and one instruction; no tool definitions and none of the earlier assistant turns.

    Returns (final, finish_reason, error, messages sent plus the reply, call). ``final`` is
    ``<ABSTAIN>`` unless the call returned a plain answer."""
    successful = [entry for entry in tool_calls if "error" not in entry["result"]]
    messages = [*head, {"role": "user", "content": instruction + " Completed tool results: "
                        + json.dumps(successful, ensure_ascii=False)}]
    call = client.chat(messages, **call_kw)
    final, error = ABSTAIN, None
    if call.ok:
        msg = call.message
        messages.append({"role": "assistant", **msg})
        if call.finish_reason == "length":
            error = errors["length"]
        elif msg.get("tool_calls"):
            error = errors["tool_call"]
        else:
            final = msg.get("content") or ABSTAIN
    else:
        error = errors["http"].format(http=call.http, error=call.error)
    return final, call.finish_reason, error, messages, call


def reason(question: str, plan: dict, evidence: dict, client, tools: dict | None = None, *,
           prompt: str = "reason_v1", max_rounds: int = 3, temperature: float | None = None,
           max_tokens: int | None = None, prompt_text: str | None = None,
           stop_after_crop_failure: bool = False, finalize_text: str | None = None,
           finalize_max_tokens: int | None = None) -> ReasonResult:
    """``evidence`` maps image_id -> evidence (see ``load_evidence``); a single evidence dict is accepted too.

    ``finalize_text`` (T-024) switches on one bounded answer-only call, at most one per question,
    when a call is cut off by ``finish_reason=length`` without a final answer or the model asks
    for tools at the final step. It is off when None. ``finalize_max_tokens`` caps that call."""
    if plan.get("answerable") is False:
        return ReasonResult(ABSTAIN, abstained=True)
    if "regions" in evidence:
        evidence = {evidence["image_id"]: evidence}
    tools = default_tools() if tools is None else tools
    messages: list[dict] = []
    result = ReasonResult(None)
    try:
        system = load_prompt(prompt).text if prompt_text is None else prompt_text.rstrip("\n")
        messages = [{"role": "system", "content": system + "\n" + render_evidence(evidence, plan.get("targets", []))},
                    {"role": "user", "content": f"Question: {question}\nPlan: {json.dumps(plan, ensure_ascii=False)}"}]
        defs = [d for d in tool_definitions() if d["function"]["name"] in tools]
        base = {k: v for k, v in (("temperature", temperature), ("max_tokens", max_tokens)) if v is not None}
        evidence_ids = set(evidence)
        valid_citations = {r["region_id"] for ev in evidence.values() for r in ev["regions"]}
        crops: dict[str, int] = {}
        crop_ids: set[str] = set()
        final, finish = None, None
        failed_crop = False
        finalized = False

        def answer_only(instruction, call_kw, errors, trigger):
            nonlocal finalized
            final_, finish_, error_, sent, call_ = _answer_only(
                client, messages[:2], result.tool_calls, instruction, call_kw, errors)
            result.usage.add(call_)
            result.fallback_usage = Usage()
            result.fallback_usage.add(call_)
            result.finalize_trigger, result.error = trigger, error_
            result.fallback_trace = trace("reason", sent)
            finalized = True
            return final_, finish_

        fin_kw = {**base, **({"max_tokens": finalize_max_tokens} if finalize_max_tokens else {})}
        for step in range(max_rounds + 1):
            last = step == max_rounds
            extra = dict(base)
            if defs:
                extra.update(tools=defs, tool_choice="none" if last else "auto")
            call = client.chat(messages, **extra)
            result.usage.add(call)
            if not call.ok:
                result.error = f"HTTP {call.http}: {call.error}"
                break
            msg, finish = call.message, call.finish_reason
            tcs = msg.get("tool_calls") or []
            if not tcs:
                final = msg.get("content")
                messages.append({"role": "assistant", "content": final or ""})
                if finalize_text and finish == "length" and not (final and CITED.search(final)):
                    final, finish = answer_only(finalize_text, fin_kw, FINALIZE_ERRORS, "length")
                break
            assistant = {"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs}
            if msg.get("reasoning_details"):
                assistant["reasoning_details"] = msg["reasoning_details"]
            messages.append(assistant)
            if last:
                if finalize_text:
                    final, finish = answer_only(finalize_text, fin_kw, FINALIZE_ERRORS, "tool_call")
                else:
                    result.error = "model still called tools after the final tool_choice=none request"
                break
            result.n_rounds += 1
            for tc in tcs:
                fn = tc.get("function") or {}
                name = fn.get("name")
                if failed_crop:
                    raw = fn.get("arguments")
                    args = _parse_tool_args(raw)
                    if args is None:
                        args = {"_unparsed": raw}
                    res = {"error": "Tool skipped after crop recovery failed."}
                else:
                    args, res = _run_tool(name, fn.get("arguments") or "", tools, evidence_ids, crops, crop_ids)
                    failed_crop = stop_after_crop_failure and name == "crop_and_ask" and "error" in res
                result.tool_calls.append({"tool": name, "args": args, "result": res})
                messages.append({"role": "tool", "tool_call_id": tc.get("id"),
                                 "content": json.dumps(res, ensure_ascii=False)})
            if failed_crop:
                final, finish = answer_only(CROP_FALLBACK_INSTRUCTION, base, CROP_FALLBACK_ERRORS, "crop")
                break
        if final is not None:
            pred, ids = parse_final(final)
            allowed = valid_citations | crop_ids
            result.pred_raw = pred
            result.cited_regions = list(dict.fromkeys(i for i in ids if i in allowed))
            result.dropped_citations = list(dict.fromkeys(i for i in ids if i not in allowed))
            if finalized and (pred == ABSTAIN or not pred or not result.cited_regions):
                result.pred_raw = ABSTAIN
                result.cited_regions.clear()
            result.abstained = result.pred_raw == ABSTAIN
            if not result.pred_raw:
                result.error = f"empty final answer (finish_reason={finish})"
        elif result.error is None:
            result.error = f"no final answer (finish_reason={finish})"
    except BudgetExceeded:
        raise
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    result.trace = trace("reason", messages)
    return result


# --------------------------------------------------------------------------- smoke run

SMOKE_QUESTIONS = [
    "Tổng số ca của Hà Nội và TP.HCM là bao nhiêu?",
    "Số ca của TP.HCM gấp mấy lần Hà Nội (làm tròn 2 chữ số thập phân)?",
    "Tỉnh nào có ít ca nhất trong bảng đầy đủ, kể cả các dòng bị cắt mất?",
]


def spec_evidence() -> dict:
    spec = (ROOT / "SPEC.md").read_text(encoding="utf-8")
    section = spec.split("## 3. Interfaces", 1)[1].split("\n## 4.", 1)[0]
    return json.loads(re.findall(r"```json\n(.*?)\n```", section, re.S)[0])


def main() -> None:
    import os

    from src.agent.planner import plan as make_plan

    parser = argparse.ArgumentParser(description="T-016 smoke run on the SPEC 3.1 example (not for tuning)")
    parser.add_argument("--smoke", action="store_true", required=True)
    parser.add_argument("--budget", type=float, required=True, help="hard cap in USD")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()

    budget = Budget(args.budget)
    client = OpenRouterClient(load_env(), model=os.environ.get("ULTRA_MODEL") or "nvidia/nemotron-3-ultra-550b-a55b",
                              temperature=args.temperature, max_tokens=args.max_tokens, budget=budget)
    ev = spec_evidence()
    out_dir = ROOT / "results" / "T-016"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"smoke_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.jsonl"
    try:
        for question in SMOKE_QUESTIONS:
            p = make_plan(question, [ev["image_id"]], client)
            if p.plan is None:
                print("plan failed:", p.error)
                continue
            r = reason(question, p.plan, ev, client)
            record = {"question": question, "plan": p.plan, "pred_raw": r.pred_raw, "cited_regions": r.cited_regions,
                      "dropped_citations": r.dropped_citations, "tool_calls": r.tool_calls, "n_rounds": r.n_rounds,
                      "abstained": r.abstained, "error": r.error, "plan_usage": vars(p.usage),
                      "reason_usage": vars(r.usage), "traces": [p.trace, r.trace]}
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps({k: record[k] for k in ("question", "pred_raw", "cited_regions", "dropped_citations",
                                                    "tool_calls", "n_rounds", "error")}, ensure_ascii=False))
    except BudgetExceeded as exc:
        print(f"STOP: {exc}")
    finally:
        client.close()
    print(f"spent ${budget.spent:.5f} of ${budget.limit:.2f}; wrote {path}")


if __name__ == "__main__":
    main()
