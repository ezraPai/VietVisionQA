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
                           parse_json, schema_errors, trace)
from src.agent.verification import (SCOPE_INSTRUCTIONS, calculation_error, needs_verification, verification_error,
                                    verification_messages)
from src.ids import ABSTAIN, crop_region_id
from src.nlp.match import fuzzy_contains
from src.nlp.numbers import iter_numbers
from src.nlp.text import fold
from src.tools.calculate import calculate_tool

_SCHEMAS, _REGISTRY = load_schemas()
EVIDENCE_VALIDATOR = full_validator(_SCHEMAS["evidence.schema.json"], _REGISTRY)
INPUT_VALIDATORS = {
    name: full_validator({"$ref": f"tools.schema.json#/$defs/{name}_input"}, _REGISTRY)
    for name in ("calculate", "crop_and_ask")
}
GROUNDED_CALCULATE_VALIDATOR = full_validator({"$ref": "tools.schema.json#/$defs/grounded_calculate_input"}, _REGISTRY)
CROP_OUTPUT_VALIDATOR = full_validator({"$ref": "tools.schema.json#/$defs/crop_and_ask_output"}, _REGISTRY)
EVIDENCE_DIR = ROOT / "cache" / "evidence"
CITED = re.compile(r"cited_regions\s*:\s*\[(.*?)\]", re.I | re.S)
# A tool call written into the content instead of tool_calls, seen at the final tool_choice=none step (T-040).
TEXT_TOOL_CALL = re.compile(r"<tool_call>|<function=")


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


# --------------------------------------------------------------------------- evidence selection (T-025)

# Frozen from the offline development measurement (results/T-025/summary.md); never tuned on fresh_50.
TARGETS_V1 = {
    "k": 2.5,               # neighbour gap, in median region heights of the image
    "t_short": 1500,        # estimated evidence tokens at or below which the full evidence is sent
    "f_most": 0.8,          # kept share of regions at or above which the full evidence is sent
    "min_matches": 2,       # fewer matched regions = weak match = full evidence
    "chars_per_token": 2.84,  # calibrated against E-03 tokens_in (e6145dda)
}
SELECTIONS = {"targets_v1": TARGETS_V1}
PANEL_KINDS = ("chart", "table", "figure")
WIDEN_TYPES = {"counting", "comparison"}
WIDEN_OPS = {"count", "sort", "argmax_argmin"}
WIDEN_CUES = re.compile(r"(?<!\w)(nhung|cac|nao|ke ten|liet ke|khoang)(?!\w)|(?<!\w)tu(?!\w).*(?<!\w)den(?!\w)")  # folded text


def _span_overlap(a0, a1, b0, b1) -> float:
    """Overlap of two 1-D spans as a share of the shorter one."""
    inter = min(a1, b1) - max(a0, b0)
    shorter = min(a1 - a0, b1 - b0)
    return max(0.0, inter) / shorter if shorter > 0 else 0.0


def _gap(a0, a1, b0, b1) -> float:
    """Distance between two 1-D spans (0 when they overlap)."""
    return max(0.0, max(a0, b0) - min(a1, b1))


def _contained(outer, inner) -> float:
    """Share of ``inner``'s area inside ``outer``."""
    w = min(outer[2], inner[2]) - max(outer[0], inner[0])
    h = min(outer[3], inner[3]) - max(outer[1], inner[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return max(0, w) * max(0, h) / area if area > 0 else 0.0


def widen_reason(plan: dict, question: str) -> str | None:
    """Why the answer may need several items or a range (rule 3), or None."""
    if plan.get("answer_type") == "list":
        return "answer_type list"
    if plan.get("type") in WIDEN_TYPES:
        return f"type {plan['type']}"
    ops = WIDEN_OPS.intersection(plan.get("operations", []))
    if ops:
        return "operation " + ",".join(sorted(ops))
    m = WIDEN_CUES.search(fold(question or ""))
    return f"cue {m.group(0)[:20]!r}" if m else None


def _region_lines(region: dict, matches: dict) -> tuple[str, str]:
    head = f"[{region['region_id']}] {region['kind']} bbox={region['bbox']}"
    if region["region_id"] in matches:
        head += " matches: " + ", ".join(matches[region["region_id"]])
    return head, annotate_numbers(region["text"])


def select_regions(ev: dict, plan: dict, question: str, *, params: dict = TARGETS_V1,
                   matches: dict | None = None) -> tuple[dict | None, dict]:
    """T-025 rule ``targets_v1``: which regions of one evidence file to send.

    Returns (``{region_id: "full" | "header"}`` or None for the full evidence, info). Region IDs
    and order are never changed; the summary is always sent."""
    regions = ev["regions"]
    if matches is None:
        matches = match_targets(regions, plan.get("targets", []))
    chars = len(ev["summary"]) + sum(len(h) + len(t) + 2 for h, t in (_region_lines(r, matches) for r in regions))
    info = {"mode": "full", "reason": None, "n_regions": len(regions), "n_matched": len(matches),
            "est_tokens_full": round(chars / params["chars_per_token"]), "widen": widen_reason(plan, question)}
    if info["est_tokens_full"] <= params["t_short"]:
        return None, {**info, "reason": "short", "n_kept": len(regions), "n_omitted": 0}
    if len(matches) < params["min_matches"]:
        return None, {**info, "reason": "weak_match", "n_kept": len(regions), "n_omitted": 0}

    heights = sorted(r["bbox"][3] - r["bbox"][1] for r in regions if r["bbox"][3] > r["bbox"][1])
    gap = params["k"] * (heights[len(heights) // 2] if heights else 0)
    keep: dict[str, str] = {}
    for r in regions:
        if r["kind"] == "title":
            keep[r["region_id"]] = "full"
        elif r["kind"] in ("chart", "figure"):
            keep[r["region_id"]] = "header"
    matched = [r for r in regions if r["region_id"] in matches]

    def near(m: dict) -> list[dict]:
        """Regions in the same column or row as ``m`` within the gap (rule 2)."""
        a = m["bbox"]
        out = []
        for r in regions:
            b = r["bbox"]
            column = _span_overlap(a[0], a[2], b[0], b[2]) >= 0.5 and _gap(a[1], a[3], b[1], b[3]) <= gap
            row = _span_overlap(a[1], a[3], b[1], b[3]) >= 0.5 and _gap(a[0], a[2], b[0], b[2]) <= gap
            if column or row:
                out.append(r)
        return out

    for m in matched:
        a = m["bbox"]
        keep[m["region_id"]] = "full"
        for r in near(m):
            keep[r["region_id"]] = "full"
        for r in regions:
            b = r["bbox"]
            container = r["kind"] in PANEL_KINDS and _contained(b, a) >= 0.8
            legend = (m["kind"] == "chart" and r["kind"] in ("other", "text")
                      and _gap(a[0], a[2], b[0], b[2]) <= gap and _gap(a[1], a[3], b[1], b[3]) <= gap)
            if container or legend:
                keep[r["region_id"]] = "full"
    if info["widen"]:
        # rule 3: the whole panel = a second hop of neighbours, everything inside a containing chart/table/figure,
        # and every region built like a matched one (same kind, similar height, aligned left edge or same row)
        for m in matched:
            a = m["bbox"]
            for n1 in near(m):
                for r in near(n1):
                    keep[r["region_id"]] = "full"
            panels = [r["bbox"] for r in regions if r["kind"] in PANEL_KINDS and r is not m and _contained(r["bbox"], a) >= 0.8]
            h = a[3] - a[1]
            for r in regions:
                b = r["bbox"]
                in_panel = any(_contained(p, b) >= 0.5 for p in panels)
                same = (r["kind"] == m["kind"] and h > 0 and abs((b[3] - b[1]) - h) <= 0.3 * h
                        and (abs(b[0] - a[0]) <= 0.5 * h or _span_overlap(a[1], a[3], b[1], b[3]) >= 0.5))
                if in_panel or same:
                    keep[r["region_id"]] = "full"
    n_full = sum(v == "full" for v in keep.values())
    if n_full >= params["f_most"] * len(regions):
        return None, {**info, "reason": "most_kept", "n_kept": len(regions), "n_omitted": 0}
    order = {r["region_id"]: i for i, r in enumerate(regions)}
    keep = dict(sorted(keep.items(), key=lambda kv: order[kv[0]]))
    return keep, {**info, "mode": "selected", "reason": "widened" if info["widen"] else "matched",
                  "n_kept": len(keep), "n_header_only": len(keep) - n_full, "n_omitted": len(regions) - len(keep)}


def render_evidence(evidence_by_id: dict[str, dict], targets: list[str], *, selection: str | None = None,
                    plan: dict | None = None, question: str = "", info_out: dict | None = None,
                    visible_regions: dict | None = None) -> str:
    """Evidence block of the system message. ``selection=None`` sends everything (the pre-T-025 text,
    byte for byte); ``"targets_v1"`` sends the regions ``select_regions`` keeps plus a note.
    ``info_out`` receives the selection info per image_id."""
    params = None
    if isinstance(selection, dict):  # explicit parameters (the offline grid in selection_eval)
        params = selection
    elif selection is not None:
        if selection not in SELECTIONS:
            raise ValueError(f"unknown evidence selection {selection!r}; known: {sorted(SELECTIONS)}")
        params = SELECTIONS[selection]
    blocks = []
    for image_id, ev in evidence_by_id.items():
        matches = match_targets(ev["regions"], targets)
        lines = [f"image_id: {image_id} ({ev['width']}x{ev['height']} px)", f"summary: {ev['summary']}"]
        keep = None
        if params is not None:
            keep, info = select_regions(ev, {"targets": targets, **(plan or {})}, question, params=params, matches=matches)
            if info_out is not None:
                info_out[image_id] = info
            if keep is not None:
                lines.append(f"note: {info['n_omitted']} of {info['n_regions']} regions omitted as unrelated to the "
                             f"plan targets; crop_and_ask can read any area of this image "
                             f"({ev['width']}x{ev['height']} px).")
        for region in ev["regions"]:
            mode = "full" if keep is None else keep.get(region["region_id"])
            if mode is None:
                continue
            head, text = _region_lines(region, matches)
            lines.append(head)
            if mode == "full":
                lines.append(text)
                if visible_regions is not None:
                    visible_regions[region["region_id"]] = region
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
    verification_trace: dict | None = None
    verification: dict | None = None
    finalize_trigger: str | None = None  # "crop" (T-023), "length" or "tool_call" (T-024)
    fallback_usage: Usage | None = None  # the answer-only call alone; also counted in ``usage``
    usage: Usage = field(default_factory=Usage)
    error: str | None = None
    evidence_selection: dict = field(default_factory=dict)  # T-025: image_id -> selection info (empty when off)


def _parse_tool_args(raw_arguments) -> dict | None:
    try:
        args = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
    except ValueError:
        return None
    return args if isinstance(args, dict) else None


def _run_tool(name: str, raw_arguments, tools: dict, evidence_ids: set, crops: dict, crop_ids: set, *,
              calculation_check=None) -> tuple[dict, dict]:
    """Return (args as sent, result). Never raises except on budget exhaustion."""
    args = _parse_tool_args(raw_arguments)
    if args is None:
        return {"_unparsed": raw_arguments}, {"error": f"arguments are not a JSON object: {str(raw_arguments)[:200]!r}"}
    if name not in tools or name not in INPUT_VALIDATORS:
        return args, {"error": f"unknown tool {name!r}; available: {sorted(tools)}"}
    grounded = calculation_check is not None and name == "calculate"
    validator = GROUNDED_CALCULATE_VALIDATOR if grounded else INPUT_VALIDATORS[name]
    errors = schema_errors(validator, args)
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
        if grounded:
            error = calculation_check(args)
            if error:
                return args, {"error": f"verification: {error}"}
            return args, tools[name]({"expression": args["expression"]})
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
           finalize_max_tokens: int | None = None, evidence_selection: str | None = None,
           verify_text: str | None = None, verify_max_tokens: int = 4096) -> ReasonResult:
    """``evidence`` maps image_id -> evidence (see ``load_evidence``); a single evidence dict is accepted too.

    ``finalize_text`` (T-024) switches on one bounded answer-only call, at most one per question,
    when a call is cut off by ``finish_reason=length`` without a final answer or the model asks
    for tools at the final step. It is off when None. ``finalize_max_tokens`` caps that call.

    ``evidence_selection`` (T-025) names a rule in ``SELECTIONS`` (``targets_v1``); None sends the
    full evidence. Per-image selection info lands on ``ReasonResult.evidence_selection``.
    ``verify_text`` enables scope instructions, operand checks, and one answer-only verifier."""
    if plan.get("answerable") is False:
        return ReasonResult(ABSTAIN, abstained=True)
    if "regions" in evidence:
        evidence = {evidence["image_id"]: evidence}
    tools = default_tools() if tools is None else tools
    messages: list[dict] = []
    result = ReasonResult(None)
    try:
        system = load_prompt(prompt).text if prompt_text is None else prompt_text.rstrip("\n")
        visible_regions = {} if verify_text is not None else None
        shown = render_evidence(evidence, plan.get("targets", []), selection=evidence_selection, plan=plan,
                                question=question, info_out=result.evidence_selection if evidence_selection else None,
                                visible_regions=visible_regions)
        if verify_text is not None:
            system += "\n\n" + SCOPE_INSTRUCTIONS
        messages = [{"role": "system", "content": system + "\n" + shown},
                    {"role": "user", "content": f"Question: {question}\nPlan: {json.dumps(plan, ensure_ascii=False)}"}]
        defs = [d for d in tool_definitions(grounded_calculation=verify_text is not None)
                if d["function"]["name"] in tools]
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
            if verify_text is not None:
                instruction += " Return <ABSTAIN> if any requested item, endpoint or operand remains unsupported."
            final_, finish_, error_, sent, call_ = _answer_only(
                client, messages[:2], result.tool_calls, instruction, call_kw, errors)
            result.usage.add(call_)
            result.fallback_usage = Usage()
            result.fallback_usage.add(call_)
            result.finalize_trigger, result.error = trigger, error_
            result.fallback_trace = trace("reason", sent)
            finalized = True
            return final_, finish_

        def check_calculation(args):
            return calculation_error(args, visible_regions, result.tool_calls, plan)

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
                elif finalize_text and final and TEXT_TOOL_CALL.search(final):
                    final, finish = answer_only(finalize_text, fin_kw, FINALIZE_ERRORS, "tool_call")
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
                    args, res = _run_tool(
                        name, fn.get("arguments") or "", tools, evidence_ids, crops, crop_ids,
                        calculation_check=check_calculation if verify_text is not None else None,
                    )
                    failed_crop = stop_after_crop_failure and name == "crop_and_ask" and "error" in res
                    if visible_regions is not None and name == "crop_and_ask" and "error" not in res:
                        visible_regions[res["region_id"]] = res
                result.tool_calls.append({"tool": name, "args": args, "result": res})
                messages.append({"role": "tool", "tool_call_id": tc.get("id"),
                                 "content": json.dumps(res, ensure_ascii=False)})
            if failed_crop:
                final, finish = answer_only(CROP_FALLBACK_INSTRUCTION, base, CROP_FALLBACK_ERRORS, "crop")
                break
        if final is not None:
            pred, ids = parse_final(final)
            allowed = set(visible_regions) if visible_regions is not None else valid_citations | crop_ids
            result.pred_raw = pred
            result.cited_regions = list(dict.fromkeys(i for i in ids if i in allowed))
            result.dropped_citations = list(dict.fromkeys(i for i in ids if i not in allowed))
            if finalized and (pred == ABSTAIN or not pred or not result.cited_regions):
                result.pred_raw = ABSTAIN
                result.cited_regions.clear()
            if verify_text is not None and needs_verification(plan, question, result.tool_calls):
                if result.pred_raw == ABSTAIN:
                    result.verification = {"status": "abstained", "reason": result.error or "The reasoner abstained."}
                elif result.pred_raw and not result.error:
                    complete_evidence = render_evidence(evidence, plan.get("targets", [])) if evidence_selection else shown
                    _verify_answer(result, client, verify_text, verify_max_tokens, question, plan,
                                   complete_evidence, visible_regions)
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


def _verify_answer(result: ReasonResult, client, prompt: str, max_tokens: int, question: str, plan: dict,
                   evidence: str, visible_regions: dict) -> None:
    candidate = result.pred_raw
    error = None
    verdict = None
    if not result.cited_regions or result.dropped_citations:
        error = "The proposed answer needs valid, visible citations."
    else:
        messages = verification_messages(prompt, question, plan, candidate, result.cited_regions,
                                         evidence, result.tool_calls)
        call = client.chat(messages, temperature=0.0, max_tokens=max_tokens,
                           response_format={"type": "json_object"})
        result.usage.add(call)
        if call.ok:
            messages.append({"role": "assistant", **call.message})
        result.verification_trace = trace("reason", messages)
        if not call.ok:
            error = f"HTTP {call.http}: {call.error}"
        elif call.finish_reason == "length" or call.message.get("tool_calls"):
            error = "The verifier did not finish a plain verdict."
        else:
            verdict = parse_json(call.message.get("content"))
            error = verification_error(verdict, candidate, result.cited_regions,
                                       plan, result.tool_calls, visible_regions)
    result.verification = {"status": "unsupported" if error else "supported",
                           "reason": error or verdict["reason"].strip()[:500]}
    if error:
        result.pred_raw = ABSTAIN
        result.cited_regions.clear()
        result.error = f"verification: {error}"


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
