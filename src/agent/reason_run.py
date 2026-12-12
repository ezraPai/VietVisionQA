"""T-016 real run: planner (C5) then reasoner (C6) on cached evidence, with summary.

    python -m src.agent.reason_run --n 20 --prompt reason_v1 --budget 0.13
    python -m src.agent.reason_run --prompt reason_v2 --plans-from results/T-016/answers_<ts>.jsonl --budget 0.10
    python -m src.agent.reason_run --summarize results/T-016/answers_<v1>.jsonl [results/T-016/answers_<v2>.jsonl]

The summary is generated from the answers files; hand-classified errors live in
``results/T-016/error_analysis.md`` and are appended as is. Exact match here is rough (no
ANLS) and runs on ``pred``, the formatted answer (T-020); ``pred_raw`` is kept as the model wrote it.
"""

import argparse
import json
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.agent.api_schema import ROOT
from src.agent.formatter import format_answer
from src.agent.llm import Budget, BudgetExceeded, OpenRouterClient, load_env, load_prompt
from src.agent.planner import _pct, load_course_questions, plan as make_plan
from src.agent.reasoner import EvidenceError, default_tools, load_evidence, reason
from src.ids import ABSTAIN
from src.nlp.numbers import extract_numbers
from src.nlp.text import nfc
from src.tools.crop_and_ask import CROP_PROMPT_VERSION, make_crop_tool, qwen_crop_generator

OUT_DIR = ROOT / "results" / "T-016"
ERROR_NOTES = OUT_DIR / "error_analysis.md"
USAGE_KEYS = ("latency_s", "tokens_in", "tokens_out", "reasoning_tokens", "cost_usd", "n_calls")


# --------------------------------------------------------------------------- selection

def select_questions(n: int, prompt_version: str) -> tuple[list[dict], list[str]]:
    """First ``n`` questions of course_300 (file order) whose image has valid evidence.

    Returns (questions, skipped_qids)."""
    questions, skipped = [], []
    for q in load_course_questions(300, with_gold=True):
        try:
            load_evidence(q["image_ids"], prompt_version)
        except EvidenceError:
            skipped.append(q["qid"])
            continue
        questions.append(q)
        if len(questions) == n:
            break
    return questions, skipped


def questions_from_answers(path: Path) -> list[dict]:
    """Questions and plans of an earlier run, so a prompt change is the only variable."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [{"qid": r["qid"], "question": r["question"], "gold": r["gold"], "image_ids": r["image_ids"],
             "plan": r["plan"], "plan_error": r.get("plan_error"), "plan_usage": r["usage"]["plan"]}
            for r in rows]


LABELS_PATH = ROOT / "data" / "splits" / "gate_50_labels.json"


def questions_from_e03(path: Path, qids: list[str] | None = None, labels_path: Path = LABELS_PATH) -> list[dict]:
    """Questions and plans of an E-03 result file (SPEC 3.4 records), for a replay with one change.

    E-03 records have no ``image_ids`` or planner usage, so the image comes from the gate labels
    file and the plan is reused as recorded."""
    labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [{"qid": r["qid"], "question": r["question"], "gold": r["gold"], "image_ids": [labels[r["qid"]]["image_id"]],
             "plan": r["plan"], "plan_error": None}
            for r in rows if qids is None or r["qid"] in qids]


# --------------------------------------------------------------------------- rough match

def _norm(text: str) -> str:
    text = re.sub(r"\s+", " ", nfc(text or "")).strip().casefold()
    return text.strip(" .,;:!?\"'")


def rough_match(pred: str | None, golds: list[str]) -> dict:
    """``exact``: equal after NFC, case, whitespace, edge punctuation. ``contains``: a gold answer
    sits inside the prediction (diacritics kept). ``number``: both hold the same single number.
    Only a rough signal; T-019 (ANLS) and T-020 (formatter) replace it."""
    pred_n = _norm(pred or "")
    golds_n = [_norm(g) for g in golds]
    exact = pred_n in golds_n
    contains = any(g and g in pred_n for g in golds_n)
    number = False
    pred_nums = extract_numbers(pred or "")
    for g in golds:
        gold_nums = extract_numbers(g)
        if len(gold_nums) == 1 and gold_nums[0] in pred_nums:
            number = True
    return {"exact": exact, "contains": contains, "number": number}


def pred_of(record: dict) -> str | None:
    """The formatted answer of a record; files written before T-020 have no ``pred``, so format on the fly."""
    if "pred" in record:
        return record["pred"]
    raw = record.get("pred_raw")
    return None if raw is None else format_answer(raw, record.get("plan") or {})


# --------------------------------------------------------------------------- run

def _usage_dict(usage) -> dict:
    d = {k: getattr(usage, k) for k in USAGE_KEYS}
    d["providers"] = [p for p in usage.providers if p]
    return d


def _sum_usage(a: dict, b: dict) -> dict:
    out = {k: round(a[k] + b[k], 6) if isinstance(a[k], float) or isinstance(b[k], float) else a[k] + b[k]
           for k in USAGE_KEYS}
    out["providers"] = a["providers"] + b["providers"]
    return out


EMPTY_USAGE = {**{k: 0 for k in USAGE_KEYS}, "providers": []}


def run_question(q: dict, client, prompt: str, prompt_version: str, *,
                 crop_generate=None, crop_image_dir: Path | None = None,
                 plan_prompt: str = "plan_v1", temperature: float = 0.0,
                 max_rounds: int = 3, prompt_texts: dict[str, str] | None = None,
                 crop_recovery: bool = False, finalize: str | None = None,
                 finalize_max_tokens: int | None = None, crop_tool=None,
                 evidence_selection: str | None = None, verify: str | None = None,
                 verify_max_tokens: int = 4096, evidence_override: dict | None = None) -> tuple[dict, dict]:
    """Return (answers record, traces record). Never raises, except BudgetExceeded.

    ``finalize`` names a prompt (e.g. ``finalize_v1``) and switches on the T-024 answer-only step;
    its text comes from ``prompt_texts["finalize"]`` when given. Off (None) leaves records as before.
    ``evidence_selection`` (T-025, e.g. ``targets_v1``) sends selected regions instead of all; off (None)
    leaves records as before. ``crop_tool`` is a ready ``crop_and_ask`` callable (a replay of recorded results); it is used
    when ``crop_generate`` is None."""
    wall = time.perf_counter()
    prompt_texts = prompt_texts or {}
    traces = []
    if q.get("plan") is not None or q.get("plan_error"):  # reused plan
        plan, plan_error, plan_usage = q.get("plan"), q.get("plan_error"), EMPTY_USAGE
    else:
        p = make_plan(
            q["question"], q["image_ids"], client, prompt=plan_prompt,
            temperature=temperature, prompt_text=prompt_texts.get("plan"),
        )
        plan, plan_error, plan_usage = p.plan, p.error, _usage_dict(p.usage)
        traces.append(p.trace)
    record = {"qid": q["qid"], "question": q["question"], "gold": q["gold"], "image_ids": q["image_ids"],
              "prompt_versions": {"plan": plan_prompt, "reason": prompt, "perception": prompt_version},
              "params": {"temperature": temperature, "max_tokens": getattr(client, "max_tokens", None)},
              "plan": plan, "plan_error": plan_error, "pred_raw": None, "pred": None, "cited_regions": [],
              "dropped_citations": [], "tool_calls": [], "n_rounds": 0, "abstained": False, "error": None}
    if crop_generate is not None:
        record["prompt_versions"]["crop"] = CROP_PROMPT_VERSION
    finalize_text = None
    if finalize:
        finalize_text = prompt_texts.get("finalize") or load_prompt(finalize).text
        record["prompt_versions"]["finalize"] = finalize
        record["params"]["finalize_max_tokens"] = finalize_max_tokens
        record["finalize_trigger"] = None
    if evidence_selection:
        record["prompt_versions"]["evidence_selection"] = evidence_selection
        record["evidence_selection"] = None
    if verify:
        record["prompt_versions"]["verify"] = verify
        record["params"]["verify_max_tokens"] = verify_max_tokens
    verification = None
    reason_usage, finalize_usage = EMPTY_USAGE, EMPTY_USAGE
    if plan is None:
        record["error"] = f"plan failed: {plan_error}"
    else:
        try:
            evidence = (load_evidence(plan["images_needed"], prompt_version) if evidence_override is None
                        else {image_id: evidence_override[image_id] for image_id in plan["images_needed"]})
        except EvidenceError as exc:
            record["error"] = str(exc)
        else:
            if crop_generate is not None:
                crop_tool = make_crop_tool(
                    evidence, crop_generate, image_dir=crop_image_dir, prompt_text=prompt_texts.get("crop"),
                    recover=crop_recovery,
                )
            r = reason(
                q["question"], plan, evidence, client, default_tools(crop_tool),
                prompt=prompt, temperature=temperature, max_rounds=max_rounds,
                prompt_text=prompt_texts.get("reason"), stop_after_crop_failure=crop_recovery,
                finalize_text=finalize_text, finalize_max_tokens=finalize_max_tokens,
                evidence_selection=evidence_selection,
                verify_text=(prompt_texts.get("verify") or load_prompt(verify).text) if verify else None,
                verify_max_tokens=verify_max_tokens,
            )
            if evidence_selection:
                record["evidence_selection"] = r.evidence_selection
            record.update(pred_raw=r.pred_raw, cited_regions=r.cited_regions, dropped_citations=r.dropped_citations,
                          tool_calls=r.tool_calls, n_rounds=r.n_rounds, abstained=r.abstained, error=r.error)
            if r.pred_raw is not None:
                record["pred"] = format_answer(r.pred_raw, plan)
            reason_usage = _usage_dict(r.usage)
            if finalize_text is not None:
                record["finalize_trigger"] = r.finalize_trigger
                if r.fallback_usage is not None:
                    finalize_usage = _usage_dict(r.fallback_usage)
            traces.append(r.trace)
            if r.fallback_trace is not None:
                traces.append(r.fallback_trace)
            if r.verification_trace is not None:
                traces.append(r.verification_trace)
            verification = r.verification
    record["usage"] = {"plan": plan_usage, "reason": reason_usage, "total": _sum_usage(plan_usage, reason_usage)}
    if finalize_text is not None:  # already inside ``reason``; not added to the total again
        record["usage"]["finalize"] = finalize_usage
    record["latency_s"] = record["usage"]["total"]["latency_s"]  # time spent in API calls
    record["wall_s"] = round(time.perf_counter() - wall, 3)
    saved_trace = {"qid": q["qid"], "calls": traces}
    if verification is not None:
        saved_trace["verification"] = verification
    return record, saved_trace


def run(questions: list[dict], client, prompt: str, prompt_version: str, path: Path, *,
        crop_generate=None, crop_image_dir: Path | None = None, finalize: str | None = None,
        finalize_max_tokens: int | None = None, evidence_selection: str | None = None) -> list[dict]:
    traces_path = path.with_suffix(".traces.jsonl")
    records = []
    for q in questions:
        record, tr = run_question(
            q, client, prompt, prompt_version,
            crop_generate=crop_generate, crop_image_dir=crop_image_dir,
            finalize=finalize, finalize_max_tokens=finalize_max_tokens, evidence_selection=evidence_selection,
        )
        records.append(record)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        with traces_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")
        print(f"{q['qid']:>7s} rounds={record['n_rounds']} tools={len(record['tool_calls'])} "
              f"cited={len(record['cited_regions'])} err={record['error']} "
              f"cost=${record['usage']['total']['cost_usd']:.5f} pred={str(record['pred'])[:60]!r}")
    return records


# --------------------------------------------------------------------------- summary

def stats(records: list[dict]) -> dict:
    n = len(records)
    abstained = [r for r in records if r["abstained"]]
    errored = [r for r in records if r["error"]]
    answered = [r for r in records if r["pred_raw"] and not r["abstained"] and not r["error"]]
    calls = [c for r in records for c in r["tool_calls"]]
    by_tool = Counter(c["tool"] for c in calls)
    err_by_tool = Counter(c["tool"] for c in calls if "error" in c["result"])
    lat = [r["latency_s"] for r in records]
    cost = [r["usage"]["total"]["cost_usd"] for r in records]
    matches = [rough_match(pred_of(r), r["gold"]) for r in records]
    return {
        "n": n, "answered": len(answered), "abstained": len(abstained), "errored": len(errored),
        "cited_nonempty": sum(bool(r["cited_regions"]) for r in records if not r["abstained"]),
        "non_abstained": n - len(abstained),
        "answered_cited": sum(bool(r["cited_regions"]) for r in answered),
        "dropped_ids": sum(len(r["dropped_citations"]) for r in records),
        "dropped_questions": sum(bool(r["dropped_citations"]) for r in records),
        "tool_calls": dict(by_tool), "tool_errors": dict(err_by_tool),
        "crop_asked": sum(1 for r in records if any(c["tool"] == "crop_and_ask" for c in r["tool_calls"])),
        "rounds": dict(sorted(Counter(r["n_rounds"] for r in records).items())),
        "cost_total": sum(cost), "cost_mean": statistics.mean(cost) if cost else 0.0,
        "reason_cost": sum(r["usage"]["reason"]["cost_usd"] for r in records),
        "lat_p50": _pct(lat, .5) if lat else 0.0, "lat_p90": _pct(lat, .9) if lat else 0.0,
        "lat_max": max(lat) if lat else 0.0,
        "tokens_in": statistics.mean(r["usage"]["total"]["tokens_in"] for r in records) if records else 0,
        "tokens_out": statistics.mean(r["usage"]["total"]["tokens_out"] for r in records) if records else 0,
        "exact": sum(m["exact"] for m in matches), "contains": sum(m["contains"] for m in matches),
        "number": sum(m["number"] for m in matches),
        "either": sum(m["exact"] or m["contains"] or m["number"] for m in matches),
        "providers": dict(Counter(str(p) for r in records for k in ("plan", "reason")
                                  for p in r["usage"][k]["providers"])),
    }


def _cell(text, width=60) -> str:
    text = str(text).replace("|", "\\|").replace("\n", " ⏎ ")
    return text if len(text) <= width else text[:width - 1] + "…"


def summarize(runs: list[tuple[str, str, list[dict]]], plan_summary: str | None = None) -> str:
    """``runs`` = [(label, answers file name, records)]; the first is the base, others are compared."""
    s = [(label, name, records, stats(records)) for label, name, records in runs]
    base = s[0][2]
    types = Counter((r["plan"] or {}).get("type", "plan failed") for r in base)
    images = Counter(r["image_ids"][0] for r in base)
    n_number = sum((r["plan"] or {}).get("answer_type") == "number" for r in base)
    lines = ["# T-016 reasoner summary (C6, real evidence)", "",
             "Generated by `python -m src.agent.reason_run --summarize ...`. Numbers come from the answers files; "
             "the error list at the end is hand-classified.", "",
             "Model `nvidia/nemotron-3-ultra-550b-a55b`, temperature 0, `max_rounds = 3`, evidence `perc_v1`, "
             "planner `plan_v1`, `calculate` real, `crop_and_ask` **stub** (T-017 not landed: it returns "
             "`{\"error\": \"crop_and_ask is not available yet\"}`).", "",
             "Dev set (not for the T-021 gate): the first 20 `course_300` questions with valid evidence, "
             f"qids: {', '.join(r['qid'] for r in base)}.", "",
             f"Skew: {len(images)} distinct images ({', '.join(f'{k} ×{v}' for k, v in images.most_common())}); "
             f"plan types {dict(types.most_common())}; {n_number} of {len(base)} plans have `answer_type: number`. "
             "A set this small and this extractive exercises arithmetic and `crop_and_ask` only a little.", ""]
    heads = ["Metric"] + [f"{label}" for label, *_ in s]
    lines += ["## Results", "", "| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]

    def row(name, fn):
        lines.append(f"| {name} | " + " | ".join(fn(st) for *_, st in s) + " |")

    row("Questions", lambda t: str(t["n"]))
    row("Answered / abstained / errored", lambda t: f"{t['answered']} / {t['abstained']} / {t['errored']}")
    row("Non-abstained with non-empty `cited_regions`", lambda t: f"{t['cited_nonempty']}/{t['non_abstained']}")
    row("Cited IDs dropped (not in evidence or crops)",
        lambda t: f"{t['dropped_ids']} IDs in {t['dropped_questions']} questions")
    row("Tool calls", lambda t: str(t["tool_calls"] or "{}"))
    row("Tool call errors", lambda t: str(t["tool_errors"] or "{}"))
    row("Questions where the model asked for `crop_and_ask`", lambda t: f"{t['crop_asked']}/{t['n']}")
    row("`n_rounds` (rounds → questions)", lambda t: str(t["rounds"]))
    row("Cost total / mean per question",
        lambda t: f"${t['cost_total']:.5f} / ${t['cost_mean']:.5f} (reasoner only: ${t['reason_cost']:.5f})")
    row("API latency per question, s (p50 / p90 / max)",
        lambda t: f"{t['lat_p50']:.2f} / {t['lat_p90']:.2f} / {t['lat_max']:.2f}")
    row("Tokens in / out per question (mean)", lambda t: f"{t['tokens_in']:.0f} / {t['tokens_out']:.0f}")
    row("Rough exact match vs gold", lambda t: f"{t['exact']}/{t['n']}")
    row("Gold inside prediction", lambda t: f"{t['contains']}/{t['n']}")
    row("Same number as gold", lambda t: f"{t['number']}/{t['n']}")
    row("Any of the three", lambda t: f"{t['either']}/{t['n']}")
    row("Providers", lambda t: str(t["providers"]))
    lines += ["", "Rough match on `pred` (the T-020 formatter output): exact = equal after NFC, case folding, whitespace and edge punctuation; "
              "no ANLS (T-019). Latency is time inside API calls; the planner is "
              "included only for runs that called it. Runs: " +
              "; ".join(f"{label} = `{name}`" for label, name, *_ in s) + ".", ""]
    if plan_summary:
        lines += [f"Plans are those of `{plan_summary}` (planner not rerun).", ""]

    lines += ["## Per question", ""]
    head = "| qid | gold | " + " | ".join(f"{label} pred | {label} ok | {label} cited | {label} tools" for label, *_ in s) + " |"
    lines += [head, "|" + "---|" * (2 + 4 * len(s))]
    by_label = [{r["qid"]: r for r in records} for _, _, records, _ in s]
    for r in base:
        cells = [r["qid"], _cell("; ".join(r["gold"]), 40)]
        for recs in by_label:
            x = recs.get(r["qid"])
            if x is None:
                cells += ["—"] * 4
                continue
            m = rough_match(pred_of(x), x["gold"])
            ok = "exact" if m["exact"] else "contains" if m["contains"] else "number" if m["number"] else "no"
            tools = ",".join(c["tool"] + ("!" if "error" in c["result"] else "") for c in x["tool_calls"]) or "—"
            cells += [_cell(pred_of(x) if not x["error"] else f"ERROR {x['error']}", 60), ok,
                      str(len(x["cited_regions"])), tools]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    if ERROR_NOTES.exists():
        lines += [ERROR_NOTES.read_text(encoding="utf-8").rstrip(), ""]
    return "\n".join(lines)


def read_answers(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="T-016 real run (planner + reasoner) and summary")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--prompt", default="reason_v1")
    parser.add_argument("--evidence", default="perc_v1", help="evidence prompt version under cache/evidence/")
    parser.add_argument("--budget", type=float, help="hard cap in USD for this run")
    parser.add_argument("--plans-from", type=Path, help="answers file whose questions and plans are reused")
    parser.add_argument("--qids", nargs="+", help="run only these qids (a follow-up run, written to its own file)")
    parser.add_argument("--override", type=Path, help="with --summarize: answers file whose records replace the "
                        "same qids of the last run (a documented follow-up, e.g. a higher max_tokens)")
    parser.add_argument("--resume", type=Path, help="answers file to continue: skip its qids, append to it")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--model", default=None)
    parser.add_argument("--crop", action="store_true", help="Enable local Qwen crop_and_ask.")
    parser.add_argument("--crop-model-dir", type=Path, help="Local Qwen3-VL-4B-Instruct checkpoint.")
    parser.add_argument("--crop-image-dir", type=Path, help="Read benchmark JPEGs from this folder.")
    parser.add_argument("--crop-gpu", type=int, default=0, help="CUDA device index for Qwen.")
    parser.add_argument("--finalize", metavar="PROMPT", help="Prompt name (e.g. finalize_v1) that switches on the "
                        "T-024 answer-only step after a truncated reply or a tool request at the final step.")
    parser.add_argument("--finalize-max-tokens", type=int, help="max_tokens of that one extra call.")
    parser.add_argument("--evidence-selection", choices=["targets_v1"], help="T-025: send the regions the plan "
                        "targets select instead of all regions (off by default).")
    parser.add_argument("--summarize", nargs="+", type=Path, metavar="ANSWERS",
                        help="write summary.md from answers files (first = base, others compared)")
    parser.add_argument("--labels", nargs="+", help="column labels for --summarize (default v1, v2, ...)")
    args = parser.parse_args()

    if args.summarize:
        labels = args.labels or [f"v{i + 1}" for i in range(len(args.summarize))]
        runs = [(lab, p.name, read_answers(p)) for lab, p in zip(labels, args.summarize)]
        if args.override:
            lab, name, records = runs[-1]
            patch = {r["qid"]: r for r in read_answers(args.override)}
            records = [patch.get(r["qid"], r) for r in records]
            runs[-1] = (lab, f"{name} (+ {args.override.name} for qid {', '.join(patch)})", records)
        (OUT_DIR / "summary.md").write_text(summarize(runs), encoding="utf-8")
        print(f"wrote {OUT_DIR / 'summary.md'}")
        return
    if args.budget is None:
        parser.error("--budget is required for a real run")
    if args.crop_gpu < 0:
        parser.error("--crop-gpu must be non-negative")
    crop_enabled = args.crop or args.crop_model_dir is not None
    if bool(args.finalize) != (args.finalize_max_tokens is not None) or (args.finalize_max_tokens or 1) < 1:
        parser.error("--finalize and a positive --finalize-max-tokens go together.")

    import os
    model = args.model or os.environ.get("ULTRA_MODEL") or "nvidia/nemotron-3-ultra-550b-a55b"
    if args.plans_from:
        questions = questions_from_answers(args.plans_from)[:args.n]
        skipped = []
    else:
        questions, skipped = select_questions(args.n, args.evidence)
    if args.qids:
        questions = [q for q in questions if q["qid"] in args.qids]
    if args.resume:
        previous = read_answers(args.resume)
        crop_version = CROP_PROMPT_VERSION if crop_enabled else None
        if any(row["prompt_versions"].get("crop") != crop_version for row in previous):
            parser.error("Resume requires the same crop setting. Use --plans-from to start a new run.")
        done = {row["qid"] for row in previous}
        questions = [q for q in questions if q["qid"] not in done]
    print(f"{len(questions)} questions to run; skipped (no valid evidence): {skipped}")
    budget = Budget(args.budget)
    client = OpenRouterClient(load_env(), model=model, temperature=0.0, max_tokens=args.max_tokens, budget=budget)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = args.resume or OUT_DIR / f"answers_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.jsonl"
    crop_generate = None
    if crop_enabled:
        crop_generate = qwen_crop_generator(model_dir=args.crop_model_dir, gpu=args.crop_gpu)
    try:
        run(questions, client, args.prompt, args.evidence, path,
            crop_generate=crop_generate, crop_image_dir=args.crop_image_dir,
            finalize=args.finalize, finalize_max_tokens=args.finalize_max_tokens,
            evidence_selection=args.evidence_selection)
    except BudgetExceeded as exc:
        print(f"STOP: {exc}")
    finally:
        client.close()
    print(f"spent ${budget.spent:.5f} of ${budget.limit:.2f}; wrote {path}")


if __name__ == "__main__":
    main()
