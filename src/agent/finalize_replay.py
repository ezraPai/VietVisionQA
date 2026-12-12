"""T-024 replay of the eight E-03 failures with the bounded answer-only step, plus its report.

    python -m src.agent.finalize_replay --probe-reasoning --budget 0.01
    python -m src.agent.finalize_replay --budget 0.30 --finalize-max-tokens 4096
    python -m src.agent.finalize_replay --summarize [--notes results/T-024/notes.md]

Each case reuses the plan recorded in the E-03 run where it failed, so the finalize step is the only
variable. Evidence is the cached ``perc_v1``; ``data/splits/fresh_50.txt`` is never read (D-14, T-029).
Crop is the stub (no GPU here), see ``summary.md``.
"""

import argparse
import json
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path

from src.agent.api_schema import ROOT
from src.agent.llm import Budget, BudgetExceeded, OpenRouterClient, load_env
from src.agent.reason_run import LABELS_PATH, questions_from_e03, run_question
from src.eval.metrics import anls
from src.ids import ABSTAIN

OUT_DIR = ROOT / "results" / "T-024"
RUN_FILES = {"run1": OUT_DIR / "answers.jsonl", "run2": OUT_DIR / "answers_run2.jsonl"}
PROBE = OUT_DIR / "reasoning_probe.json"
E03 = ROOT / "results" / "E-03"
FORMATTER_RERUN, ORIGINAL_GATE = E03 / "e6145dda.jsonl", E03 / "2d3f5b7f.jsonl"
MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
REPLAY = [  # (qid, E-03 file the failure came from)
    ("130531", FORMATTER_RERUN), ("49109", FORMATTER_RERUN), ("63799", FORMATTER_RERUN),
    ("79661", FORMATTER_RERUN), ("79662", FORMATTER_RERUN),
    ("90617", ORIGINAL_GATE), ("114904", ORIGINAL_GATE), ("44192", ORIGINAL_GATE),
]
FAILURE_LABEL = {"no final answer (finish_reason=length)": "truncation",
                 "model still called tools after the final tool_choice=none request": "tool call at final step"}
CROP_REPLAY_QIDS = ("114904", "44192")  # their original crop results are replayed in order (no GPU needed)
PROBE_VARIANTS = {"max_tokens": {"max_tokens": 128}, "effort_low": {"effort": "low"}}
PROBE_PROMPT = ("Work out 17 * 23 + 19 * 29 - 31 * 11, then 3 more different arithmetic checks of your own, "
                "and give the first result as a single number.")
PROBE_CAP = 128  # honoured = reasoning_tokens <= 1.5 x this (for the effort variant: also well under the max_tokens variant)


# --------------------------------------------------------------------------- reasoning probe

def probe_reasoning(budget_usd: float, variant: str = "max_tokens") -> dict:
    """One cheap call with a ``reasoning`` setting under require_parameters and no provider pin (D-10).

    Results of all variants are kept side by side in ``reasoning_probe.json``."""
    reasoning = PROBE_VARIANTS[variant]
    budget = Budget(budget_usd)
    client = OpenRouterClient(load_env(), model=os.environ.get("ULTRA_MODEL") or MODEL, budget=budget)
    try:
        call = client.chat([{"role": "user", "content": PROBE_PROMPT}], max_tokens=1024, reasoning=reasoning)
    finally:
        client.close()
    out = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": client.model,
           "request_extras": {"reasoning": reasoning, "max_tokens": 1024, "provider": {"require_parameters": True}},
           "http": call.http, "error": call.error, "provider": call.provider, "finish_reason": call.finish_reason,
           "reasoning_tokens": call.reasoning_tokens, "completion_tokens": call.tokens_out,
           "prompt_tokens": call.tokens_in, "cost_usd": call.cost_usd, "latency_s": call.latency_s,
           "reply": (call.message.get("content") or "")[:300],
           "has_reasoning_field": bool(call.message.get("reasoning") or call.message.get("reasoning_details"))}
    out["honoured"] = bool(call.ok and call.reasoning_tokens and call.reasoning_tokens <= 1.5 * PROBE_CAP)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    allp = json.loads(PROBE.read_text(encoding="utf-8")) if PROBE.exists() else {}
    if "http" in allp:  # first version of the file held one bare result
        allp = {"max_tokens": allp}
    allp[variant] = out
    PROBE.write_text(json.dumps(allp, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- replay

def recorded_crop_tool(results: list[dict]):
    """A ``crop_and_ask`` that returns the E-03 results of the original run, in order.

    It replays what the Qwen tool returned at the time, so no GPU is needed. If the model asks for
    more crops than were recorded, or a recorded region does not fit the ID the loop assigns, the
    call errors and the result says so."""
    queue = list(results)

    def tool(args: dict, region_id: str | None = None) -> dict:
        if not queue:
            return {"error": "recorded replay has no further crop result"}
        result = queue.pop(0)
        if "error" not in result and result.get("region_id") != region_id:
            return {"error": f"recorded crop result is {result.get('region_id')}, expected {region_id}"}
        return dict(result)

    return tool


def replay(budget_usd: float, finalize_max_tokens: int, run: str, qids: list[str] | None,
           replay_crops: bool, max_tokens: int = 8192) -> None:
    answers = RUN_FILES[run]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["qid"] for line in answers.read_text(encoding="utf-8").splitlines() if line.strip()} \
        if answers.exists() else set()
    traces_path = answers.with_suffix(".traces.jsonl")
    budget = Budget(budget_usd)
    client = OpenRouterClient(load_env(), model=os.environ.get("ULTRA_MODEL") or MODEL, temperature=0.0,
                              max_tokens=max_tokens, budget=budget)
    try:
        for qid, source in REPLAY:
            if qid in done or (qids and qid not in qids):
                continue
            q = questions_from_e03(source, [qid])[0]
            crop_tool = None
            if replay_crops and qid in CROP_REPLAY_QIDS:
                original = next(json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()
                                if f'"qid": "{qid}"' in line)
                crop_tool = recorded_crop_tool([c["result"] for c in original["tool_calls"] if c["tool"] == "crop_and_ask"])
            try:
                record, tr = run_question(q, client, "reason_v2", "perc_v1", temperature=0.0, max_rounds=3,
                                          finalize="finalize_v1", finalize_max_tokens=finalize_max_tokens,
                                          crop_tool=crop_tool)
            except BudgetExceeded as exc:
                print(f"STOP: {exc}")
                break
            record["replay_source"] = source.name
            record["crop_mode"] = "recorded E-03 results" if crop_tool else "stub (unavailable)"
            with answers.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            with traces_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(tr, ensure_ascii=False) + "\n")
            fin = record["usage"]["finalize"]
            print(f"{qid:>7s} trigger={record['finalize_trigger']} err={record['error']} "
                  f"main_out={record['usage']['reason']['tokens_out'] - fin['tokens_out']} fin_out={fin['tokens_out']} "
                  f"cost=${record['usage']['total']['cost_usd']:.5f} pred={str(record['pred'])[:50]!r}", flush=True)
    finally:
        client.close()
    print(f"spent ${budget.spent:.5f} of ${budget.limit:.2f}; wrote {answers}")


# --------------------------------------------------------------------------- report

def outcome(record: dict) -> str:
    if record["pred_raw"] is None or (record["error"] and not str(record["error"]).startswith("finalize:")):
        return "error"
    return "abstain" if record["pred_raw"] == ABSTAIN else "answer"


def row(record: dict, labels: dict) -> dict:
    usage = record["usage"]
    fin = usage["finalize"]
    original = json.loads(next(line for line in Path(E03 / record["replay_source"]).read_text(encoding="utf-8")
                               .splitlines() if f'"qid": "{record["qid"]}"' in line))
    pred = record["pred"] or ""
    return {
        "qid": record["qid"], "source": labels[record["qid"]]["answer_source"],
        "original": FAILURE_LABEL.get(original["error"], original["error"]),
        "original_run": record["replay_source"].removesuffix(".jsonl"),
        "trigger": record["finalize_trigger"] or "none", "outcome": outcome(record), "error": record["error"],
        "pred": pred, "gold": "; ".join(record["gold"]), "anls": anls(pred, record["gold"]),
        "cited": record["cited_regions"], "crops": [c["tool"] for c in record["tool_calls"]],
        "main_in": usage["reason"]["tokens_in"] - fin["tokens_in"],
        "main_out": usage["reason"]["tokens_out"] - fin["tokens_out"],
        "fin_in": fin["tokens_in"], "fin_out": fin["tokens_out"],
        "cost": usage["total"]["cost_usd"], "fin_cost": fin["cost_usd"],
        "latency": usage["total"]["latency_s"], "fin_latency": fin["latency_s"],
        "original_anls": original["anls"],
    }


def cell(text, width=48) -> str:
    text = str(text).replace("|", "\\|").replace("\n", " ⏎ ")
    return text if len(text) <= width else text[:width - 1] + "…"


def table(rows: list[dict]) -> list[str]:
    lines = ["| QID | Answer source | Original failure (run) | Trigger | Outcome | Prediction | Gold | ANLS (was) | Cited regions | "
             "Tools | Main in/out | Fallback in/out | Cost $ (fallback) | Latency s (fallback) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        outcome_text = r["outcome"] + (f" (`{r['error']}`)" if r["error"] else "")
        lines.append(
            f"| {r['qid']} | {r['source']} | {r['original']} (`{r['original_run']}`) | {r['trigger']} | "
            f"{cell(outcome_text, 60)} | {cell(r['pred'])} | {cell(r['gold'])} | {r['anls']:.2f} ({r['original_anls']:.2f}) | "
            f"{', '.join(r['cited']) or '—'} | {', '.join(r['crops']) or '—'} | {r['main_in']}/{r['main_out']} | "
            f"{r['fin_in']}/{r['fin_out']} | {r['cost']:.5f} ({r['fin_cost']:.5f}) | "
            f"{r['latency']:.1f} ({r['fin_latency']:.1f}) |")
    return lines


def totals(rows: list[dict], cap) -> list[str]:
    n = len(rows)
    fired = [r for r in rows if r["trigger"] != "none"]
    recovered = [r for r in fired if r["outcome"] == "answer"]
    abstained = [r for r in rows if r["outcome"] == "abstain"]
    errors = [r for r in rows if r["outcome"] == "error"]
    fin_cost, fin_lat = sum(r["fin_cost"] for r in rows), sum(r["fin_latency"] for r in rows)
    total_cost, total_lat = sum(r["cost"] for r in rows), sum(r["latency"] for r in rows)
    triggers = {t: sum(r["trigger"] == t for r in fired) for t in sorted({r["trigger"] for r in fired})}
    causes = {}
    for r in abstained:
        causes.setdefault(r["error"] or "the main call answered `<ABSTAIN>` itself", []).append(r["qid"])
    out = [f"- The finalize step fired on {len(fired)} of {n} cases (triggers {triggers}); "
           f"the other {n - len(fired)} main calls finished normally this time.",
           f"- Recovered grounded answers: **{len(recovered)} of {len(fired)}** fired cases"
           + (f" (ANLS > 0 on {sum(r['anls'] > 0 for r in recovered)}, 1.00 on {sum(r['anls'] >= 1 for r in recovered)})"
              if recovered else "") + ".",
           f"- Abstentions: {len(abstained)}" + (" — " + "; ".join(f"{c}: {', '.join(q)}" for c, q in causes.items())
                                                 if causes else "") + ".",
           f"- Errors (no answer and no `finalize:` cause): {len(errors)}"
           + (" — " + "; ".join(f"{r['qid']}: {r['error']}" for r in errors) if errors else "") + "."]
    if fired:
        out += [f"- Extra cost of the fallback: ${fin_cost:.5f} of ${total_cost:.5f} spent on these {n} cases "
                f"({100 * fin_cost / total_cost:.0f}%); extra latency {fin_lat:.1f} s of {total_lat:.1f} s "
                f"(mean {statistics.mean(r['fin_latency'] for r in fired):.1f} s per fired case).",
                f"- Fallback output tokens {[r['fin_out'] for r in fired]} against a cap of {cap}."]
    return out


def summarize(notes: Path | None) -> str:
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    runs = {}
    for name, path in RUN_FILES.items():
        if path.exists():
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            runs[name] = (records, [row(r, labels) for r in records])
    everything = [r for _, rows in runs.values() for r in rows]
    lines = ["# T-024 bounded finalization for B3 (summary)", "",
             f"Replay of the {len(REPLAY)} E-03 failures on cached `perc_v1` evidence with the answer-only step "
             "`finalize_v1`. Tables and totals are generated by `python -m src.agent.finalize_replay --summarize` from "
             "[answers.jsonl](answers.jsonl) and [answers_run2.jsonl](answers_run2.jsonl) (traces: "
             "[answers.traces.jsonl](answers.traces.jsonl), [answers_run2.traces.jsonl](answers_run2.traces.jsonl)); "
             "the text under *Notes* is written by hand.", "",
             "## Setup", "",
             f"- Model `{MODEL}`, temperature 0, main `max_tokens` 8192, `reason_v2`, `max_rounds` 3, T-020 formatter "
             "(`pred` below is the formatted answer). Plans are reused from the E-03 run where each case failed "
             "(*original run*: `e6145dda` = formatter rerun, `2d3f5b7f` = original gate); the planner was not called.",
             "- Evidence `perc_v1` only. `data/splits/fresh_50.txt` was not read.",
             "- **Run 1**: all 8 cases, `finalize_max_tokens` = 4096. Crop is a **stub** (this machine has no CUDA GPU): "
             "`crop_and_ask` returns `{\"error\": \"crop_and_ask is not available yet\"}` and `crop_recovery` is off, so the "
             "T-023 stop rule is not active. The six truncation cases failed before any tool call, so the stub does not "
             "affect them. 114904 and 44192 originally got real Qwen results; with the stub they do **not** reproduce "
             "the original evidence.",
             "- **Run 2**: the five cases that needed more room or a closer replay, `finalize_max_tokens` = 8192. "
             "For 114904 and 44192 the recorded E-03 crop results are returned in order (no Qwen call), which "
             "reproduces the original evidence if the model asks for the same crops. 130531, 63799 and 79661 are the "
             "three truncation cases whose fallback ran in run 1.",
             "- Temperature 0 does not make a run repeatable across providers: several main calls that truncated in E-03 "
             "finished normally here (trigger `none`). Those rows show the normal path, not a recovery.", ""]
    for name, (records, rows) in runs.items():
        cap = records[0]["params"]["finalize_max_tokens"]
        lines += [f"## {name.replace('run', 'Run ')} per question (`finalize_max_tokens` = {cap}, "
                  f"crop: {', '.join(sorted({r.get('crop_mode', 'stub (unavailable)') for r in records}))})", ""] + table(rows)
        lines += ["", f"### {name.replace('run', 'Run ')} totals", ""] + totals(rows, cap) + [""]
    lines += ["ANLS is `src/eval/metrics.anls` on `pred` against the gold list; the figure in brackets is the score the "
              "question got in the E-03 run it failed in. Main in/out are the tokens of the tool loop; fallback in/out "
              "those of the one answer-only call. Latency is time inside API calls.", ""]
    spent = sum(r["cost"] for r in everything)
    probe_cost = 0.0
    if PROBE.exists():
        probes = json.loads(PROBE.read_text(encoding="utf-8"))
        probe_cost = sum(p["cost_usd"] for p in probes.values())
        lines += ["## Reasoning cap and effort probes", "",
                  "One call each, `max_tokens` 1024, `provider.require_parameters: true`, no provider pin, on a short "
                  "arithmetic prompt. A cap counts as honoured only if `reasoning_tokens` stays within 1.5 × the cap. "
                  "[Raw results](reasoning_probe.json).", "",
                  "| Setting sent | HTTP | Served by | Reasoning tokens | Completion tokens | Honoured |",
                  "|---|---|---|---|---|---|"]
        for p in probes.values():
            lines.append(f"| `reasoning: {json.dumps(p['request_extras']['reasoning'])}` | {p['http']} | {p['provider']} | "
                         f"{p['reasoning_tokens']} | {p['completion_tokens']} | {'yes' if p['honoured'] else 'no'} |")
        lines.append("")
    lines += [f"Spend: ${spent:.5f} on the replays + ${probe_cost:.5f} on the probes = ${spent + probe_cost:.5f} "
              "(hard caps: $0.30 for run 1, $0.22 for run 2, $0.01 per probe).", ""]
    if notes and Path(notes).exists():
        lines += [Path(notes).read_text(encoding="utf-8").rstrip(), ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe-reasoning", choices=sorted(PROBE_VARIANTS),
                        help="one call to test OpenRouter's reasoning cap or effort level")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--notes", type=Path, help="hand-written section appended to the summary")
    parser.add_argument("--budget", type=float, help="hard cap in USD for this invocation")
    parser.add_argument("--finalize-max-tokens", type=int)
    parser.add_argument("--run", choices=sorted(RUN_FILES), default="run1", help="answers file to append to")
    parser.add_argument("--qids", nargs="+", help="replay only these qids")
    parser.add_argument("--replay-crops", action="store_true",
                        help=f"for {', '.join(CROP_REPLAY_QIDS)} return the recorded E-03 crop results instead of the stub")
    args = parser.parse_args()
    if args.summarize:
        (OUT_DIR / "summary.md").write_text(summarize(args.notes), encoding="utf-8")
        print(f"wrote {OUT_DIR / 'summary.md'}")
        return
    if args.budget is None or args.budget <= 0:
        parser.error("--budget is required for a paid call")
    if args.probe_reasoning:
        print(json.dumps(probe_reasoning(args.budget, args.probe_reasoning), ensure_ascii=False, indent=2))
        return
    if not args.finalize_max_tokens or args.finalize_max_tokens < 1:
        parser.error("--finalize-max-tokens is required for the replay")
    replay(args.budget, args.finalize_max_tokens, args.run, args.qids, args.replay_crops)


if __name__ == "__main__":
    main()
