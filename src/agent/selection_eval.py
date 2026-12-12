"""T-025 evidence selection (``targets_v1``): offline measurement, paid replay and report.

    python -m src.agent.selection_eval --offline
    python -m src.agent.selection_eval --replay --budget 0.60
    python -m src.agent.selection_eval --summarize [--notes results/T-025/notes.md]

Development cases only: the gate 50 (plans and gold of ``results/E-03/e6145dda.jsonl``) and the 20
T-016 development questions (the six T-017 replay questions are among them). Evidence is the cached
``perc_v1`` (D-14). The frozen fresh split is never read; it belongs to T-029.
"""

import argparse
import itertools
import json
import os
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from src.agent.api_schema import ROOT
from src.agent.llm import Budget, BudgetExceeded, OpenRouterClient, load_env, load_prompt
from src.agent.reason_run import LABELS_PATH, pred_of, questions_from_answers, questions_from_e03, run_question
from src.agent.reasoner import EVIDENCE_DIR, SELECTIONS, TARGETS_V1, load_evidence, render_evidence
from src.eval.metrics import anls
from src.nlp.match import fuzzy_contains
from src.nlp.numbers import extract_numbers
from src.nlp.text import fold
from src.ids import ABSTAIN

OUT_DIR = ROOT / "results" / "T-025"
E03 = ROOT / "results" / "E-03" / "e6145dda.jsonl"
E03_TRACES = ROOT / "results" / "E-03" / "e6145dda.traces.jsonl"
T016 = ROOT / "results" / "T-016" / "answers_20261210_100354.jsonl"
T017 = ROOT / "results" / "T-017" / "answers_20261211_084557.jsonl"
DEV_LABELS = OUT_DIR / "dev_labels.json"
OFFLINE = OUT_DIR / "offline.json"
ANSWERS = {"full": OUT_DIR / "answers_full.jsonl", "selected": OUT_DIR / "answers_selected.jsonl"}
MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
PROMPT = "reason_v2"
LONG_PROMPT = 8000  # E-03 tokens_in above which a question counts as a long-prompt case
RANGE_GOLD = re.compile(r"\d\s*[°%]?\s*[cC]?\s*[-–]\s*\d")
RANGE_QUESTION = re.compile(r"(?<!\w)tu(?!\w).*(?<!\w)den(?!\w)|(?<!\w)khoang(?!\w)")
LIST_CUES = re.compile(r"(?<!\w)(nhung|cac|ke ten|liet ke)(?!\w)")


# --------------------------------------------------------------------------- cases

def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def dev_answer_sources(qids: list[str]) -> dict[str, str]:
    """``answer_source`` of the T-016 questions from the pinned benchmark (text columns only), cached.

    Returns ``unknown`` for a question it cannot resolve."""
    if DEV_LABELS.exists():
        cached = json.loads(DEV_LABELS.read_text(encoding="utf-8"))
        if set(qids) <= set(cached):
            return cached
    out = {q: "unknown" for q in qids}
    try:
        import yaml
        from datasets import load_dataset
        cfg = yaml.safe_load((ROOT / "configs" / "reasoned_answer_gate_t020.yaml").read_text(encoding="utf-8"))["dataset"]
        rows = load_dataset(cfg["id"], revision=cfg["revision"], split=cfg["split"], streaming=True,
                            columns=["question_id", "answer_source"])
        wanted = set(qids)
        for row in rows:
            if row["question_id"] in wanted:
                out[row["question_id"]] = row["answer_source"]
                wanted.discard(row["question_id"])
                if not wanted:
                    break
    except Exception as exc:  # offline or dataset unavailable: keep ``unknown`` and say so in the report
        print(f"answer_source lookup failed ({type(exc).__name__}: {exc}); dev cases stay 'unknown'", file=sys.stderr)
    if "unknown" not in out.values():
        DEV_LABELS.parent.mkdir(parents=True, exist_ok=True)
        DEV_LABELS.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def load_cases() -> list[dict]:
    """Gate 50 and T-016 development questions with the plan, gold, evidence and recorded E-03 outcome."""
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    cases = []
    for r in _read(E03):
        cases.append({"set": "gate", "qid": r["qid"], "question": r["question"], "gold": r["gold"], "plan": r["plan"],
                      "image_id": labels[r["qid"]]["image_id"], "answer_source": labels[r["qid"]]["answer_source"],
                      "tokens_in": r["tokens_in"], "n_rounds": r["n_rounds"], "anls": r["anls"],
                      "cited": r["cited_regions"], "t017": False})
    t017 = {r["qid"] for r in _read(T017)}
    dev = _read(T016)
    sources = dev_answer_sources([r["qid"] for r in dev])
    for r in dev:
        pred = pred_of(r) or ""
        cases.append({"set": "T-016", "qid": r["qid"], "question": r["question"], "gold": r["gold"], "plan": r["plan"],
                      "image_id": r["image_ids"][0], "answer_source": sources.get(r["qid"], "unknown"),
                      "tokens_in": r["usage"]["total"]["tokens_in"], "n_rounds": r["n_rounds"],
                      "anls": anls(pred, r["gold"]), "cited": r["cited_regions"], "t017": r["qid"] in t017})
    return [c for c in cases if c["plan"]]


# --------------------------------------------------------------------------- token calibration

def _msg_chars(m: dict) -> int:
    return len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or "", ensure_ascii=False)) \
        + len(json.dumps(m.get("reasoning_details") or "", ensure_ascii=False))


def sent_chars(trace: dict) -> tuple[int, int]:
    """(characters sent over all calls of one question, number of calls) rebuilt from a trace record."""
    total = calls = 0
    for call in trace["calls"]:
        msgs = call["messages"]
        ends = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        for end in ends:
            total += sum(_msg_chars(m) for m in msgs[:end])
            calls += 1
    return total, calls


def calibrate() -> dict:
    """Fit ``tokens_in = a * chars + b * calls`` over the 50 gate questions of e6145dda."""
    records = {r["qid"]: r for r in _read(E03)}
    xs, ys = [], []
    for t in _read(E03_TRACES):
        chars, calls = sent_chars(t)
        xs.append((chars, calls))
        ys.append(records[t["qid"]]["tokens_in"])
    # normal equations for two unknowns
    s11 = sum(c * c for c, _ in xs); s12 = sum(c * n for c, n in xs); s22 = sum(n * n for _, n in xs)
    t1 = sum(c * y for (c, _), y in zip(xs, ys)); t2 = sum(n * y for (_, n), y in zip(xs, ys))
    det = s11 * s22 - s12 * s12
    a, b = (t1 * s22 - t2 * s12) / det, (s11 * t2 - s12 * t1) / det
    errors = [abs(a * c + b * n - y) / y for (c, n), y in zip(xs, ys)]
    return {"a_tokens_per_char": a, "b_tokens_per_call": b, "chars_per_token": 1 / a, "n": len(ys),
            "median_abs_pct_error": statistics.median(errors), "max_abs_pct_error": max(errors)}


# --------------------------------------------------------------------------- gold items and coverage

def gold_items(gold: list[str]) -> list[str]:
    """Items to find in the evidence: each list entry, and for a range both endpoints."""
    items = []
    for g in gold:
        if g == ABSTAIN:
            continue
        for part in re.split(r",\s+|;\s+", g.strip()):
            part = part.strip()
            if not part:
                continue
            m = re.fullmatch(r"(.*?\d[^-–]*?)\s*[-–]\s*(\d.*)", part)
            if m and RANGE_GOLD.search(part):
                unit = re.search(r"[°%]?\s*[a-zA-Z]+$", m.group(2))
                items += [m.group(1).strip(), m.group(2).strip()]
                if unit and not re.search(r"[a-zA-Z]", m.group(1)):
                    items.append(m.group(1).strip() + unit.group(0).strip())
            else:
                items.append(part)
    return list(dict.fromkeys(items))


def is_range(case: dict) -> bool:
    return any(RANGE_GOLD.search(g) for g in case["gold"]) or bool(RANGE_QUESTION.search(fold(case["question"])))


def is_multi(case: dict) -> bool:
    """Multi-span by label, or (dev cases without a label) a list-shaped gold answer or list cue."""
    if case["answer_source"] == "multi-span":
        return True
    if case["answer_source"] != "unknown":
        return False
    return case["plan"].get("answer_type") == "list" or len(gold_items(case["gold"])) > 1 and bool(LIST_CUES.search(fold(case["question"])))


@lru_cache(maxsize=None)
def _covers(chunk: str, item: str) -> bool:
    if fuzzy_contains(chunk, item):
        return True
    nums = extract_numbers(item)
    return bool(nums) and len(re.sub(r"[\d.,\s°%a-zA-Z]", "", item)) == 0 and set(nums) <= set(extract_numbers(chunk))


def covered_items(chunks: list[str], items: list[str]) -> set[str]:
    return {it for it in items if any(_covers(c, it) for c in chunks)}


def visible_chunks(ev: dict, plan: dict, question: str, selection) -> tuple[list[str], str, dict]:
    """(texts the reasoner can read, the rendered evidence, selection info) for one case."""
    info: dict = {}
    rendered = render_evidence({ev["image_id"]: ev}, plan.get("targets", []), selection=selection, plan=plan,
                               question=question, info_out=info)
    chunks = [ev["summary"]]
    if selection is None:
        chunks += [r["text"] for r in ev["regions"]]
    else:
        # texts of the regions whose text is printed: read back from the rendering order
        shown = set(re.findall(r"^\[([^\]]+)\] \w+ bbox=", rendered, re.M))
        text_ids = _full_ids(ev, plan, question, selection)
        chunks += [r["text"] for r in ev["regions"] if r["region_id"] in shown and r["region_id"] in text_ids]
    return chunks, rendered, next(iter(info.values()), {"mode": "full"})


def _full_ids(ev: dict, plan: dict, question: str, selection) -> set[str]:
    from src.agent.reasoner import select_regions
    params = selection if isinstance(selection, dict) else SELECTIONS[selection]
    keep, _ = select_regions(ev, plan, question, params=params)
    return {r["region_id"] for r in ev["regions"]} if keep is None else {k for k, v in keep.items() if v == "full"}


def measure(cases: list[dict], params: dict | None, cal: dict, reason_text: str) -> list[dict]:
    """Per case: prompt tokens and gold coverage for the full and the selected rendering."""
    params = params or TARGETS_V1
    evidence = load_evidence(sorted({c["image_id"] for c in cases}), "perc_v1")
    rows = []
    for c in cases:
        ev = evidence[c["image_id"]]
        items = gold_items(c["gold"])
        user = f"Question: {c['question']}\nPlan: {json.dumps(c['plan'], ensure_ascii=False)}"
        row = {k: c[k] for k in ("set", "qid", "answer_source", "tokens_in", "n_rounds", "anls", "t017")}
        row.update(multi=is_multi(c), range=is_range(c), n_items=len(items), image_id=c["image_id"],
                   type=c["plan"].get("type"), answer_type=c["plan"].get("answer_type"))
        for name, sel in (("full", None), ("sel", params)):
            chunks, rendered, info = visible_chunks(ev, c["plan"], c["question"], sel)
            got = covered_items(chunks, items)
            row[name] = {"chars": len(reason_text) + 1 + len(rendered) + len(user),
                         "tokens": round(cal["a_tokens_per_char"] * (len(reason_text) + 1 + len(rendered) + len(user))),
                         "covered": sorted(got), "info": info}
        row["lost"] = sorted(set(row["full"]["covered"]) - set(row["sel"]["covered"]))
        row["gained"] = sorted(set(row["sel"]["covered"]) - set(row["full"]["covered"]))
        # kept citations: the cited regions of answers that scored well
        if c["anls"] >= 0.5 and c["cited"]:
            by_id = {r["region_id"]: r for r in ev["regions"]}
            keep_full = _full_ids(ev, c["plan"], c["question"], params)
            row["cited"] = c["cited"]
            row["cited_lost"] = [i for i in c["cited"] if i in by_id and i not in keep_full and by_id[i]["text"].strip()]
        else:
            row["cited"], row["cited_lost"] = None, None
        row["weak"] = row["sel"]["info"].get("n_matched", 0) < 2
        row["long"] = c["tokens_in"] > LONG_PROMPT
        rows.append(row)
    return rows


def totals(rows: list[dict]) -> dict:
    sel = [r for r in rows if r["sel"]["info"].get("mode") == "selected"]
    return {
        "n": len(rows), "n_selected": len(sel),
        "reasons": dict(Counter(r["sel"]["info"].get("reason") for r in rows)),
        "tokens_full_median": statistics.median(r["full"]["tokens"] for r in rows),
        "tokens_sel_median": statistics.median(r["sel"]["tokens"] for r in rows),
        "tokens_saved_total": sum(r["full"]["tokens"] - r["sel"]["tokens"] for r in rows),
        "tokens_full_total": sum(r["full"]["tokens"] for r in rows),
        "items_total": sum(r["n_items"] for r in rows),
        "items_full": sum(len(r["full"]["covered"]) for r in rows),
        "items_sel": sum(len(r["sel"]["covered"]) for r in rows),
        "n_lost_questions": sum(bool(r["lost"]) for r in rows),
        "lost_multi_or_range": [r["qid"] for r in rows if r["lost"] and (r["multi"] or r["range"])],
        "cited_checked": sum(r["cited"] is not None for r in rows),
        "cited_lost_questions": [r["qid"] for r in rows if r["cited_lost"]],
    }


def grid(cases: list[dict], cal: dict, reason_text: str) -> list[dict]:
    out = []
    for k, t_short, f_most in itertools.product((1.0, 1.5, 2.5), (0, 1500, 3000), (0.7, 0.8, 0.9)):
        params = {**TARGETS_V1, "k": k, "t_short": t_short, "f_most": f_most, "chars_per_token": cal["chars_per_token"]}
        rows = measure(cases, params, cal, reason_text)
        t = totals(rows)
        out.append({"k": k, "t_short": t_short, "f_most": f_most, "n_selected": t["n_selected"],
                    "tokens_saved_pct": 100 * t["tokens_saved_total"] / t["tokens_full_total"],
                    "lost_questions": t["n_lost_questions"], "lost_multi_or_range": t["lost_multi_or_range"],
                    "lost_items": t["items_full"] - t["items_sel"], "cited_lost": t["cited_lost_questions"]})
    return out


def offline(tune: bool) -> dict:
    cases = load_cases()
    cal = calibrate()
    reason_text = load_prompt(PROMPT).text
    params = {**TARGETS_V1, "chars_per_token": cal["chars_per_token"]}
    rows = measure(cases, params, cal, reason_text)
    result = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "calibration": cal,
              "params": params, "totals": totals(rows), "rows": rows}
    if tune:
        result["grid"] = grid(cases, cal, reason_text)
    elif OFFLINE.exists() and "grid" in (old := json.loads(OFFLINE.read_text(encoding="utf-8"))):
        result["grid"] = old["grid"]  # keep the last grid; it does not depend on the frozen parameters
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OFFLINE.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- replay

def replay_qids(rows: list[dict], limit: int = 25) -> list[tuple[str, str]]:
    """(qid, why) for the paid replay, in priority order, from the offline rows of the gate."""
    gate = [r for r in rows if r["set"] == "gate"]
    order, seen = [], set()

    def add(qid, why):
        if qid not in seen and len(order) < limit:
            seen.add(qid)
            order.append((qid, why))

    for r in gate:
        if r["sel"]["info"].get("mode") == "selected":
            add(r["qid"], "selection changes the prompt" + (" (multi-span)" if r["answer_source"] == "multi-span" else ""))
    for r in gate:
        if r["answer_source"] == "multi-span":
            add(r["qid"], "multi-span (same prompt)")
    for r in sorted(gate, key=lambda r: -r["tokens_in"]):
        if r["long"] or r["qid"] == "92057":
            add(r["qid"], "long prompt (same prompt)")
    for r in gate:
        if r["weak"]:
            add(r["qid"], "weak match (same prompt in both arms)")
    return order


def replay(budget_usd: float, limit: int, max_tokens: int = 8192) -> None:
    rows = json.loads(OFFLINE.read_text(encoding="utf-8"))["rows"]
    plan_rows = replay_qids(rows, limit)
    qids = [q for q, _ in plan_rows]
    questions = {q["qid"]: q for q in questions_from_e03(E03, qids)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = {name: {r["qid"] for r in _read(p)} if p.exists() else set() for name, p in ANSWERS.items()}
    budget = Budget(budget_usd)
    client = OpenRouterClient(load_env(), model=os.environ.get("ULTRA_MODEL") or MODEL, temperature=0.0,
                              max_tokens=max_tokens, budget=budget)
    why = dict(plan_rows)
    try:
        for qid in qids:
            q = questions[qid]
            for arm, sel in (("full", None), ("selected", "targets_v1")):
                if qid in done[arm]:
                    continue
                try:
                    record, tr = run_question(q, client, PROMPT, "perc_v1", temperature=0.0, max_rounds=3,
                                              finalize="finalize_v1", finalize_max_tokens=8192,
                                              evidence_selection=sel)
                except BudgetExceeded as exc:
                    print(f"STOP: {exc}")
                    return
                record["replay_case"] = why[qid]
                record["crop_mode"] = "stub (unavailable), crop_recovery off"
                with ANSWERS[arm].open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                with ANSWERS[arm].with_suffix(".traces.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(tr, ensure_ascii=False) + "\n")
                u = record["usage"]["total"]
                print(f"{qid:>7s} {arm:8s} in={u['tokens_in']} out={u['tokens_out']} err={record['error']} "
                      f"cost=${u['cost_usd']:.5f} pred={str(record['pred'])[:40]!r}", flush=True)
    finally:
        client.close()
        print(f"spent ${budget.spent:.5f} of ${budget.limit:.2f}")


# --------------------------------------------------------------------------- report

def _anls(r: dict) -> float:
    return anls(r["pred"] or "", r["gold"])


def _truncated(r: dict) -> bool:
    err = str(r["error"] or "")
    return r.get("finalize_trigger") == "length" or "length" in err


def arm_stats(records: list[dict]) -> dict:
    n = len(records)
    return {"n": n, "anls": sum(_anls(r) for r in records) / n if n else 0.0,
            "tokens_in": statistics.mean(r["usage"]["total"]["tokens_in"] for r in records) if n else 0,
            "tokens_in_median": statistics.median(r["usage"]["total"]["tokens_in"] for r in records) if n else 0,
            "cost": sum(r["usage"]["total"]["cost_usd"] for r in records),
            "latency": statistics.mean(r["usage"]["total"]["latency_s"] for r in records) if n else 0,
            "truncations": sum(_truncated(r) for r in records),
            "abstained": sum(bool(r["abstained"]) for r in records),
            "errors": sum(bool(r["error"]) and not str(r["error"]).startswith("finalize:") for r in records)}


def _cell(text, width=44) -> str:
    text = str(text).replace("|", "\\|").replace("\n", " ⏎ ")
    return text if len(text) <= width else text[:width - 1] + "…"


def summarize(notes: Path | None) -> str:
    data = json.loads(OFFLINE.read_text(encoding="utf-8"))
    rows, cal, tot = data["rows"], data["calibration"], data["totals"]
    p = data["params"]
    lines = ["# T-025 evidence selection by plan targets (`targets_v1`)", "",
             "Generated by `python -m src.agent.selection_eval --summarize` from [offline.json](offline.json), "
             "[answers_full.jsonl](answers_full.jsonl) and [answers_selected.jsonl](answers_selected.jsonl); the "
             "text under *Notes* is written by hand. Evidence is `perc_v1` only (D-14). `data/splits/fresh_50.txt` was not read.", "",
             "## Rule and switch", "",
             f"`evidence_selection: targets_v1` in the YAML config (part of the config hash) or `--evidence-selection targets_v1`; off by default. "
             f"Frozen parameters: gap `k` = {p['k']} median region heights, full evidence at or below {p['t_short']} estimated tokens, "
             f"at or above {p['f_most']:.0%} of regions kept, or fewer than {p['min_matches']} matched regions.", "",
             "## Offline measurement (no API)", "",
             f"{tot['n']} development cases: the 50 gate questions (plans and gold of `e6145dda`) and the 20 T-016 development questions "
             f"(6 of them are the T-017 replay questions). Token calibration against E-03 `tokens_in`: "
             f"`tokens_in = {cal['a_tokens_per_char']:.4f} × chars + {cal['b_tokens_per_call']:.0f} × calls` "
             f"({cal['chars_per_token']:.2f} chars/token), median absolute error {cal['median_abs_pct_error']:.1%}, "
             f"max {cal['max_abs_pct_error']:.1%} over {cal['n']} questions.", ""]
    by = {}
    for r in rows:
        by.setdefault(r["answer_source"], []).append(r)
    lines += ["| answer_source | n | selected | prompt tokens full → selected (median) | gold items | covered full | covered selected | lost items |",
              "|---|---|---|---|---|---|---|---|"]
    for name, rs in [*sorted(by.items()), ("**all**", rows)]:
        lines.append(f"| {name} | {len(rs)} | {sum(r['sel']['info'].get('mode') == 'selected' for r in rs)} | "
                     f"{statistics.median(r['full']['tokens'] for r in rs):.0f} → {statistics.median(r['sel']['tokens'] for r in rs):.0f} | "
                     f"{sum(r['n_items'] for r in rs)} | {sum(len(r['full']['covered']) for r in rs)} | "
                     f"{sum(len(r['sel']['covered']) for r in rs)} | {sum(len(r['lost']) for r in rs)} |")
    lines += ["", f"Fallback reasons: {tot['reasons']}. Total prompt tokens saved: {tot['tokens_saved_total']} of {tot['tokens_full_total']} "
              f"({100 * tot['tokens_saved_total'] / tot['tokens_full_total']:.1f}%). Questions with a coverage loss: {tot['n_lost_questions']}"
              f" (multi-span or range: {tot['lost_multi_or_range'] or 'none'}). Cited regions of correct answers kept: "
              f"{tot['cited_checked'] - len(tot['cited_lost_questions'])}/{tot['cited_checked']} questions"
              f"{' — lost in ' + ', '.join(tot['cited_lost_questions']) if tot['cited_lost_questions'] else ''}.", ""]
    if "grid" in data:
        lines += ["### Parameter grid (development cases)", "", "| k | t_short | f_most | selected | tokens saved | lost items | lost multi/range | cited lost |",
                  "|---|---|---|---|---|---|---|---|"]
        for g in data["grid"]:
            lines.append(f"| {g['k']} | {g['t_short']} | {g['f_most']} | {g['n_selected']} | {g['tokens_saved_pct']:.1f}% | "
                         f"{g['lost_items']} | {', '.join(g['lost_multi_or_range']) or '—'} | {', '.join(g['cited_lost']) or '—'} |")
        lines.append("")
    lines += ["### Questions of interest", "",
              "Coverage losses, long prompts (E-03 `tokens_in` > 8k, and 92057) and weak matches (0–1 matched regions).", "",
              "| qid | set | source | why listed | regions kept/total | tokens full → sel | gold items covered (full / sel) | lost | E-03 tokens_in |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        why = [w for w, f in (("loss", r["lost"]), ("long", r["long"] or r["qid"] == "92057"), ("weak", r["weak"])) if f]
        if not why:
            continue
        i = r["sel"]["info"]
        lines.append(f"| {r['qid']} | {r['set']} | {r['answer_source']} | {', '.join(why)} | {i.get('n_kept', '—')}/{i.get('n_regions', '—')} "
                     f"({i.get('reason')}) | {r['full']['tokens']} → {r['sel']['tokens']} | {len(r['full']['covered'])}/{r['n_items']} / "
                     f"{len(r['sel']['covered'])}/{r['n_items']} | {_cell('; '.join(r['lost']) or '—', 40)} | {r['tokens_in']} |")
    lines.append("")
    if all(p.exists() for p in ANSWERS.values()):
        full = {r["qid"]: r for r in _read(ANSWERS["full"])}
        sel = {r["qid"]: r for r in _read(ANSWERS["selected"])}
        qids = [q for q in full if q in sel]
        why = {r["qid"]: r["replay_case"] for r in full.values()}
        labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        info = {q: sel[q].get("evidence_selection") or {} for q in qids}
        changed = [q for q in qids if any(v.get("mode") == "selected" for v in info[q].values())]
        lines += ["## Paid replay", "",
                  f"{len(qids)} gate questions, plans reused from `e6145dda`, same settings in both arms: `{MODEL}`, `{PROMPT}`, temperature 0, "
                  "`max_tokens` 8192, `max_rounds` 3, T-020 formatter, `finalize_v1` (8192), `perc_v1`, **crop = stub** (this machine has no GPU; "
                  "`crop_and_ask` returns `{\"error\": \"crop_and_ask is not available yet\"}` in both arms, `crop_recovery` off, which matches "
                  "e6145dda where all 13 crop calls failed with CUDA out of memory). Questions where the selection changed the prompt: "
                  f"{len(changed)}; the others got the same prompt in both arms and measure provider noise only.", ""]
        groups = {"all": qids, "selection changed the prompt": changed,
                  "same prompt (noise)": [q for q in qids if q not in changed]}
        for src in sorted({labels[q]["answer_source"] for q in qids}):
            groups[src] = [q for q in qids if labels[q]["answer_source"] == src]
        lines += ["| group | n | ANLS full | ANLS selected | wins / losses / ties | input tokens full → sel (mean) | cost full → sel | latency s full → sel | truncations | abstentions |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name, qs in groups.items():
            if not qs:
                continue
            a, b = arm_stats([full[q] for q in qs]), arm_stats([sel[q] for q in qs])
            w = sum(_anls(sel[q]) > _anls(full[q]) + 1e-9 for q in qs)
            l = sum(_anls(sel[q]) < _anls(full[q]) - 1e-9 for q in qs)
            lines.append(f"| {name} | {len(qs)} | {a['anls']:.3f} | {b['anls']:.3f} | {w} / {l} / {len(qs) - w - l} | "
                         f"{a['tokens_in']:.0f} → {b['tokens_in']:.0f} | ${a['cost']:.4f} → ${b['cost']:.4f} | "
                         f"{a['latency']:.1f} → {b['latency']:.1f} | {a['truncations']} → {b['truncations']} | {a['abstained']} → {b['abstained']} |")
        lines += ["", "| qid | source | case | prompt | pred full | pred selected | gold | ANLS full → sel | in tokens full → sel | cost full → sel |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for q in qids:
            i = next(iter(info[q].values()), {})
            kind = f"selected ({i.get('n_kept')}/{i.get('n_regions')})" if q in changed else f"same ({i.get('reason')})"
            lines.append(f"| {q} | {labels[q]['answer_source']} | {why[q]} | {kind} | {_cell(full[q]['pred'] or full[q]['error'] or '', 30)} | "
                         f"{_cell(sel[q]['pred'] or sel[q]['error'] or '', 30)} | {_cell('; '.join(full[q]['gold']), 30)} | "
                         f"{_anls(full[q]):.2f} → {_anls(sel[q]):.2f} | {full[q]['usage']['total']['tokens_in']} → {sel[q]['usage']['total']['tokens_in']} | "
                         f"${full[q]['usage']['total']['cost_usd']:.4f} → ${sel[q]['usage']['total']['cost_usd']:.4f} |")
        spent = sum(r["usage"]["total"]["cost_usd"] for r in [*full.values(), *sel.values()])
        lines += ["", f"Spend: ${spent:.5f} (hard cap $0.60). ANLS is `src/eval/metrics.anls` on `pred` against the gold list.", ""]
    if notes and Path(notes).exists():
        lines += [Path(notes).read_text(encoding="utf-8").rstrip(), ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="measure size and gold coverage, no API")
    parser.add_argument("--no-grid", action="store_true", help="skip the parameter grid")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--budget", type=float, help="hard cap in USD for the replay")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--notes", type=Path)
    args = parser.parse_args()
    if args.offline:
        result = offline(tune=not args.no_grid)
        print(json.dumps({"calibration": result["calibration"], "totals": result["totals"]}, ensure_ascii=False, indent=1))
    elif args.replay:
        if args.budget is None or args.budget <= 0:
            parser.error("--budget is required for a paid replay")
        replay(args.budget, args.limit)
    elif args.summarize:
        (OUT_DIR / "summary.md").write_text(summarize(args.notes), encoding="utf-8")
        print(f"wrote {OUT_DIR / 'summary.md'}")
    else:
        parser.error("choose --offline, --replay or --summarize")


if __name__ == "__main__":
    main()
