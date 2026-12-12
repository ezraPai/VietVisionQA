"""Prepare and compare B1, B3, and verified B3 on the frozen T-029 cohorts."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from statistics import fmean
from urllib.parse import unquote, urlsplit

import yaml

from src.agent.reason_run import run_question
from src.eval.questions import Question
from src.eval.run_config import ROOT, load_run
from src.eval.run_output import RunOutput, read_jsonl
from src.ids import dataset_image_id
from src.perception.evidence import read_cached_evidence


SPLITS = {"original_gate": "gate_50", "fresh_validation": "fresh_50"}
B1_RUN = "abc0e4da"
TEMPLATE = "configs/paired_validation.yaml"
ARMS = ("B1", "B3 baseline", "B3 with verify")


@dataclass(frozen=True)
class Cohort:
    name: str
    manifest: str
    ids: list[str]
    labels: dict
    questions: dict[str, Question]
    baseline: dict
    evidence: dict


def _image_urls(trace):
    return [
        block["url"]
        for call in trace["calls"]
        for message in call["messages"]
        if isinstance(message.get("content"), list)
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "image"
    ]


def load_cohorts(root: Path = ROOT) -> dict[str, Cohort]:
    """Read the saved B1 rows and confirm their images, golds, splits, and evidence."""
    template = load_run(root / TEMPLATE, root=root).settings
    dataset = template["dataset"]
    prefix = f"https://huggingface.co/datasets/{dataset['id']}/resolve/{dataset['revision']}/images/"
    old_rows = read_jsonl(root / "results" / "E-01" / f"{B1_RUN}.jsonl")
    old_traces = read_jsonl(root / "results" / "E-01" / f"{B1_RUN}.traces.jsonl")
    b1 = {row["qid"]: row for row in old_rows}
    b1_traces = {trace["qid"]: trace for trace in old_traces}
    if len(b1) != len(old_rows) or len(b1_traces) != len(old_traces):
        raise ValueError("Duplicate saved B1 question IDs.")
    cohorts = {}
    for name, stem in SPLITS.items():
        manifest = f"data/splits/{stem}.txt"
        ids = (root / manifest).read_text(encoding="utf-8").splitlines()
        labels = json.loads((root / "data" / "splits" / f"{stem}_labels.json").read_bytes())
        if len(ids) != 50 or len(set(ids)) != 50 or set(labels) != set(ids):
            raise ValueError(f"The frozen {name} manifest must have 50 labeled question IDs.")
        questions, evidence = {}, {}
        for qid in ids:
            row = b1[qid]
            urls = _image_urls(b1_traces[qid])
            if row["system"] != "B1" or row["config_hash"] != B1_RUN or len(urls) != 1:
                raise ValueError(f"B1 provenance differs for {qid}.")
            source = urls[0]
            path = PurePosixPath(urlsplit(source).path)
            filename = unquote(path.name)
            image_id = labels[qid]["image_id"]
            if not source.startswith(prefix) or dataset_image_id(filename) != image_id:
                raise ValueError(f"B1 source image differs from the frozen label for {qid}.")
            if image_id not in evidence:
                cache = root / "cache" / "evidence" / "perc_v1" / f"{image_id}.json"
                record = read_cached_evidence(cache, image_id, source)
                if record is None:
                    raise ValueError(f"Missing or invalid perc_v1 evidence at {cache}.")
                evidence[image_id] = record
            if evidence[image_id]["source"]["path"] != source:
                raise ValueError(f"Conflicting B1 source URLs for {image_id}.")
            if len(row["gold"]) != 1:
                raise ValueError(f"Expected one saved benchmark answer for {qid}.")
            questions[qid] = Question(qid, filename, row["question"], row["gold"][0])
        cohorts[name] = Cohort(name, manifest, ids, labels, questions, {qid: b1[qid] for qid in ids}, evidence)
    gate, fresh = cohorts.values()
    if set(gate.ids) & set(fresh.ids) or gate.evidence.keys() & fresh.evidence.keys():
        raise ValueError("The two frozen cohorts must use disjoint questions and images.")
    if (len(gate.evidence), len(fresh.evidence)) != (46, 35):
        raise ValueError("Expected 46 original-gate and 35 fresh validation images.")
    return cohorts


def create_config(root, directory, cohort, plans=None):
    """Materialize an E-03 config for a cohort and bind verification to the saved B3 plans."""
    settings = yaml.safe_load((root / TEMPLATE).read_text(encoding="utf-8"))
    settings["dataset"]["questions"] = cohort.manifest
    arm = "baseline"
    if plans is not None:
        payload = json.dumps({qid: entry["plan"] for qid, entry in plans.items()}, sort_keys=True, ensure_ascii=False)
        settings["shared_plan_sha256"] = sha256(payload.encode("utf-8")).hexdigest()
        settings["prompts"]["verify"] = "verify_v1"
        settings["verify_max_tokens"] = 8192
        arm = "verification"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{cohort.name}_{arm}.yaml"
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    return path, load_run(path, root=root)


def shared_plans(baseline: RunOutput) -> dict:
    rows = baseline.read_complete()
    if rows is None:
        raise ValueError("Finish this cohort's B3 baseline before running verification.")
    traces = read_jsonl(baseline.traces)
    return {
        row["qid"]: {"plan": row["plan"], "error": row["error"], "usage": trace["planner_usage"]}
        for row, trace in zip(rows, traces)
    }


def paired_runner(plans=None):
    """Save planner usage in the baseline and reuse its exact plans in verification."""
    def infer(question, *args, **kwargs):
        if plans is not None:
            saved = plans[question["qid"]]
            question = {**question, "plan": saved["plan"] or None}
            if not saved["plan"]:
                question["plan_error"] = saved["error"] or "The shared planner returned no plan."
        raw, trace = run_question(question, *args, **kwargs)
        if plans is None:
            trace["planner_usage"] = raw["usage"]["plan"]
        else:
            trace["shared_planner_usage"] = saved["usage"]
        return raw, trace
    return infer


def _citation_text(row, evidence):
    regions = {region["region_id"]: region for region in evidence["regions"]}
    regions.update(
        (call["result"]["region_id"], call["result"])
        for call in row["tool_calls"]
        if call["tool"] == "crop_and_ask" and "region_id" in call["result"]
    )
    cited = [regions[rid] for rid in row["cited_regions"] if rid in regions]
    return cited, len(cited) == len(row["cited_regions"]) and bool(cited)


def comparison(cohort: Cohort, b3: dict, trace_sets: dict) -> tuple[str, list[dict]]:
    """Return a per-cohort report and an evidence-review CSV body for the completed arms."""
    records = {"B1": cohort.baseline}
    for arm, rows in b3.items():
        if [row["qid"] for row in rows] != cohort.ids:
            raise ValueError(f"Mismatched paired rows for {cohort.name}, {arm}.")
        run_rows = {row["qid"]: row for row in rows}
        for qid, row in run_rows.items():
            gold = cohort.baseline[qid]
            if (row["question"], row["gold"]) != (gold["question"], gold["gold"]):
                raise ValueError(f"Question or gold differs across arms for {qid}.")
        records[arm] = run_rows

    group_names = sorted({label["answer_source"] for label in cohort.labels.values()})
    lines = [
        f"# {cohort.name.replace('_', ' ').title()}",
        "",
        "| Answer source | Questions | B1 ANLS | B3 baseline ANLS | B3 with verify ANLS |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for group in ("Overall", *group_names):
        ids = cohort.ids if group == "Overall" else [
            qid for qid in cohort.ids if cohort.labels[qid]["answer_source"] == group
        ]
        scores = [f"{fmean(records[a][qid]['anls'] for qid in ids):.2%}" if a in records else "Pending" for a in ARMS]
        lines.append(f"| {group} | {len(ids)} | " + " | ".join(scores) + " |")

    lines.extend(["", "| Comparison | Delta (pp) | Wins | Ties | Losses |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for challenger, reference in ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[2], ARMS[1])):
        if challenger not in records or reference not in records:
            continue
        deltas = [records[challenger][qid]["anls"] - records[reference][qid]["anls"] for qid in cohort.ids]
        wins = sum(delta > 1e-12 for delta in deltas)
        losses = sum(delta < -1e-12 for delta in deltas)
        lines.append(f"| {challenger} vs. {reference} | {100*fmean(deltas):+.2f} | {wins} | "
                     f"{len(deltas)-wins-losses} | {losses} |")

    details = []
    lines.extend(["", "| Arm | Errors | Abstentions | Crop calls | Mean latency (s) | API USD | Shared planner USD |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for arm, data in records.items():
        traces = trace_sets.get(arm, {})
        planner_cost = sum(trace.get("shared_planner_usage", {}).get("cost_usd", 0) for trace in traces.values())
        errors = sum(row["error"] is not None for row in data.values())
        abstentions = sum(row["abstained"] for row in data.values())
        crops = sum(call["tool"] == "crop_and_ask" for row in data.values() for call in row["tool_calls"])
        latency = fmean(row["latency_s"] for row in data.values())
        cost = sum(row["cost_usd"] for row in data.values())
        lines.append(f"| {arm} | {errors} | {abstentions} | {crops} | {latency:.2f} | {cost:.5f} | {planner_cost:.5f} |")
        for qid in cohort.ids:
            row, label = data[qid], cohort.labels[qid]
            trace = traces.get(qid, {})
            cited, valid = _citation_text(row, cohort.evidence[label["image_id"]])
            verdict = trace.get("verification", {})
            details.append({
                "cohort": cohort.name, "arm": arm, "qid": qid, "config_hash": row["config_hash"],
                "answer_source": label["answer_source"], "image_id": label["image_id"],
                "source_image": cohort.evidence[label["image_id"]]["source"]["path"],
                "question": row["question"], "gold": row["gold"][0], "prediction": row["pred"],
                "anls": row["anls"], "abstained": row["abstained"], "error": row["error"],
                "tokens_in": row["tokens_in"], "tokens_out": row["tokens_out"], "latency_s": row["latency_s"],
                "cost_usd": row["cost_usd"], "shared_planner_cost_usd": trace.get("shared_planner_usage", {}).get("cost_usd", 0),
                "shared_planner_latency_s": trace.get("shared_planner_usage", {}).get("latency_s", 0),
                "verifier_status": verdict.get("status", ""), "verifier_reason": verdict.get("reason", ""),
                "citations_resolve": valid if arm != "B1" else "",
                "cited_evidence": json.dumps(cited, ensure_ascii=False),
                "tool_calls": json.dumps(row["tool_calls"], ensure_ascii=False),
                "support_review": "", "support_note": "",
            })
    lines.extend(["", "Review the cited evidence and the source images in the CSV to assess support. "
                  "Resolvable citations and the verifier's verdict are recorded separately from human evidence review.",
                  "",
                  "Verification API totals exclude planning reused from B3 baseline. "
                  "The shared planner column shows that cost separately. B1 uses saved results."])
    return "\n".join(lines) + "\n", details
