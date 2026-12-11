"""Compare B3 and the saved B1 answers on the frozen 50-question gate."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

from src.eval.direct_answer import DEFAULT_CONFIG as BASELINE_CONFIG
from src.eval.run_config import ROOT, load_run
from src.eval.run_output import RunOutput


DEFAULT_GATE_CONFIG = ROOT / "configs/reasoned_answer_gate.yaml"
DEFAULT_LABELS = ROOT / "data/splits/gate_50_labels.json"


def _paired_table(ids: list[str], baseline: dict, candidate: dict | None, labels: dict) -> str:
    groups = defaultdict(list)
    for qid in ids:
        groups[labels[qid]["answer_source"]].append(qid)

    lines = [
        "| Answer source | Questions | B1 mean ANLS | B3 mean ANLS | Delta (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, group in [("Overall", ids), *sorted(groups.items())]:
        b1 = fmean(baseline[qid]["anls"] for qid in group)
        if candidate is None:
            b3_value, delta = "Pending", "—"
        else:
            b3 = fmean(candidate[qid]["anls"] for qid in group)
            b3_value = f"{b3:.2%}"
            delta = f"{(b3 - b1) * 100:+.2f}"
        lines.append(f"| {name} | {len(group)} | {b1:.2%} | {b3_value} | {delta} |")
    return "\n".join(lines)


def compare_runs(baseline_output: RunOutput, candidate_output: RunOutput, labels: dict,
                 *, baseline_only: bool = False) -> str:
    ids = candidate_output.run.question_ids
    if (
        baseline_output.system != "B1"
        or candidate_output.system != "B3"
        or len(ids) != 50
        or set(labels) != set(ids)
    ):
        raise ValueError("Expected a B1 run, a B3 gate of 50 question IDs, and matching answer-source labels.")

    base = baseline_output.read_complete()
    if base is None:
        raise FileNotFoundError(baseline_output.output)
    baseline = {row["qid"]: row for row in base if row["qid"] in labels}
    if baseline.keys() != labels.keys():
        raise ValueError("The B1 run must contain all 50 gate IDs.")
    lines = [
        "# T-021 B3 vs. B1 gate",
        "",
        f"B1 run: {baseline_output.run.config_hash}. B3 gate config: {candidate_output.run.config_hash}.",
        "",
    ]
    if baseline_only:
        lines.append(_paired_table(ids, baseline, None, labels))
        return "\n".join(lines) + "\n"

    records = candidate_output.read_complete()
    if records is None:
        raise FileNotFoundError(f"Complete B3 results missing at {candidate_output.output}.")
    candidate = {row["qid"]: row for row in records}
    for qid in ids:
        if (baseline[qid]["question"], baseline[qid]["gold"]) != (
            candidate[qid]["question"], candidate[qid]["gold"],
        ):
            raise ValueError(f"The paired question or gold answer differs for {qid}.")

    lines.extend([_paired_table(ids, baseline, candidate, labels), ""])
    for name, rows in (("B1", baseline), ("B3", candidate)):
        errors = sum(row["error"] is not None for row in rows.values())
        abstentions = sum(row["abstained"] for row in rows.values())
        lines.append(f"- {name} recorded {errors} errors and {abstentions} abstentions.")
    b1 = fmean(baseline[qid]["anls"] for qid in ids)
    b3 = fmean(candidate[qid]["anls"] for qid in ids)
    lines.append("")
    if b3 > b1:
        lines.append("Gate outcome: B3 beat B1 on this 50-question set.")
    else:
        lines.append("Gate outcome: B3 did not beat B1. Record the decision and focus the analysis on error sources.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_GATE_CONFIG)
    parser.add_argument("--baseline-results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results", help="Directory containing E-03.")
    parser.add_argument("--baseline-only", action="store_true", help="Print the paired B1 scores before running B3.")
    parser.add_argument("--output", type=Path, help="Write the comparison to this Markdown file.")
    args = parser.parse_args(argv)

    baseline = RunOutput(load_run(BASELINE_CONFIG), args.baseline_results_dir)
    candidate = RunOutput(load_run(args.config), args.results_dir)
    labels = json.loads(DEFAULT_LABELS.read_text(encoding="utf-8"))
    report = compare_runs(baseline, candidate, labels, baseline_only=args.baseline_only)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
