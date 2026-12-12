"""Prepare and report the required M2 evaluation runs."""

import argparse
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path, PurePosixPath
import random
import re
from statistics import fmean
from urllib.parse import unquote, urlsplit

import yaml

from src.agent.verification import _data_values
from src.eval.paired_validation import _image_urls, B1_RUN
from src.eval.questions import Question
from src.eval.run_config import ROOT, load_run
from src.eval.run_output import RunOutput, read_jsonl
from src.ids import ABSTAIN, dataset_image_id
from src.nlp.numbers import extract_numbers, iter_numbers
from src.nlp.text import nfc
from src.perception.evidence import read_cached_evidence
from src.tools.calculate import parse_expression


B1_CONFIG = ROOT / "configs/direct_answer.yaml"
B2_CONFIG = ROOT / "configs/single_pass.yaml"
B3_TEMPLATE = "configs/paired_validation.yaml"
D6_MANIFEST = "data/splits/unanswerable_20.txt"
D6_QUESTIONS = "data/splits/unanswerable_20.json"
SEED = 42


def course_inputs(root=ROOT):
    """Recover the exact D1 questions and image references from the validated B1 pair."""
    run = load_run(root / "configs/direct_answer.yaml", root=root)
    result = RunOutput(run, root / "results")
    rows = result.read_complete()
    if run.config_hash != B1_RUN or rows is None or len(rows) != 300:
        raise ValueError("The saved B1 benchmark result pair is required.")
    dataset = run.settings["dataset"]
    prefix = f"https://huggingface.co/datasets/{dataset['id']}/resolve/{dataset['revision']}/images/"
    questions, sources = {}, {}
    for row, trace in zip(rows, read_jsonl(result.traces)):
        urls = _image_urls(trace)
        if len(urls) != 1 or not urls[0].startswith(prefix) or len(row["gold"]) != 1:
            raise ValueError(f"Unexpected B1 question or image source for {row['qid']}.")
        filename = unquote(PurePosixPath(urlsplit(urls[0]).path).name)
        image_id = dataset_image_id(filename)
        if sources.setdefault(image_id, urls[0]) != urls[0]:
            raise ValueError(f"Conflicting source URLs for {image_id}.")
        questions[row["qid"]] = Question(row["qid"], filename, row["question"], row["gold"][0])
    return questions, sources, rows


def check_cache(sources, root=ROOT):
    evidence = {}
    for image_id, url in sources.items():
        path = root / "cache" / "evidence" / "perc_v1" / f"{image_id}.json"
        record = read_cached_evidence(path, image_id, url)
        if record is None:
            raise ValueError(f"Missing or invalid perc_v1 evidence for {image_id}.")
        evidence[image_id] = record
    return evidence


def write_configs(directory, variant=None, *, root=ROOT):
    """Prepare B1 D6 and the chosen T-029 variant for E-03 and B3 D6."""
    directory.mkdir(parents=True, exist_ok=True)
    d6 = {"questions": D6_MANIFEST, "count": 20, "question_file": D6_QUESTIONS}
    b1_d6 = yaml.safe_load((root / "configs/direct_answer.yaml").read_text(encoding="utf-8"))
    b1_d6["dataset"].update(d6)
    b1_d6["exp_id"] = "E-06"
    configurations = {"B1_D6": b1_d6}
    if variant is not None:
        if variant not in ("baseline", "verification"):
            raise ValueError("Select baseline or verification from the T-029 comparison.")
        b3 = yaml.safe_load((root / B3_TEMPLATE).read_text(encoding="utf-8"))
        b3["dataset"].update({"questions": "data/splits/course_300.txt", "count": 300})
        if variant == "verification":
            b3["prompts"]["verify"] = "verify_v1"
            b3["verify_max_tokens"] = 8192
        configurations["B3"] = b3
        configurations["B3_D6"] = {**b3, "exp_id": "E-06", "dataset": {**b3["dataset"], **d6}}

    paths = {"B2": root / "configs/single_pass.yaml"}
    for name, settings in configurations.items():
        filename = name.lower().replace("_", "-") + (f"-{variant}" if name.startswith("B3") else "")
        path = directory / f"{filename}.yaml"
        path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        paths[name] = path
    return paths


def cited_regions(row, evidence):
    regions = {item["region_id"]: item for item in evidence["regions"]}
    regions.update(
        (call["result"]["region_id"], call["result"]) for call in row["tool_calls"]
        if call["tool"] == "crop_and_ask" and "region_id" in call["result"]
    )
    return [regions[rid] for rid in row["cited_regions"] if rid in regions]


def normalized(text):
    text = nfc(text).casefold()
    spans = list(iter_numbers(text, scale=True))
    for value, start, end in reversed(spans):
        text = text[:start] + f" <{value:.15g}> " + text[end:]
    return " ".join(re.findall(r"<[^>]+>|\w+|[%°‰$₫]", text))


def _embedded(needle, haystack):
    return bool(needle and f" {needle} " in f" {haystack} ")


def evidence_support(row, evidence):
    """SPEC E-04 textual support for an answered question."""
    if not row["pred"].strip() or row["abstained"]:
        return None, "No answer."
    cited = cited_regions(row, evidence)
    if not cited or len(cited) != len(row["cited_regions"]):
        return False, "Missing or unresolved citation."
    chunks = [item["text"] for item in cited]
    calculations = [call for call in row["tool_calls"]
                    if call["tool"] == "calculate" and "value" in call["result"]]
    if calculations:
        operations = set(row["plan"].get("operations", []))
        values = {value for text in chunks for scale in (False, True) for value in extract_numbers(text, scale=scale)}
        intermediate = set()
        missing = set()
        for calc in calculations:
            args = calc["args"]
            numeric = set(_data_values(parse_expression(args["expression"]).body, operations))
            operands = args.get("operands", [])
            if operands:
                missing.update(item["value"] for item in operands
                               if item["region_id"] not in row["cited_regions"] or item["value"] not in values)
            missing.update(numeric - values - intermediate)
            intermediate.add(calc["result"]["value"])
        return (False, f"Calculated inputs missing from citations: {sorted(missing)}.") if missing else (
            True, "All data operands appear in the cited text."
        )

    passages = [normalized(item) for item in chunks]
    answer = normalized(row["pred"])
    if _embedded(answer, " ".join(passages)):
        return True, "Answer appears in the cited text."
    if row["plan"].get("answer_type") == "list":
        items = [normalized(item) for item in re.split(r",\s+|\s*;\s*", row["pred"])]
        if items and all(any(_embedded(item, region) for region in passages) for item in items):
            return True, "Each answer item appears in cited text."
    return False, "A required span is missing from cited text."


def _csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_complete(config, results_dir, root=ROOT):
    output = RunOutput(load_run(config, root=root), results_dir)
    rows = output.read_complete()
    if rows is None:
        raise FileNotFoundError(f"Complete result and trace files required for {output.run.config_hash}.")
    return rows, read_jsonl(output.traces)


def _aligned(reference, other):
    key = lambda row: (row["qid"], row["question"], row["gold"])
    if [key(row) for row in reference] != [key(row) for row in other]:
        raise ValueError("Question order, wording, or accepted answers differ across systems.")


def type_report(b1, b2, b3, folder):
    _aligned(b1, b2)
    _aligned(b1, b3)
    categories = {row["qid"]: row["plan"].get("type", "unclassified") for row in b3}
    write_ids = set(random.Random(SEED).sample(sorted(categories), 50))
    reviews = [{"qid": row["qid"], "question": row["question"], "plan_type": categories[row["qid"]], "reviewed_type": ""}
               for row in b3 if row["qid"] in write_ids]
    review_path = folder / "question_type_review_50.csv"
    if not review_path.exists():
        _csv(review_path, reviews)
    lines = ["# T-036 ANLS by question type", "",
             "| Shared question type | Questions | B1 | B2 | B3 |", "| --- | ---: | ---: | ---: | ---: |"]
    for group in ("Overall", *sorted(set(categories.values()))):
        indexes = [i for i, row in enumerate(b3) if group == "Overall" or categories[row["qid"]] == group]
        values = [f"{fmean(rows[i]['anls'] for i in indexes):.2%}" for rows in (b1, b2, b3)]
        lines.append(f"| {group} | {len(indexes)} | " + " | ".join(values) + " |")
    with review_path.open(encoding="utf-8-sig", newline="") as stream:
        checked = [row for row in csv.DictReader(stream) if row["reviewed_type"].strip()]
    summary = (
        f"Manual plan-type audit completed for {len(checked)}/50 questions."
        if not checked else
        f"Manual plan-type audit: {sum(row['reviewed_type'].strip() == row['plan_type'] for row in checked)}/{len(checked)} agree."
    )
    lines.extend(["", "All systems use the same B3 plan type for each question. Missing plans are unclassified.",
                  summary, ""])
    (folder / "question_type_breakdown.md").write_text("\n".join(lines), encoding="utf-8")


def abstention_report(b1, b3, folder):
    _aligned(b1, b3)
    if len(b1) != 20 or any(row["exp_id"] != "E-06" or row["gold"] != [ABSTAIN] for row in b1 + b3):
        raise ValueError("Expected separate E-06 rows for the 20 D6 questions.")
    lines = [
        "# T-033 D6 abstention", "",
        "| System | Abstained | Questions | Abstention rate | Errors | Planner answerable false |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, rows in (("B1", b1), ("B3", b3)):
        total = len(rows)
        abstained = sum(row["abstained"] for row in rows)
        errors = sum(row["error"] is not None for row in rows)
        planner = "n/a" if arm == "B1" else str(sum(row["plan"].get("answerable") is False for row in rows))
        lines.append(f"| {arm} | {abstained} | {total} | {abstained / total:.2%} | {errors} | {planner} |")
    (folder / "unanswerable_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def error_review(b3, traces, evidence, questions, folder):
    eligible = sorted(row["qid"] for row in b3 if row["anls"] < 1)
    chosen = random.Random(SEED).sample(eligible, min(20, len(eligible)))
    rows = {row["qid"]: row for row in b3}
    traces = {row["qid"]: row for row in traces}
    details, panels = [], []
    for qid in chosen:
        row = rows[qid]
        image = dataset_image_id(questions[qid].filename)
        record = evidence[image]
        cited = cited_regions(row, record)
        labels = []
        for item in cited:
            x0, y0, x1, y1 = item["bbox"]
            labels.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" '
                          'fill="none" stroke="#ff4f3e" stroke-width="3" vector-effect="non-scaling-stroke"/>')
        details.append({
            "qid": qid, "image_id": image, "source_image": record["source"]["path"], "question": row["question"],
            "gold": row["gold"][0], "prediction": row["pred"], "anls": row["anls"], "error": row["error"],
            "cited_evidence": json.dumps(cited, ensure_ascii=False), "category": "", "failure_stage": "", "notes": "",
        })
        spoken = escape(json.dumps({"cited_evidence": cited, "tools": row["tool_calls"],
                                   "verification": traces[qid].get("verification", {})}, ensure_ascii=False, indent=2))
        panels.append(
            f'<article id="{escape(qid)}"><h2>{escape(qid)} · ANLS {row["anls"]:.3f}</h2>'
            f'<p>{escape(row["question"])}</p><p><strong>Gold</strong> {escape(row["gold"][0])}<br>'
            f'<strong>Prediction</strong> {escape(row["pred"])}</p>'
            '<div class="image">'
            f'<img loading="lazy" alt="Source infographic" src="{escape(record["source"]["path"], quote=True)}">'
            f'<svg viewBox="0 0 {record["width"]} {record["height"]}">{"".join(labels)}</svg></div>'
            f'<details><summary>Evidence, tools and verification</summary><pre>{spoken}</pre></details></article>'
        )
    csv_path = folder / "error_review_20.csv"
    if not csv_path.exists():
        _csv(csv_path, details)
    annotations = {}
    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            annotations = {row["qid"]: row for row in csv.DictReader(stream)}
        if set(annotations) != set(chosen):
            raise ValueError("Error-review CSV IDs differ from this sample. Use a fresh report directory.")
    groups = Counter(row["category"].casefold().strip() for row in annotations.values() if row["category"].strip())
    summary = [
        "# T-037 B3 failure review", "",
        f"Sampled {len(chosen)} of {len(eligible)} B3 questions with ANLS below 1 using seed {SEED}.",
        f"Reviewed {sum(groups.values())}/{len(chosen)}. Label `perception`, `reasoning`, `both`, or `unclear`.",
        "", "| Category | Reviewed cases |", "| --- | ---: |",
        *[f"| {escape(category)} | {count} |" for category, count in sorted(groups.items())], "",
        "Perception covers missing or misread image evidence. Reasoning covers selecting or using available "
        "evidence incorrectly. Record crop, formatting, and runtime details in the failure-stage and notes fields.",
        "", "[Review page](error_review.html) · [Review CSV](error_review_20.csv)", "",
    ]
    (folder / "error_analysis.md").write_text("\n".join(summary), encoding="utf-8")
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>B3 error review</title>'
        '<style>body{font:16px system-ui;margin:2rem auto;max-width:960px;padding:0 1rem}'
        'article{border-block-start:1px solid #ccd5dc;margin-top:2rem}.image{position:relative;max-width:700px}'
        'img{display:block;width:100%}svg{position:absolute;inset:0;width:100%;height:100%}'
        'pre{white-space:pre-wrap;overflow-wrap:anywhere}details{margin:1rem 0}</style>'
        '<h1>B3 error review</h1><p>Check the original image, then label the failure in the CSV. '
        'Use three reviewed examples to illustrate the report.</p>' + "".join(panels) + '</html>'
    )
    (folder / "error_review.html").write_text(page, encoding="utf-8")


def _illustrate(ids, rows, evidence, questions, folder):
    from PIL import ImageDraw

    from src.eval.direct_answer import _load_image

    with (folder / "error_review_20.csv").open(encoding="utf-8-sig", newline="") as stream:
        selected = {row["qid"] for row in csv.DictReader(stream)}
    if len(set(ids)) != 3 or not set(ids) <= selected:
        raise ValueError("Choose three distinct IDs from the 20-question error review.")
    by_id = {row["qid"]: row for row in rows}
    figure_dir = folder / "figures"
    figure_dir.mkdir(exist_ok=True)
    for qid in ids:
        question = questions[qid]
        record = evidence[dataset_image_id(question.filename)]
        with _load_image(record["source"]["path"], question.filename, None) as image:
            if image.size != (record["width"], record["height"]):
                raise ValueError(f"Source dimensions differ for {qid}.")
            draw = ImageDraw.Draw(image)
            for item in cited_regions(by_id[qid], record):
                draw.rectangle(item["bbox"], outline="#e82f22", width=max(3, min(image.size) // 180))
            image.save(figure_dir / f"{qid}.png")


def course_reports(b3_config, results_dir, folder, *, root=ROOT, figure_ids=None):
    questions, sources, b1 = course_inputs(root)
    b2, _ = _load_complete(root / "configs/single_pass.yaml", results_dir, root)
    b3, traces = _load_complete(b3_config, results_dir, root)
    if len(b3) != 300 or any(row["exp_id"] != "E-03" for row in b3):
        raise ValueError("Expected complete course_300 E-03 results.")
    evidence = check_cache(sources, root)
    folder.mkdir(parents=True, exist_ok=True)
    type_report(b1, b2, b3, folder)
    details = []
    for row in b3:
        image_id = dataset_image_id(questions[row["qid"]].filename)
        supported, reason = evidence_support(row, evidence[image_id])
        details.append({"qid": row["qid"], "supported": supported, "reason": reason,
                        "cited_regions": ", ".join(row["cited_regions"]), "prediction": row["pred"]})
    _csv(folder / "evidence_support.csv", details)
    grades = Counter(row["supported"] for row in details)
    denominator = grades[True] + grades[False]
    rate = f"{grades[True] / denominator:.2%}" if denominator else "n/a"
    (folder / "evidence_support.md").write_text(
        f"# T-031 E-04 textual evidence support\n\n**{rate}** ({grades[True]}/{denominator} answered). "
        f"{grades[None]} abstentions or empty predictions were excluded.\n\n"
        "Support requires answer text or all calculation operands in the cited region text. "
        "This metric measures textual support. ANLS measures benchmark agreement.\n", encoding="utf-8",
    )
    error_review(b3, traces, evidence, questions, folder)
    if figure_ids:
        _illustrate(figure_ids, b3, evidence, questions, folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--b3-variant", choices=("baseline", "verification"))
    prepare.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("report")
    report.add_argument("--b3-config", type=Path, required=True)
    report.add_argument("--results-dir", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--figure-qids", nargs=3, help="Export three reviewed failures as bbox PNGs.")
    d6 = commands.add_parser("d6-report")
    d6.add_argument("--b1-d6-config", type=Path, required=True)
    d6.add_argument("--b3-d6-config", type=Path, required=True)
    d6.add_argument("--results-dir", type=Path, required=True)
    d6.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "prepare":
        for key, path in write_configs(args.output, args.b3_variant).items():
            run = load_run(path)
            print(f"{key} {run.config_hash}: {path}")
    elif args.action == "report":
        course_reports(args.b3_config, args.results_dir, args.output, figure_ids=args.figure_qids)
    else:
        b1, _ = _load_complete(args.b1_d6_config, args.results_dir)
        b3, _ = _load_complete(args.b3_d6_config, args.results_dir)
        args.output.mkdir(parents=True, exist_ok=True)
        abstention_report(b1, b3, args.output)


if __name__ == "__main__":
    main()
