"""E-05 replay with cited regions masked in evidence and in any later visual crop."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from src.agent.llm import Budget, BudgetExceeded, OpenRouterClient, load_env
from src.agent.reason_run import run_question
from src.eval.course_evaluation import SEED, _aligned, _csv, check_cache, cited_regions, course_inputs, normalized
from src.eval.direct_answer import _load_image
from src.eval.reasoned_answer import result_from_reasoning
from src.eval.run_config import ROOT, RunConfig, load_run
from src.eval.run_output import RunOutput, open_checkpoint
from src.ids import dataset_image_id
from src.tools.crop_and_ask import qwen_crop_generator


def _overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def redact(evidence, mask_boxes):
    """Clear the summary and suppress region text wherever a cited box is hidden."""
    return {**evidence, "summary": "", "regions": [
        region for region in evidence["regions"]
        if not any(_overlap(region["bbox"], box) for box in mask_boxes)
    ]}


def _select(rows, questions, evidence):
    eligible = {}
    for row in rows:
        qid = row["qid"]
        question = questions[qid]
        image_id = dataset_image_id(question.filename)
        plan = row["plan"]
        if row["abstained"] or not row["pred"].strip() or not plan or not plan["answerable"]:
            continue
        if plan["images_needed"] != [image_id]:
            raise ValueError(f"Unexpected source image in plan for {qid}.")
        regions = cited_regions(row, evidence[image_id])
        if not regions or len(regions) != len(row["cited_regions"]):
            continue
        boxes = sorted({tuple(region["bbox"]) for region in regions})
        width, height = evidence[image_id]["width"], evidence[image_id]["height"]
        if any(not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height) for x0, y0, x1, y1 in boxes):
            raise ValueError(f"Out-of-bounds cited crop for {qid}.")
        eligible[qid] = {
            "qid": qid, "image_id": image_id, "plan": plan, "boxes": boxes,
            "cited_regions": row["cited_regions"], "original_prediction": row["pred"],
        }
    if len(eligible) < 50:
        raise ValueError(f"E-05 requires 50 answered cases with resolvable citations. Found {len(eligible)}.")
    return [eligible[qid] for qid in random.Random(SEED).sample(sorted(eligible), 50)]


def _config(original, selected):
    manifest = {"source_run": original.config_hash, "seed": SEED, "policy": "mask_cited_pixels_v1", "cases": selected}
    content = json.dumps(manifest, ensure_ascii=False, sort_keys=True) + "\n"
    digest = sha256(content.encode("utf-8")).hexdigest()[:8]
    run = RunConfig({**original.settings, "exp_id": "E-05"}, [row["qid"] for row in selected],
                    original.prompt_texts, digest)
    return run, content


def mask_question(case, question, evidence, client, run, generate, image_dir):
    from PIL import ImageDraw

    photo_id = case["image_id"]
    source = evidence[photo_id]
    record = redact(source, case["boxes"])
    config = run.settings
    prompts = config["prompts"]
    with TemporaryDirectory(prefix="vietvisionqa-masked-") as stage:
        folder = Path(stage)
        with _load_image(source["source"]["path"], question.filename, image_dir) as image:
            if image.size != (source["width"], source["height"]):
                raise ValueError(f"Image dimensions differ from the saved evidence for {question.qid}.")
            canvas = ImageDraw.Draw(image)
            for x0, y0, x1, y1 in case["boxes"]:
                canvas.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(127, 127, 127))
            image.save(folder / question.filename, format="PNG")
        raw, trace = run_question(
            {"qid": question.qid, "question": question.text, "gold": [question.answer],
             "image_ids": [photo_id], "plan": case["plan"]},
            client, prompts["reason"], config["evidence"], crop_generate=generate, crop_image_dir=folder,
            plan_prompt=prompts["plan"], temperature=config["model"]["temperature"], max_rounds=config["max_rounds"],
            prompt_texts=run.prompt_texts, crop_recovery=config.get("crop_recovery", False),
            finalize=prompts.get("finalize"), finalize_max_tokens=config.get("finalize_max_tokens"),
            evidence_selection=config.get("evidence_selection"), verify=prompts.get("verify"),
            verify_max_tokens=config.get("verify_max_tokens", 4096), evidence_override={photo_id: record},
        )
    trace["mask"] = {"cited_regions": case["cited_regions"], "bboxes": case["boxes"]}
    return result_from_reasoning(raw, run), trace


def _report(selected, masked, folder):
    details = []
    for case, row in zip(selected, masked):
        assert case["qid"] == row["qid"]
        usable = bool(row["pred"].strip())
        different = (row["abstained"] or normalized(case["original_prediction"]) != normalized(row["pred"])) if usable else None
        details.append({"qid": row["qid"], "original": case["original_prediction"], "masked": row["pred"],
                        "flipped": different, "abstained": row["abstained"], "error": row["error"],
                        "masked_boxes": json.dumps(case["boxes"]), "cost_usd": row["cost_usd"], "latency_s": row["latency_s"]})
    _csv(folder / "masking_comparison.csv", details)
    flips = sum(item["flipped"] is True for item in details)
    evaluable = sum(item["flipped"] is not None for item in details)
    rate = f"{flips/evaluable:.2%}" if evaluable else "n/a"
    summary = (
        f"# T-032 E-05 evidence masking\n\n**{rate}** ({flips}/{evaluable} evaluable flips, 50 selected). "
        f"{50-evaluable} empty runs were excluded, and {sum(row['abstained'] for row in masked)} abstained.\n\n"
        "Compare normalized output with its saved E-03 answer. The replay uses the original plan, removes "
        "cached regions overlapping cited boxes, clears the summary to prevent leakage, and masks the "
        "corresponding original-image pixels before any new crop. The treatment includes summary removal.\n"
    )
    (folder / "masking_summary.md").write_text(summary, encoding="utf-8")
    print(summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b3-config", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--budget", type=float)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--crop-model-dir", type=Path)
    parser.add_argument("--crop-image-dir", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--check-results", action="store_true")
    args = parser.parse_args(argv)
    if args.gpu < 0 or (args.limit is not None and args.limit < 1):
        parser.error("GPU must be non-negative and limit must be positive.")
    original = load_run(args.b3_config)
    if (original.settings["exp_id"], original.settings["system"], original.settings["evidence"]) != ("E-03", "B3", "perc_v1"):
        parser.error("Select a completed course_300 E-03 B3 configuration using perc_v1.")
    rows = RunOutput(original, args.results_dir).read_complete()
    if rows is None or len(rows) != 300:
        parser.error("E-05 requires the completed 300-question E-03 result and trace files.")
    questions, sources, b1 = course_inputs()
    _aligned(b1, rows)
    evidence = check_cache(sources)
    selected = _select(rows, questions, evidence)
    by_id = {case["qid"]: case for case in selected}
    config, selection = _config(original, selected)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.report_dir / f"{config.config_hash}-masking-selection.json"
    manifest.write_text(selection, encoding="utf-8")
    output = RunOutput(config, args.results_dir)
    completed = output.read_complete()
    if completed is not None:
        _report(selected, completed, args.report_dir)
        return 0
    if args.check_results:
        print(f"No complete E-05 result pair at {output.output}.")
        return 1
    if args.budget is None or not isfinite(args.budget) or args.budget <= 0:
        parser.error("Set a positive finite USD budget for this invocation.")
    with closing(open_checkpoint(output.checkpoint)) as database:
        pending = output.pending(database)[:args.limit]
        if pending:
            generate = qwen_crop_generator(model_dir=args.crop_model_dir, gpu=args.gpu,
                                           revision=config.settings["crop_model_revision"],
                                           load_on_cpu=config.settings.get("crop_recovery", False))
            model = config.settings["model"]
            budget = Budget(args.budget)
            with closing(OpenRouterClient(load_env(), model=model["id"], temperature=model["temperature"],
                                          max_tokens=model["max_tokens"], budget=budget)) as client:
                try:
                    for qid in pending:
                        row, trace = mask_question(by_id[qid], questions[qid], evidence, client, config,
                                                   generate, args.crop_image_dir)
                        output.save(database, row, trace)
                        print(f"Saved masked {qid}. Spend this invocation: {budget.spent:.5f} USD.", flush=True)
                except BudgetExceeded as error:
                    print(error)
                    return 1
        remaining = output.pending(database)
        if remaining:
            print(f"Saved {50-len(remaining)}/50. Rerun to continue.")
            return 0
        completed = output.publish(database)
    _report(selected, completed, args.report_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
