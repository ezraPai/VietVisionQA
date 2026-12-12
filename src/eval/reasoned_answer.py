"""Run configured E-03 B3 evaluation and publish SPEC 3.5 JSONL outputs."""

import argparse
from contextlib import closing
from math import isfinite
from pathlib import Path
import re
import sys

from src.agent.llm import Budget, BudgetExceeded, OpenRouterClient, load_env
from src.agent.planner import PLAN_VALIDATOR
from src.agent.reason_run import run_question
from src.agent.reasoner import INPUT_VALIDATORS, load_evidence
from src.eval.metrics import anls
from src.eval.parallel import EvaluationBlocked, evaluate, serial_generator
from src.eval.questions import load_questions
from src.eval.run_config import ROOT, RunConfig, load_run
from src.eval.run_output import RunOutput, is_unanswered_error, open_checkpoint, print_scores
from src.ids import ABSTAIN, dataset_image_id
from src.tools.crop_and_ask import CROP_PROMPT_VERSION, qwen_crop_generator


DEFAULT_CONFIG = ROOT / "configs/reasoned_answer.yaml"
# Planner, reasoner, and answer fallback preserve the HTTP status in their error messages.
BLOCKING_HTTP = re.compile(
    r"^(?:plan failed: |[^:\n]+ failed: )?HTTP (?:None|401|402|403|404|408|429|5[0-9]{2}):"
)


def result_from_reasoning(raw: dict, run: RunConfig) -> dict:
    """Map the reasoner record to the frozen evaluation schema."""
    prediction_key = "pred" if run.settings.get("answer_formatter") == "t020" else "pred_raw"
    prediction = raw[prediction_key] or ""
    usage = raw["usage"]["total"]
    tool_calls = []
    unknown = []
    for call in raw["tool_calls"]:
        if call["tool"] in INPUT_VALIDATORS:
            tool_calls.append(call)
        else:
            unknown.append(call)
    error = raw["error"]
    if unknown:
        error = {"message": error or "The reasoner requested an unknown tool.", "unknown_tool_calls": unknown}
    return {
        "qid": raw["qid"],
        "exp_id": run.settings["exp_id"],
        "system": run.settings["system"],
        "config_hash": run.config_hash,
        "question": raw["question"],
        "gold": raw["gold"],
        "pred": prediction,
        "anls": anls(prediction, raw["gold"]),
        "plan": raw["plan"] or {},
        "cited_regions": raw["cited_regions"],
        "tool_calls": tool_calls,
        "n_rounds": raw["n_rounds"],
        "abstained": prediction == ABSTAIN,
        "latency_s": raw["latency_s"],
        "tokens_in": usage["tokens_in"],
        "tokens_out": usage["tokens_out"],
        "cost_usd": usage["cost_usd"],
        "error": error,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--budget", type=float, help="OpenRouter spend cap in USD for this invocation.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent questions. GPU crops stay serial.")
    parser.add_argument("--limit", type=int, help="Process at most this many pending questions.")
    parser.add_argument("--crop-model-dir", type=Path, help="Local checkpoint for the configured Qwen revision.")
    parser.add_argument("--crop-image-dir", type=Path, help="Read crop source JPEGs from this folder.")
    parser.add_argument("--crop-gpu", type=int, default=0)
    parser.add_argument("--retry-failed-run", action="store_true",
                        help="Archive a run with only blank, zero-usage errors before retrying.")
    parser.add_argument("--check-results", action="store_true", help="Verify saved results and traces offline.")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if args.crop_gpu < 0:
        parser.error("--crop-gpu must be non-negative.")

    run = load_run(args.config)
    config = run.settings
    if config["system"] != "B3":
        parser.error("Use a B3 config for the reasoned-answer runner.")
    for plan in run.fixed_plans.values():
        PLAN_VALIDATOR.validate(plan)
    output = RunOutput(run, args.results_dir)
    total = len(run.question_ids)
    print(f"{output.exp_id} {run.config_hash}: {total} question IDs.", flush=True)
    if args.retry_failed_run and args.check_results:
        parser.error("--retry-failed-run requires a live run.")
    completed = output.read_complete()
    if completed is not None and not args.retry_failed_run:
        print_scores(completed, output.output)
        return 0
    if args.check_results:
        print(f"No complete result pair at {output.output}.", file=sys.stderr)
        return 1
    if args.budget is None or not isfinite(args.budget) or args.budget <= 0:
        parser.error("--budget must be a finite positive amount for a live run.")

    prompts = config["prompts"]
    model = config["model"]
    crop_recovery = config.get("crop_recovery", False)
    if type(crop_recovery) is not bool:
        parser.error("crop_recovery must be true or false.")
    finalize = prompts.get("finalize")
    finalize_tokens = config.get("finalize_max_tokens")
    if finalize is not None and (type(finalize_tokens) is not int or finalize_tokens < 1):
        parser.error("finalize_max_tokens must be a positive integer when prompts.finalize is set.")
    if finalize is None and finalize_tokens is not None:
        parser.error("finalize_max_tokens needs prompts.finalize.")
    selection = config.get("evidence_selection")
    if selection not in (None, "targets_v1"):
        parser.error("evidence_selection must be omitted or targets_v1.")
    verify = prompts.get("verify")
    verify_tokens = config.get("verify_max_tokens", 4096)
    if verify is not None and (type(verify_tokens) is not int or verify_tokens < 1):
        parser.error("verify_max_tokens must be a positive integer when prompts.verify is set.")
    if verify is None and "verify_max_tokens" in config:
        parser.error("verify_max_tokens needs prompts.verify.")
    rounds = config["max_rounds"]
    if prompts.get("crop") != CROP_PROMPT_VERSION:
        parser.error(f"The current crop tool uses {CROP_PROMPT_VERSION}.")
    if type(rounds) is not int or not 0 <= rounds <= 3:
        parser.error("max_rounds must be an integer from 0 to 3.")
    if args.crop_model_dir is not None and not (args.crop_model_dir / "config.json").is_file():
        parser.error("--crop-model-dir must point to the checkpoint folder containing config.json.")
    if args.crop_image_dir is not None and not args.crop_image_dir.is_dir():
        parser.error("--crop-image-dir must be an existing directory.")

    if args.retry_failed_run and output.archive_failed_run() is None and completed is not None:
        print_scores(completed, output.output)
        return 0

    with closing(open_checkpoint(output.checkpoint)) as database:
        pending = output.pending(database)
        attempted = pending[:args.limit]
        if attempted:
            selected = load_questions(config["dataset"], attempted)
            questions = [
                {"qid": row.qid, "question": row.text, "gold": [row.answer],
                 "image_ids": [dataset_image_id(row.filename)]}
                for row in (selected[qid] for qid in attempted)
            ]
            for question in questions:
                fixed = run.fixed_plans.get(question["qid"])
                if fixed is not None:
                    if not set(fixed["images_needed"]) <= set(question["image_ids"]):
                        raise ValueError(f"Fixed plan points to the wrong image for {question['qid']}.")
                    question["plan"] = fixed
            evidence_ids = list(dict.fromkeys(image for question in questions for image in question["image_ids"]))
            load_evidence(evidence_ids, config["evidence"])
            crop_generate = qwen_crop_generator(
                model_dir=args.crop_model_dir, gpu=args.crop_gpu, revision=config["crop_model_revision"],
                load_on_cpu=crop_recovery,
            )
            if args.workers > 1:
                crop_generate = serial_generator(crop_generate)
            budget = Budget(args.budget)
            with closing(OpenRouterClient(
                load_env(), model=model["id"], temperature=model["temperature"],
                max_tokens=model["max_tokens"], budget=budget,
            )) as client:
                def infer(question):
                    raw, trace = run_question(
                        question, client, prompts["reason"], config["evidence"],
                        crop_generate=crop_generate, crop_image_dir=args.crop_image_dir,
                        plan_prompt=prompts["plan"], temperature=model["temperature"],
                        max_rounds=rounds, prompt_texts=run.prompt_texts, crop_recovery=crop_recovery,
                        finalize=finalize, finalize_max_tokens=finalize_tokens,
                        evidence_selection=selection, verify=verify, verify_max_tokens=verify_tokens,
                    )

                    row = result_from_reasoning(raw, run)
                    error = raw["error"]
                    if is_unanswered_error(row) or (isinstance(error, str) and BLOCKING_HTTP.match(error)):
                        raise EvaluationBlocked(f"Question {row['qid']}: {row['error']}")
                    return row, trace

                try:
                    for row, trace in evaluate(questions, infer, args.workers, first_serial=True):
                        output.save(database, row, trace)
                        outcome = f"Error: {row['error']}. " if row["error"] is not None else ""
                        print(f"Saved {row['qid']}. {outcome}Spend this invocation: {budget.spent:.5f} USD.",
                              flush=True)
                except EvaluationBlocked as error:
                    print(f"Evaluation paused. {error}", file=sys.stderr, flush=True)
                    return 1
                except BudgetExceeded as error:
                    print(f"Budget stop: {error}", file=sys.stderr)
                    return 1

        remaining = output.pending(database)
        if remaining:
            print(f"Saved {total - len(remaining)}/{total}. Rerun to continue.", flush=True)
            return 0
        completed = output.publish(database)
    print_scores(completed, output.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
