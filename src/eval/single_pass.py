"""Run E-02 B2 on the same cached perception as B3, in one text-model call."""

import argparse
from contextlib import closing
from math import isfinite
from pathlib import Path

from src.agent.llm import Budget, BudgetExceeded, OpenRouterClient, load_env, trace
from src.agent.reasoner import load_evidence, render_evidence
from src.eval.metrics import anls
from src.eval.parallel import evaluate
from src.eval.questions import load_questions
from src.eval.run_config import ROOT, load_run
from src.eval.run_output import RunOutput, open_checkpoint, print_scores
from src.ids import ABSTAIN, dataset_image_id


DEFAULT_CONFIG = ROOT / "configs/single_pass.yaml"


def answer(question, evidence, client, run):
    messages = [
        {"role": "system", "content": run.prompt_texts["answer"].strip() + "\n\n" + render_evidence(evidence, [])},
        {"role": "user", "content": question.text},
    ]
    reply = client.chat(messages)
    raw = reply.message.get("content") if reply.ok else None
    if reply.ok:
        messages.append({"role": "assistant", **reply.message})
    error = None
    if not reply.ok:
        error = f"HTTP {reply.http}: {reply.error}"
    elif reply.finish_reason == "length":
        error = "B2 reached its output token limit."
    elif not raw or not raw.strip():
        error = "B2 returned an empty answer."
    prediction = raw.strip() if raw else ""
    gold = [question.answer]
    row = {
        "qid": question.qid, "exp_id": "E-02", "system": "B2", "config_hash": run.config_hash,
        "question": question.text, "gold": gold, "pred": prediction, "anls": anls(prediction, gold),
        "plan": {}, "cited_regions": [], "tool_calls": [], "n_rounds": 1, "abstained": prediction == ABSTAIN,
        "latency_s": reply.latency_s, "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out,
        "cost_usd": reply.cost_usd, "error": error,
    }
    return row, {"qid": question.qid, "calls": [trace("answer", messages)]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--budget", type=float)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check-results", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Workers and limit must be positive.")
    run = load_run(args.config)
    config = run.settings
    if (config["exp_id"], config["system"]) != ("E-02", "B2"):
        parser.error("Use an E-02 B2 config.")
    output = RunOutput(run, args.results_dir)
    completed = output.read_complete()
    if completed is not None:
        print_scores(completed, output.output)
        return 0
    if args.check_results:
        print(f"No complete result pair at {output.output}.")
        return 1
    if args.budget is None or not isfinite(args.budget) or args.budget <= 0:
        parser.error("Set a positive finite USD budget for this invocation.")
    with closing(open_checkpoint(output.checkpoint)) as database:
        pending = output.pending(database)[:args.limit]
        if pending:
            questions = load_questions(config["dataset"], pending)
            photos = {qid: dataset_image_id(questions[qid].filename) for qid in pending}
            evidence = load_evidence(list(dict.fromkeys(photos.values())), config["evidence"])
            model = config["model"]
            budget = Budget(args.budget)
            with closing(OpenRouterClient(load_env(), model=model["id"], temperature=model["temperature"],
                                          max_tokens=model["max_tokens"], budget=budget)) as client:
                def infer(qid):
                    image = photos[qid]
                    return answer(questions[qid], {image: evidence[image]}, client, run)

                try:
                    for row, trace_row in evaluate(pending, infer, args.workers):
                        output.save(database, row, trace_row)
                        print(f"Saved {row['qid']}. Spend this invocation: {budget.spent:.5f} USD.", flush=True)
                except BudgetExceeded as error:
                    print(error)
                    return 1
        remaining = output.pending(database)
        if remaining:
            print(f"Saved {len(run.question_ids) - len(remaining)}/{len(run.question_ids)}. Rerun to continue.")
            return 0
        completed = output.publish(database)
    print_scores(completed, output.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
