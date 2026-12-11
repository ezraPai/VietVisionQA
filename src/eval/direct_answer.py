"""Run the E-01 Qwen3-VL direct-answer baseline on course_300."""

import argparse
import json
import sys
from contextlib import closing
from io import BytesIO
from itertools import groupby
from pathlib import Path
from time import perf_counter
from urllib.parse import quote
from urllib.request import urlopen

from src.eval.metrics import anls
from src.eval.questions import Question, load_questions as _load_questions
from src.eval.run_config import ROOT, load_run
from src.eval.run_output import RunOutput, open_checkpoint, print_scores
from src.ids import ABSTAIN


DEFAULT_CONFIG = ROOT / "configs" / "direct_answer.yaml"


def _options(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-dir", type=Path, help="Local directory for the configured Qwen revision.")
    parser.add_argument("--image-dir", type=Path, help="Read the test JPEGs from this folder.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Process at most this many pending questions.")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-inputs", action="store_true", help="Verify the dataset mapping without inference.")
    checks.add_argument("--check-results", action="store_true", help="Verify saved results and traces offline.")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.gpu < 0:
        parser.error("--gpu must be non-negative.")
    return args


def _load_run(path: Path) -> tuple[dict, list[str], str, str]:
    """Keep the direct-answer notebook's config-loading interface."""
    run = load_run(path, root=ROOT)
    return run.settings, run.question_ids, run.prompt_texts["answer"], run.config_hash


def _image_url(dataset: dict, filename: str) -> str:
    return f"https://huggingface.co/datasets/{dataset['id']}/resolve/{dataset['revision']}/images/{quote(filename)}"


def _load_image(url: str, filename: str, image_dir: Path | None):
    from PIL import Image

    if image_dir is not None:
        with Image.open(image_dir / filename) as image:
            return image.convert("RGB")
    with urlopen(url, timeout=45) as response:
        with Image.open(BytesIO(response.read())) as image:
            return image.convert("RGB")


def _load_generator(settings: dict, model_dir: Path | None, gpu: int):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available() or gpu >= torch.cuda.device_count():
        raise RuntimeError("Select an available NVIDIA GPU with CUDA-enabled PyTorch.")
    device = torch.device("cuda", gpu)
    if model_dir is not None and not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Set --model-dir to the folder containing config.json: {model_dir}")
    source = str(model_dir.resolve()) if model_dir is not None else settings["id"]
    options = (
        {"local_files_only": True} if model_dir is not None else {"revision": settings["revision"]}
    )
    print(f"Loading {settings['id']} ({settings['dtype']}) on {torch.cuda.get_device_name(gpu)}.", flush=True)
    processor = AutoProcessor.from_pretrained(source, **options)
    processor.image_processor.size = {
        "shortest_edge": settings["min_pixels"], "longest_edge": settings["max_pixels"],
    }
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        source, **options, use_safetensors=True, device_map={"": gpu},
        dtype=getattr(torch, settings["dtype"]), attn_implementation=settings["attention"],
    ).eval()

    def generate(image, messages: list[dict]) -> tuple[str, int, int]:
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(
            text=[text], images=[image], add_special_tokens=False, return_tensors="pt",
        ).to(device)
        inputs.pop("token_type_ids", None)
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=settings["max_new_tokens"], do_sample=settings["do_sample"],
            )
        tokens_in = inputs["input_ids"].shape[-1]
        answer_tokens = output[0, tokens_in:]
        answer = processor.decode(answer_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return answer, tokens_in, len(answer_tokens)

    return generate


def _answer(question: Question, image, image_url: str, prompt: str, generate, config: dict,
            config_hash: str) -> tuple[dict, dict]:
    messages = [
        {"role": "user", "content": [
            {"type": "image", "url": image_url},
            {"type": "text", "text": prompt.format(question=question.text)},
        ]},
    ]
    start = perf_counter()
    raw, tokens_in, tokens_out = generate(image, messages)
    latency_s = perf_counter() - start
    prediction = raw.strip()
    result = {
        "qid": question.qid,
        "exp_id": config["exp_id"],
        "system": config["system"],
        "config_hash": config_hash,
        "question": question.text,
        "gold": [question.answer],
        "pred": prediction,
        "anls": anls(prediction, [question.answer]),
        "plan": {},
        "cited_regions": [],
        "tool_calls": [],
        "n_rounds": 1,
        "abstained": prediction == ABSTAIN,
        "latency_s": latency_s,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": 0.0,
        "error": None if prediction else "Qwen returned an empty answer.",
    }
    trace = {
        "qid": question.qid,
        "calls": [{
            "stage": "answer", "messages": [*messages, {"role": "assistant", "content": raw}],
        }],
    }
    return result, trace


def main(argv: list[str] | None = None) -> int:
    args = _options(argv)
    run = load_run(args.config, root=ROOT)
    config, ids, prompt = run.settings, run.question_ids, run.prompt_texts["answer"]
    if config["system"] != "B1":
        raise ValueError("Use a B1 config for the direct-answer runner.")
    output = RunOutput(run, args.results_dir)
    print(f"{output.exp_id} {run.config_hash}: {len(ids)} question IDs.", flush=True)
    if args.check_inputs:
        questions = _load_questions(config["dataset"], ids)
        print(f"Verified {len(questions)} questions across {len({q.filename for q in questions.values()})} images.")
        return 0
    completed = output.read_complete()
    if completed is not None:
        print_scores(completed, output.output)
        return 0
    if args.check_results:
        print(f"No complete result pair at {output.output}.", file=sys.stderr)
        return 1
    if args.image_dir is not None and not args.image_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {args.image_dir}")

    with closing(open_checkpoint(output.checkpoint)) as database:
        pending = output.pending(database)
        print(f"Saved {len(ids) - len(pending)}/{len(ids)}. Pending {len(pending)}.", flush=True)
        attempted = pending[:args.limit]
        if attempted:
            questions = _load_questions(config["dataset"], attempted)
            generate = _load_generator(config["model"], args.model_dir, args.gpu)
            ordered = sorted((questions[qid] for qid in attempted), key=lambda question: question.filename)
            done = len(ids) - len(pending)
            for filename, group in groupby(ordered, key=lambda question: question.filename):
                url = _image_url(config["dataset"], filename)
                try:
                    image = _load_image(url, filename, args.image_dir)
                except (OSError, ValueError) as error:
                    print(f"{filename}: {error}", file=sys.stderr, flush=True)
                    continue
                with image:
                    for question in group:
                        try:
                            result, trace = _answer(question, image, url, prompt, generate, config, run.config_hash)
                        except (RuntimeError, OSError, ValueError) as error:
                            print(f"{question.qid}: {error}", file=sys.stderr, flush=True)
                            continue
                        output.save(database, result, trace)
                        done += 1
                        print(f"[{done}/{len(ids)}] {question.qid}: {result['latency_s']:.2f} s", flush=True)

        remaining = output.pending(database)
        if remaining:
            print(f"Saved {len(ids) - len(remaining)}/{len(ids)}. Rerun to continue.", flush=True)
            return int(not set(attempted).isdisjoint(remaining))
        completed = output.publish(database)
    print_scores(completed, output.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
