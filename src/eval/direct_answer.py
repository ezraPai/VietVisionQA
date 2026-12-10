"""Run the E-01 Qwen3-VL direct-answer baseline on course_300."""

import argparse
import hashlib
import json
import sys
from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
from itertools import groupby
from pathlib import Path
from time import perf_counter
from urllib.parse import quote
from urllib.request import urlopen

import yaml

from src.eval.metrics import anls
from src.eval.run_output import open_checkpoint, publish_jsonl, result_validator, save_prediction
from src.ids import ABSTAIN


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "direct_answer.yaml"


@dataclass(frozen=True)
class Question:
    qid: str
    filename: str
    text: str
    answer: str


def _options(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-dir", type=Path, help="Local directory for the configured Qwen revision.")
    parser.add_argument("--image-dir", type=Path, help="Read the test JPEGs from this folder.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Process at most this many pending questions.")
    parser.add_argument("--check-inputs", action="store_true", help="Verify all 300 question mappings without GPU inference.")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.gpu < 0:
        parser.error("--gpu must be non-negative.")
    return args


def _load_run(path: Path) -> tuple[dict, list[str], str, str]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    prompt = (ROOT / config["prompt"]).read_text(encoding="utf-8")
    manifest = (ROOT / config["dataset"]["questions"]).read_text(encoding="utf-8")
    ids = manifest.splitlines()
    if len(ids) != config["dataset"]["count"] or len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("The question manifest must contain the configured number of distinct IDs.")
    resolved = {
        **config,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "question_manifest_sha256": hashlib.sha256(manifest.encode("utf-8")).hexdigest(),
    }
    encoded = json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return config, ids, prompt.strip(), hashlib.sha256(encoded).hexdigest()[:8]


def _load_questions(dataset: dict, ids: list[str]) -> dict[str, Question]:
    from datasets import load_dataset

    rows = load_dataset(
        dataset["id"], revision=dataset["revision"], split=dataset["split"], streaming=True,
        columns=["question_id", "images_paths", "question", "answer"],
    )
    selected = {}
    wanted = set(ids)
    for row in rows:
        qid = row["question_id"]
        if qid not in wanted:
            continue
        paths = row["images_paths"]
        question, answer = row["question"], row["answer"]
        if qid in selected:
            raise ValueError(f"Duplicate dataset question ID: {qid}.")
        if not isinstance(paths, list) or len(paths) != 1 or not isinstance(paths[0], str):
            raise ValueError(f"Expected one original image for question {qid}.")
        filename = paths[0]
        if "/" in filename or "\\" in filename or not filename.lower().endswith((".jpg", ".jpeg")):
            raise ValueError(f"Expected a JPEG filename for question {qid}.")
        if not isinstance(question, str) or not question.strip() or not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Missing question text or answer for {qid}.")
        selected[qid] = Question(qid, filename, question, answer)

    if missing := wanted.difference(selected):
        raise ValueError(f"Dataset is missing {len(missing)} question IDs: {', '.join(sorted(missing)[:10])}.")
    return selected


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
    config, ids, prompt, config_hash = _load_run(args.config)
    exp_id = config["exp_id"]
    output = args.results_dir / exp_id / f"{config_hash}.jsonl"
    traces = output.with_suffix(".traces.jsonl")
    print(f"{exp_id} {config_hash}: {len(ids)} question IDs.", flush=True)
    if args.check_inputs:
        questions = _load_questions(config["dataset"], ids)
        print(f"Verified {len(questions)} questions across {len({q.filename for q in questions.values()})} images.")
        return 0
    if output.is_file() and traces.is_file():
        for path in (output, traces):
            qids = [json.loads(line)["qid"] for line in path.read_text(encoding="utf-8").splitlines()]
            if qids != ids:
                raise ValueError(f"Existing run does not match the question manifest: {path}")
        print(f"Complete run already saved at {output}.")
        return 0
    if args.image_dir is not None and not args.image_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {args.image_dir}")

    checkpoint = args.results_dir / ".checkpoints" / exp_id / f"{config_hash}.sqlite3"
    with closing(open_checkpoint(checkpoint)) as database:
        finished = {qid for (qid,) in database.execute("SELECT qid FROM predictions")}
        pending = [qid for qid in ids if qid not in finished]
        print(f"Saved {len(ids) - len(pending)}/{len(ids)}. Pending {len(pending)}.", flush=True)
        attempted = pending[:args.limit]
        if attempted:
            questions = _load_questions(config["dataset"], ids)
            generate = _load_generator(config["model"], args.model_dir, args.gpu)
            validator = result_validator()
            ordered = sorted((questions[qid] for qid in attempted), key=lambda question: question.filename)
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
                            result, trace = _answer(question, image, url, prompt, generate, config, config_hash)
                        except (RuntimeError, OSError, ValueError) as error:
                            print(f"{question.qid}: {error}", file=sys.stderr, flush=True)
                            continue
                        validator.validate(result)
                        save_prediction(database, result, trace)
                        finished.add(question.qid)
                        print(f"[{len(finished)}/{len(ids)}] {question.qid}: {result['latency_s']:.2f} s", flush=True)

        remaining = [qid for qid in ids if qid not in finished]
        if remaining:
            print(f"Saved {len(ids) - len(remaining)}/{len(ids)}. Rerun to continue.", flush=True)
            return int(any(qid not in finished for qid in attempted))
        saved = {
            qid: (result, trace)
            for qid, result, trace in database.execute("SELECT qid, result, trace FROM predictions")
        }
        publish_jsonl(traces, [saved[qid][1] for qid in ids])
        publish_jsonl(output, [saved[qid][0] for qid in ids])
    mean = sum(json.loads(saved[qid][0])["anls"] for qid in ids) / len(ids)
    print(f"Saved {len(ids)} results at {output}. Mean ANLS: {mean:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
