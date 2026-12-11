"""Build the course question manifest from streamed ViInfographicVQA metadata."""

from collections import defaultdict
from pathlib import Path
from random import Random

from datasets import load_dataset


DATASET_ID = "VLAI-AIVN/ViInfographicVQA"
DATASET_REVISION = "587be24db1adaeef8e090f0699522cd99af147f8"
SPLIT = "single_test"
COLUMNS = ["question_id", "images_paths", "answer_source"]
EXPECTED_QUESTIONS = 1374
SAMPLE_SIZE = 300
SEED = 42

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = ROOT / "data" / "splits" / "course_300.txt"


def sample_questions(
    groups: dict[str, list[str]], *, sample_size: int = SAMPLE_SIZE,
) -> tuple[list[str], dict[str, int]]:
    """Allocate proportional quotas and sample without replacement."""
    population = sum(len(ids) for ids in groups.values())
    labels = sorted(groups)
    allocations = {
        label: divmod(len(groups[label]) * sample_size, population)
        for label in labels
    }
    quotas = {label: allocations[label][0] for label in labels}
    remaining = sample_size - sum(quotas.values())
    by_remainder = sorted(labels, key=lambda label: (-allocations[label][1], label))
    for label in by_remainder[:remaining]:
        quotas[label] += 1

    rng = Random(SEED)
    selected = [
        question_id
        for label in labels
        for question_id in rng.sample(sorted(groups[label]), quotas[label])
    ]
    return sorted(selected), quotas


def main() -> None:
    rows = load_dataset(
        DATASET_ID,
        revision=DATASET_REVISION,
        split=SPLIT,
        streaming=True,
        columns=COLUMNS,
    )

    groups = defaultdict(list)
    question_ids = set()
    image_names = set()
    for row in rows:
        question_id = row["question_id"]
        label = row["answer_source"]
        paths = row["images_paths"]
        if not isinstance(question_id, str) or not question_id or question_id.splitlines() != [question_id]:
            raise ValueError(f"Invalid question ID {question_id!r}.")
        if question_id in question_ids:
            raise ValueError(f"Duplicate question ID {question_id!r}.")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Missing answer_source for question {question_id!r}.")
        if not isinstance(paths, list) or len(paths) != 1 or not paths[0]:
            raise ValueError(f"Expected one image for question {question_id!r}.")

        question_ids.add(question_id)
        image_names.add(paths[0])
        groups[label].append(question_id)

    if len(question_ids) != EXPECTED_QUESTIONS:
        raise ValueError(f"Expected {EXPECTED_QUESTIONS} test questions, got {len(question_ids)}.")

    selected, quotas = sample_questions(groups)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(selected) + "\n", encoding="utf-8", newline="\n")

    print(f"Streamed {len(question_ids)} questions across {len(image_names)} images.")
    for label in sorted(groups):
        print(f"{label}: {quotas[label]} sampled from {len(groups[label])}")
    print(f"Wrote {len(selected)} IDs to {OUTPUT_PATH.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
