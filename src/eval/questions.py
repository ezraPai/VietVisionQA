"""Load selected single-image questions from the pinned benchmark."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    qid: str
    filename: str
    text: str
    answer: str


def load_questions(dataset: dict, ids: list[str]) -> dict[str, Question]:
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
