"""Answer scoring for the ViInfographicVQA benchmark."""

from collections.abc import Iterable

from src.ids import ABSTAIN


def _indel_similarity(first: str, second: str) -> float:
    """Return the normalized insertion/deletion similarity used by the benchmark."""
    previous = [0] * (len(second) + 1)
    for first_character in first:
        row = [0]
        for index, second_character in enumerate(second, start=1):
            if first_character == second_character:
                row.append(previous[index - 1] + 1)
            else:
                row.append(max(previous[index], row[-1]))
        previous = row
    size = len(first) + len(second)
    return 2 * previous[-1] / size if size else 1.0


def anls(prediction: str, gold: Iterable[str]) -> float:
    """Take the best benchmark ANLS across all accepted answers."""
    prediction = prediction.strip()
    if prediction == ABSTAIN:
        return float(ABSTAIN in gold)

    cleaned = prediction.lower().rstrip(".").replace('"', "").rstrip(">").lstrip("<").rstrip(".")
    best = max(
        (_indel_similarity(cleaned, target.lower().strip()) for target in gold if target != ABSTAIN),
        default=0.0,
    )
    return best if best >= 0.5 else 0.0
