"""Check the repository scaffold with ``python -m src.smoke``."""

from pathlib import Path


REQUIRED_DIRECTORIES = (
    "configs",
    "schemas",
    "prompts",
    "src/loader",
    "src/perception",
    "src/nlp",
    "src/agent",
    "src/tools",
    "src/eval",
    "src/app",
    "src/distill",
    "data/raw",
    "data/splits",
    "data/demo",
    "cache/evidence",
    "results",
    "report",
    "slides",
    "paper",
)

REQUIRED_FILES = ("README.md", "requirements.txt", "SPEC.md", "TASKS.md")


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    missing = [path for path in REQUIRED_DIRECTORIES if not (root / path).is_dir()]
    missing.extend(path for path in REQUIRED_FILES if not (root / path).is_file())
    if missing:
        print("Missing repository paths:")
        for path in missing:
            print(f"- {path}")
        return 1

    print("Repository layout OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
