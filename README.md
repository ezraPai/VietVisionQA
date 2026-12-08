# VietVisionQA

Course project for answering questions about Vietnamese document images, infographics, and demo invoice PDFs. The proposed pipeline uses Qwen3-VL to extract visual evidence and a text-only reasoning model to answer questions, requesting a closer look or running arithmetic when needed.

## Setup

From the repository root, with Python 3 available, run:

```sh
python -m pip install -r requirements.txt
python -m src.smoke
```

The smoke command checks the repository layout. It runs without models, datasets, or API credentials. The scaffold uses Python’s standard library. Component dependencies will be added as their implementations land.

## Project files

| Path | Contents |
| --- | --- |
| `configs/`, `schemas/`, `prompts/` | Run configurations, interface contracts, and versioned prompts |
| `src/` | Loader, perception, NLP, agent, tools, evaluation, demo app, and distillation |
| `data/raw/`, `data/splits/`, `data/demo/` | Local source data, benchmark splits, and demo inputs |
| `cache/evidence/`, `results/` | Cached image evidence and experiment outputs |
| `report/`, `slides/`, `paper/` | Course report, presentation, and paper |

[SPEC.md](SPEC.md) defines the project and interfaces. [TASKS.md](TASKS.md) tracks milestones and ownership. The course report starts in [report/report.md](report/report.md).
