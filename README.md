# VietVisionQA

Course project for answering questions about Vietnamese document images, infographics, and demo invoice PDFs. The proposed pipeline uses Qwen3-VL to extract visual evidence and a text-only reasoning model to answer questions, requesting a closer look or running arithmetic when needed.

## Setup

From the repository root, with Python 3 available, run:

```sh
python -m pip install -r requirements.txt
python -m src.smoke
```

The smoke command uses Python's standard library to check the repository layout.

Run the tests, which check the JSON Schemas against the examples in SPEC §3 and the ID helpers in `src/ids.py`:

```sh
python -m unittest discover -s tests
```

## Project files

| Path | Contents |
| --- | --- |
| `configs/`, `schemas/`, `prompts/` | Run configurations, interface contracts, and versioned prompts |
| `src/` | Loader, perception, NLP, agent, tools, evaluation, demo app, and distillation |
| `data/raw/`, `data/splits/`, `data/demo/` | Local source data, benchmark splits, and demo inputs |
| `cache/evidence/`, `results/` | Cached image evidence and experiment outputs |
| `report/`, `slides/`, `paper/` | Course report, presentation, and paper |

[SPEC.md](SPEC.md) defines the project and interfaces. [TASKS.md](TASKS.md) tracks milestones and ownership. The course report starts in [report/report.md](report/report.md).

For T-003, import the [Qwen3-VL smoke notebook](notebooks/t003_qwen3_vl_smoke.ipynb) into Kaggle and run it with the T4 x2 accelerator. The archived run includes the evidence JSON, raw response, and overlay. [T-003 run outputs](results/qwan3_vl_smoke_output/).

## T-005 dataset streaming

Run the following command from the repository root with Internet access. It streams the
`single_test` metadata from `VLAI-AIVN/ViInfographicVQA` and saves the 300 question IDs under
`data/splits/course_300.txt`. Stratification uses `answer_source` with seed 42.

```powershell
python -m src.eval.course_split
```

The split generator requests metadata columns. In a vision notebook, use
`load_dataset(..., split="single_test", streaming=True)` to iterate over examples and
open `row["image"]` when needed. [Hugging Face streaming guide](https://huggingface.co/docs/datasets/en/stream)
