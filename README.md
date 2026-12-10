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

## T-010 perception sample

Import the [T-010 notebook](notebooks/t010_perception.ipynb) in Kaggle and select GPU T4 x2. Attach the Qwen checkpoint from T-003 and the prepared `vietvisionqa-t010-code.zip` source bundle. The bundle contains `src/__init__.py`, `src/ids.py`, `src/perception/evidence.py`, `src/perception/tiling.py`, `prompts/perc_v1.txt`, `schemas/evidence.schema.json`, and `data/splits/t010_images.json` at their repository-relative paths.

With Internet enabled, the notebook reads the sample images directly from the pinned Hub release. For an offline session, attach the images listed in the [sample manifest](data/splits/t010_images.json) and set `IMAGE_DIR` in the first cell. Review the first overlay to check localization. Large, tall, and wide images are processed as overlapping views. After running the full sample, download the ten validated JSON files from `/kaggle/working/t010_adaptive/cache/evidence/perc_v1/`.

## T-011 evidence cache

The runner uses the [single-image test manifest](data/splits/single_test_images.json) and stores one evidence file per image in `cache/evidence/perc_v1/`. Check coverage from the repository root:

```powershell
python -m src.perception.build_evidence_cache --check-cache
```

To regenerate missing evidence, install CUDA-enabled PyTorch and torchvision for your GPU. [PyTorch installation selector](https://pytorch.org/get-started/locally/).

```powershell
python -m pip install -r requirements-evidence-cache.txt
python -m src.perception.build_evidence_cache --limit 25
```

Rerunning skips valid cache files. Use `--model-dir` and `--image-dir` for a local checkpoint and JPEGs. Failed attempts are recorded in `cache/evidence/evidence_cache_failures.jsonl`.

### Perception prompt v2 review

`perc_v2` transcribes regions in each view, then makes one text-only Qwen call per image with readable text. The call reads all merged regions with their source-image boxes and writes the image summary. Run the same ten-image sample used for the v1 review on a CUDA machine or from the repository root in Kaggle.

```powershell
python -m src.perception.build_evidence_cache --prompt-version perc_v2 --review-sample
```

The v2 files are saved to `cache/evidence/perc_v2/`. Compare the summaries for `vig_12051` (Vietnamese abbreviation), `vig_1018` (reading order), `vig_12522` (both charts and series values), and `vig_12252` (topic and case counts) against the original images.
