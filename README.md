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

## T-040 demo page

The demo page is `artifact/index.html`. It shows 7 cached B3 examples (answer, cited evidence boxes on the image, plan → evidence → crops → calculation, B1 comparison). On claude.ai it is read-only: [https://claude.ai/artifact/651iNoFKY3J56d9JSSYZzN](https://claude.ai/artifact/651iNoFKY3J56d9JSSYZzN).

Run it locally with live questions (needs Node 18+, Python 3.13 and `OPENROUTER_API_KEY` in `.env`):

```
npm install
npm run dev        # Python API on 127.0.0.1:8765 + Vite on http://127.0.0.1:5173
```

When the page finds the local API (`src/app/server.py`) it shows a question box and an upload button. A question runs B3 through OpenRouter on cached evidence ($0.002–0.01, 5–60 s; cap with `VVQA_BUDGET_USD`, default 2.0). Without a GPU (SPEC D-15): uploads answer only when their evidence is already cached (an upload named `1018.jpg` maps to `vig_1018`) and `crop_and_ask` returns an error. B1 always shows saved E-01 answers only.

On a machine with an NVIDIA GPU (about 10 GB VRAM, CUDA PyTorch, `pip install -r requirements-crop-and-ask.txt`), point the backend at a local Qwen3-VL-4B-Instruct checkpoint:

```
VVQA_CROP_MODEL_DIR=/path/to/Qwen3-VL-4B-Instruct VVQA_GPU=0 npm run dev
```

Check the GPU path first with `npm run gpu-check` (or `py -3.13 -m src.app.gpu_check`). It reads `.env` like the server, checks CUDA torch, torchvision, transformers and the checkpoint folder, then loads the model through the backend and reads one generated image. Each failure names the fix. `--skip-load` stops before loading the model. It makes no OpenRouter calls.

One FP16 model loads on first use (30–60 s) and serves both `crop_and_ask` inside B3 and perception for uploads without evidence (images `perc_v1`, PDFs `perc_v2` with the text layer, 1–2 min a page). GPU calls run one at a time. Uploads are kept in `data/raw/uploads/` so the crop tool can reopen them; new evidence goes to `cache/evidence/`. Crops share the perception output cap (2048 tokens) instead of the evaluation's 128.

Refresh the cached examples and the published page:

```
py -3.13 -m src.app.build_examples   # runs B3 once per example (a few cents)
npm run export                       # artifact/public/examples.json + images
npm run build                        # artifact/dist, publish these files as the artifact
```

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


## E-01 direct-answer baseline

Run the baseline on a CUDA GPU from the repository root. It streams the pinned ViInfographicVQA test metadata, selects the 300 IDs in `course_300.txt`, and gives Qwen3-VL-4B each original image and question. Install the packages from `requirements.txt` and `requirements-evidence-cache.txt` if the environment needs them.

```sh
python -m src.eval.direct_answer --check-inputs
python -m src.eval.direct_answer --model-dir /path/to/qwen-checkpoint --limit 3
python -m src.eval.direct_answer --model-dir /path/to/qwen-checkpoint
```

The first command checks the question mappings without using a GPU. The second runs a three-question smoke batch. The full command resumes from the same checkpoint. Kaggle can use `--results-dir /kaggle/working/results` and the attached Qwen folder for `--model-dir`. Use Internet to stream the metadata and original images, or pass `--image-dir` to read the JPEGs from an attachment while streaming only metadata.

Once all 300 questions finish, save `results/E-01/<config_hash>.jsonl` and `results/E-01/<config_hash>.traces.jsonl`. An interrupted run can resume from the matching database under `results/.checkpoints/E-01/`. The YAML config, prompt and split contents determine the run hash.

## T-017 crop tool

The B3 runner can send a specific region of the source image or PDF page back to local Qwen. Image crops are enlarged within a pixel budget. PDF clips are re-rendered at 400 DPI using the original page number and DPI stored in the evidence. The tool trace records the answer and its bounding box in the original evidence coordinates.

For a one-question GPU check, install the packages from both requirements files. Run the command below from the repo root with the local Qwen checkpoint and an OpenRouter key. This reuses the plan for question 11093 from the T-016 run. Add `--crop-image-dir` if you have attached the original benchmark JPEGs.

```sh
python -m src.agent.reason_run --prompt reason_v2 --plans-from results/T-016/answers_20261210_100716.jsonl --qids 11093 --max-tokens 8192 --budget 0.10 --crop --crop-model-dir /path/to/qwen-checkpoint
```

Check the saved answers and traces for a successful `crop_and_ask` result with `origin: crop`. A final answer that uses the new region can cite its `_cNN` ID.

On Kaggle, use [notebooks/vietvisionqa-crop-and-ask-6q.ipynb](notebooks/vietvisionqa-crop-and-ask-6q.ipynb) with a dataset that holds `requirements-crop-and-ask.txt`, `src/`, `prompts/`, `schemas/`, the two T-016 `reason_v2` answers files and the six `perc_v1` evidence files it lists. Results and analysis are in [results/T-017/summary.md](results/T-017/summary.md).

## T-018 PDF evidence

The demo folder contains a digital mock invoice and an image-only scan of the same invoice. Run both PDFs with the existing Qwen checkpoint from the repository root.

```sh
python -m src.perception.pdf data/demo/invoice-digital.pdf data/demo/invoice-scanned.pdf --model-dir /path/to/qwen-checkpoint
```

The default is 144 DPI and `perc_v2`. Each page is saved under `cache/evidence/perc_v2/` with its zero-based page index, source path and render DPI. For another DPI use `--dpi`. Use `--doc-id` for a single PDF whose file stem has spaces or shares an ID with another PDF.

Qwen supplies the layout. A region gets `origin: pdf_text_layer` when its box reliably matches readable embedded words. The `perc_v2` summary reads the merged text. Scanned pages and pages with garbled text use Qwen's transcription. The crop tool uses the same source path and page metadata to re-render a clip at 400 DPI. For the mock invoices, check the total `1.250.000 VND` and its bounding box.

## T-019 evaluation harness

B1 and B3 share the YAML config loader, ANLS scorer, and result writer. The config hash includes the prompt contents and question manifest. Each completed run writes one schema-validated result and one trace per question under `results/<exp_id>/`. The checkpoint lets an interrupted run resume from saved questions.

Check the saved B1 baseline offline.

```sh
python -m src.eval.direct_answer --config configs/direct_answer.yaml --check-results
```

For a live B3 run, use the E-03 config and a spend cap. The example processes one pending question, using your existing OpenRouter key and optional local Qwen checkpoint. Set the budget for each invocation. To score a fixed subset as a completed experiment, put its IDs and count in the config's dataset manifest.

```sh
python -m src.eval.reasoned_answer --config configs/reasoned_answer.yaml --budget 0.10 --limit 1 --crop-model-dir /path/to/qwen-checkpoint
```

## T-021 paired gate

The gate uses 50 fixed questions from `course_300`. Sampling uses seed 42 and proportional quotas by `answer_source` after excluding images used in the T-010, T-016 and T-017 review runs. The question IDs and labels are under `data/splits/`. The B1 scores come from the existing E-01 run.

```sh
python -m src.eval.compare_gate --baseline-only
```

Run E-03 with `configs/reasoned_answer_gate.yaml` on a CUDA GPU, using your OpenRouter key and a spend cap. Once both result files are saved under `results/E-03/`, you can print each paired table. The formatter rerun uses a separate config and run hash.

```sh
python -m src.eval.compare_gate
python -m src.eval.compare_gate --config configs/reasoned_answer_gate_t020.yaml
```

[Combined gate summary](results/T-021/summary.md)

The comparison validates the exact question IDs, question text, gold answers, and result/trace pairs before scoring.
