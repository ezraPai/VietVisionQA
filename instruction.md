# Build the test-image evidence cache

This bundle contains the runner, the pinned 192-image ViInfographicVQA test manifest, the evidence schema and prompt, and nine validated cache files from T-010. The runner uses Qwen3-VL-4B-Instruct in FP16 and processes one image view at a time.

## Setup

Extract the entire ZIP into one folder and open a terminal in that folder. Use Python 3.12 or 3.13 and an NVIDIA CUDA GPU. A 16 GB card is recommended. The Hugging Face checkpoint needs about 9 GB of disk space. [PyTorch installation selector](https://pytorch.org/get-started/locally/), [Qwen checkpoint files](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/main).

The PowerShell commands below use the CUDA 12.8 PyTorch index. Choose the CUDA index appropriate for your system in the PyTorch selector.

```powershell
python -m venv .venv
$runnerPython = ".\.venv\Scripts\python.exe"
& $runnerPython -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
& $runnerPython -m pip install -r requirements-evidence-cache.txt
& $runnerPython -c "import torch; print(torch.cuda.is_available())"
```

On Linux, create a virtual environment with `python3 -m venv .venv` and use `.venv/bin/python` in place of `& $runnerPython`. The CUDA check should print `True` before inference.

## Check and run

Check the included cache, then run one pending image. The first inference run can download the model from Hugging Face.

```powershell
& $runnerPython -m src.perception.build_evidence_cache --check-cache
& $runnerPython -m src.perception.build_evidence_cache --limit 1
```

The initial cache check should show `9/192` valid files and `183` pending. Continue in batches or omit `--limit` to process the full pending list.

```powershell
& $runnerPython -m src.perception.build_evidence_cache --limit 25
```

The runner reads original images from the pinned Hub release as needed. For offline inference, supply the full Transformers checkpoint and the directory containing the original test JPEGs.

```powershell
& $runnerPython -m src.perception.build_evidence_cache --model-dir "C:\models\qwen3-vl-4b-instruct" --image-dir "C:\data\vig\images" --limit 25
```

## Resume and return the evidence

Each validated image is saved immediately in `cache/evidence/perc_v1/`. Run the same command again to resume. The runner checks the cache and skips valid files. If a view keeps returning invalid evidence, it tries two smaller overlapping views. Any image that still fails stays pending and the runner continues to the next image.

Check coverage with `--check-cache`. Return the `cache/evidence/perc_v1/` folder when it shows `192/192`. Failed attempts are recorded in `cache/evidence/evidence_cache_failures.jsonl`, if any. That log can contain earlier failures even after a successful retry.
