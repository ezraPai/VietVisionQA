# Demo UI (C10: T-040, T-041, T-042, T-043)

Gradio UI with two backend facades behind the same functions: `fake_backend.py` (scripted, for clicking through every state) and `backend.py` (the real pipeline). No styling.

## Run
```
py -3.13 -m pip install -r src/app/requirements-app.txt   # gradio==6.33.0
py -3.13 -m pytest src/app -q
VVQA_BACKEND=fake FAKE_LATENCY_S=1.5 py -3.13 -m src.app.app      # PowerShell: $env:FAKE_LATENCY_S="1.5"
```
Real backend: `VVQA_BACKEND=real py -3.13 -m src.app.app` (needs `OPENROUTER_API_KEY` in the environment or `.env`).

## Real backend (`backend.py`)
This machine has no GPU, so only the OpenRouter part of the pipeline runs live.

| Part | What happens |
|---|---|
| B3 | planner + reasoner (`reason_run.run_question`) on cached evidence, config `configs/reasoned_answer_gate_t020.yaml` |
| Evidence | read from `cache/evidence/<version>/`; versions tried in order `perc_v1`, `perc_v2`; one question uses one version (SPEC D-14). No cached evidence → `evidence_missing` |
| `crop_and_ask` | not available (needs Qwen3-VL on GPU); the tool returns its error and the reasoner continues |
| B1 | only answers saved in `results/E-01` (same image, same question); otherwise `b1_unavailable` |
| Upload | image named like a dataset image with evidence (`1018.jpg`) → `vig_1018`; other images → `demo_<name>`; PDF → `<name>_pNNN` rendered at 144 dpi |
| Examples | `data/demo/examples/<example_id>.json`, written by `backend.save_example(...)` |

Env: `VVQA_B3_CONFIG` (B3 YAML), `VVQA_EVIDENCE` (e.g. `perc_v1,perc_v2`), `VVQA_BUDGET_USD` (spend cap per process, default 2.0).

## Files
- `backend.py` real facade. `fake_backend.py` fake facade, same functions. `errors.py` `BackendError`, shared by both. `views.py` pure render helpers. `app.py` layout + events. `test_app.py` UI + fake tests. `test_backend.py` real-backend tests (scripted OpenRouter client, no network) and a contract test that runs both facades through the same record checks.

## Triggering errors (fake backend)
| Where | Trigger | Result |
|---|---|---|
| Question | `[err:timeout]` | B3 error (BackendError timeout) |
| Question | `[err:plan]` | record.error "plan failed"; trace error, evidence still shown |
| Question | `[abstain]` | `<ABSTAIN>` answer, not an error |
| Question | `[err:b1]` | only the B1 column errors (tick "So sánh với B1") |
| Upload | file named `*broken*` / extension not png, jpg, pdf | S1 error |
| Upload | file named `*nocache*` then Hỏi | evidence_missing |
| Example | `demo_broken` | cache_missing |
| Env | `FAKE_FAIL=list_examples` / `FAKE_EXAMPLES=0` | dropdown error / empty |
| Env | `FAKE_LATENCY_S=0` | no latency |

Numeric words (`tổng`, `bao nhiêu`, `chênh`, `trung bình`, `tính`) give the crop + calculate path; any other question gives a plain lookup.

## Checklist: 4 states per area
| Area | Empty | Loading | Ok | Error |
|---|---|---|---|---|
| S1 Input | start page, or Xoá | tải ví dụ / upload (button disabled) | gallery + question | demo_broken, broken.png, x.txt |
| S2 Kết quả | before asking | Hỏi (button disabled) | answer + overlay; `[abstain]` | `[err:timeout]`, `[err:plan]`, nocache |
| B1 column | tick before asking | tick after asking | B1 answer + agree/differ line | `[err:b1]` |
| S3 Trace | before asking | during Hỏi | numeric question: 4 blocks | `[err:plan]` |
