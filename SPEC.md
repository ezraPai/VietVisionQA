# SPEC — VietVisionQA: Perceive → Reason → Verify

Single source of truth for the project, from the CV course final (due 2026-12-13) through the Q2 paper.
Every item carries a scope tag: **`[course]`** = needed for the course submission; **`[paper]`** = added later for the paper.
The course version is everything tagged `[course]`. The paper version is everything. Nothing tagged `[course]` gets thrown away later.

Task tracking lives in `TASKS.md`. Task IDs (`T-0xx`) and experiment IDs (`E-xx`) are referenced in commits.

---

## 1. Goal

Answer natural-language questions about images of Vietnamese documents and infographics (and invoice PDFs), with the answer grounded in visible evidence.

- A VLM (**Qwen3-VL**) reads each image into structured evidence.
- A text-only reasoning LLM (**Nemotron 3 Ultra**) plans, cross-checks and computes over that evidence.
- When evidence is missing or uncertain, the LLM calls `crop_and_ask` so the VLM looks again at a specific region.

**Course claim** `[course]`: the agent (B3) beats a VLM answering directly (B1), mainly on numeric/reasoning questions, and its answers are grounded in evidence (verified by the tests in §6.2).

**Paper claim** `[paper]`: (1) the framework helps most on multi-image questions; (2) a Qwen3-VL-2B student distilled from the agent's traces closes much of the gap to 7–9B VLMs while running locally; (3) evaluation beyond ANLS (numeric exact-match, grounding, Vietnamese error taxonomy).

### 1.1 Where each section lands

| SPEC section | Course report | Paper section |
|---|---|---|
| §1 Goal | Part C intro | Introduction |
| §2 Models | Part A (survey), Part B (Qwen3-VL deep-dive) | Related work, Method |
| §3 Interfaces | Part C system design | Method |
| §4 Components | Part C system design | Method |
| §5 Data | Part C data description | Datasets |
| §6 Experiments | Part C results | Experiments, Analysis |
| §8 Decision log | Part C discussion | Method details, Limitations |

---

## 2. Models

| Role | Model | Access | Scope |
|---|---|---|---|
| Perception | `Qwen/Qwen3-VL-4B-Instruct` | Local, Kaggle T4, fp16 | `[course]` |
| Reasoning, planning | `nvidia/nemotron-3-ultra-550b-a55b` (text only) | OpenRouter, paid endpoint | `[course]` |
| Student (distilled) | `Qwen/Qwen3-VL-2B-Instruct` + QLoRA | Kaggle T4 | `[paper]` |
| Perception baseline | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | OpenRouter | `[paper]` |

Constraints:
- Ultra accepts text only, so it never sees pixels. Everything it knows about an image comes through evidence JSON or `crop_and_ask`.
- The T4 has no bf16: use fp16, cap `max_pixels`, and process one image per forward pass.
- NVIDIA free endpoints log inputs. Never send real invoices or personal data through them. ViInfographicVQA is public, so it is fine.
- Nano Omni cannot enforce JSON output: validate and retry.

---

## 3. Interfaces (freeze in M0; change only via the decision log)

These are the contract between person A and person B, and they are reused unchanged by the paper and by distillation. JSON Schema files live in `schemas/`.

Owners A and B completed the schema review and froze these interfaces on 2026-12-09.

### 3.1 Evidence (one per image or PDF page) `[course]`

```json
{
  "image_id": "vig_123",
  "source": {"type": "image", "path": "data/raw/vig/123.jpg", "page": null, "dpi": null},
  "width": 1654,
  "height": 2339,
  "summary": "Infographic on 2023 dengue cases by province",
  "regions": [
    {
      "region_id": "vig_123_r03",
      "kind": "table",
      "bbox": [112, 840, 1540, 1310],
      "text": "Tỉnh | Số ca\nHà Nội | 1.234\nTP.HCM | 2.567",
      "origin": "vlm"
    }
  ],
  "model": "Qwen/Qwen3-VL-4B-Instruct",
  "prompt_version": "perc_v1"
}
```

- `kind` takes one of: `title`, `text`, `table`, `chart`, `figure`, `other`.
- `bbox` is in absolute pixels of the rendered image as `[x0, y0, x1, y1]`. Convert from the VLM's native convention (see §9).
- `origin` takes one of: `vlm`, `pdf_text_layer`, `crop`.
- `source.page` is zero-based for PDFs and `null` for images. IDs follow §3.6.
- All text is stored after Unicode NFC normalization.

### 3.2 Question plan `[course]`

```json
{
  "type": "numeric_aggregation",
  "images_needed": ["vig_123"],
  "targets": ["số ca", "Hà Nội", "TP.HCM", "2023"],
  "operations": ["lookup", "lookup", "sum"],
  "answer_type": "number",
  "unit": "ca",
  "answerable": true
}
```

- `type` takes one of: `extractive`, `numeric_lookup`, `numeric_aggregation`, `comparison`, `counting`, `multi_hop`, `yes_no`.
- `answer_type` takes one of: `text`, `number`, `date`, `yes_no`, `list`.
- `images_needed` holds at least one `image_id`, also for unanswerable questions.
- `operations` lists the steps in order, at most 12. Each step takes one of:

| Operation | Meaning | Example question |
|---|---|---|
| `lookup` | Read one value | "Tuổi thọ trung bình năm 1960 là bao nhiêu?" |
| `filter` | Keep items that meet a condition (range, colour, first letter) | "…số ca lớn hơn 10 nhưng nhỏ hơn 30?" |
| `count` | Count items | "Có bao nhiêu mũi tên trong hình?" |
| `sum` | Add values | "Tổng số ca tử vong của Anh, Ý, Pháp và Tây Ban Nha?" |
| `difference` | Subtract, including max − min | "Chênh lệch giữa cột cao nhất và thấp nhất?" |
| `ratio` | Divide; "how many times" | "A gấp mấy lần B?" |
| `percent_change` | Percentage increase or decrease | "Tăng bao nhiêu % so với 2022?" |
| `average` | Mean of several values | "Trung bình mỗi tỉnh bao nhiêu ca?" |
| `argmax_argmin` | Find the largest or smallest item | "Tỉnh nào có nhiều ca nhất?" |
| `compare` | Compare values or pick between given options | "Điểm chuẩn là 44,5 hay 41?" |
| `sort` | Order or rank items | "Xếp hạng 3 tỉnh đứng đầu?" |
| `round` | Round a number | "…làm tròn đến hàng nghìn gần nhất?" |
| `other` | None of the above; a frequent `other` triggers a new operation via the decision log | — |
- `answerable: false` → the system abstains and outputs the abstain token `<ABSTAIN>` as `pred`. Every system uses this token. B1 has no plan, so its prompt asks for the token, and `abstained` is true when `pred` equals it.
- Unanswerable questions (D6) store `gold: ["<ABSTAIN>"]`, so ANLS stays defined. E-06 reports the abstention rate; D6 rows are never averaged into D1 scores.

### 3.3 Tools `[course]`

| Tool | Input | Output | Notes |
|---|---|---|---|
| `crop_and_ask` | `image_id`, `bbox`, `question` | a new region (`origin: crop`) with `text` and `bbox` | Images: crop + upscale. PDFs: re-render the clip at 400 dpi. |
| `calculate` | `expression` (arithmetic over numbers) | `value` | Safe AST evaluator. Never `eval()`. |

- Tools are called through OpenRouter function calling.
- `max_rounds = 3` per question.
- A `crop_and_ask` region gets the ID `{image_id}_cNN` (§3.6) and can be cited in `cited_regions`.
- A failed call (invalid arguments, a rejected expression, a runtime error) is still logged: `args` as the model sent them and `result: {"error": "<message>"}`. The error text is also returned to the model.
- Schemas sent to the API are never written by hand. `src/agent/api_schema.py` builds them from `schemas/*.schema.json` with `to_api_schema`, which inlines every `$ref` (local and cross-file), adds `type` to enums and drops no keyword. The planner (C5) sends the plan schema as strict `json_schema`; the reasoner (C6) sends the tool input schemas as `parameters`. Every plan and every tool argument is validated in Python against the FULL repo schema; on failure, the model is retried at most 2 times with the validation error appended. Requests set `provider.require_parameters: true` and never send `seed` (D-10).

### 3.4 Result record (one JSONL line per question per system) `[course]`

```json
{
  "qid": "101549",
  "exp_id": "E-03",
  "system": "B3",
  "config_hash": "a1b2c3d4",
  "question": "Tổng số ca của Hà Nội và TP.HCM là bao nhiêu?",
  "gold": ["3.801"],
  "pred": "3.801",
  "anls": 1.0,
  "plan": {
    "type": "numeric_aggregation",
    "images_needed": ["vig_123"],
    "targets": ["số ca", "Hà Nội", "TP.HCM"],
    "operations": ["lookup", "lookup", "sum"],
    "answer_type": "number",
    "unit": "ca",
    "answerable": true
  },
  "cited_regions": ["vig_123_r03", "vig_123_c01"],
  "tool_calls": [
    {
      "tool": "crop_and_ask",
      "args": {"image_id": "vig_123", "bbox": [112, 1180, 1540, 1310], "question": "Số ca của TP.HCM là bao nhiêu?"},
      "result": {"region_id": "vig_123_c01", "kind": "table", "bbox": [112, 1180, 1540, 1310], "text": "TP.HCM | 2.567", "origin": "crop"}
    },
    {"tool": "calculate", "args": {"expression": "1234 + 2567"}, "result": {"value": 3801}}
  ],
  "n_rounds": 2,
  "abstained": false,
  "latency_s": 34.2,
  "tokens_in": 5120,
  "tokens_out": 860,
  "cost_usd": 0.0061,
  "error": null
}
```

- Values are illustrative. `plan` is `{}` for systems without a planner (B1, B2). `gold` holds at least one answer.

### 3.5 Reproducibility rules `[course]`

- Every run is defined by a YAML file in `configs/`. `config_hash` is the first 8 hex characters of the SHA-256 of the resolved config.
- Each run writes its output to `results/<exp_id>/<config_hash>.jsonl`. Never overwrite it: a changed config gives a new hash.
- Evidence is cached at `cache/evidence/<prompt_version>/<image_id>.json`. The reasoning step only reads this cache.
- Every system that calls an LLM also writes `results/<exp_id>/<config_hash>.traces.jsonl`: one line per result record, joined on `qid`. Each line is `{"qid": ..., "calls": [{"stage": ..., "messages": [...]}]}`. `stage` is `plan`, `reason` or `answer` (single-pass systems). `messages` holds every message sent to and received from the model, verbatim: system prompt, evidence, assistant turns with tool calls, tool results and the final answer. Traces feed error analysis, the demo trace panel and distillation (C11).
- Traces of course runs are committed with the results. Teacher traces on the train split (T-103) are large and are stored outside git.
- Fixed seed `42` for sampling. Prompts are versioned files in `prompts/`.
- Rationale: course runs become baseline rows in the paper's tables without being rerun.

### 3.6 ID conventions `[course]`

Build IDs with `src/ids.py`; do not format them by hand.

| ID | Format | Example | Notes |
|---|---|---|---|
| `qid` | Dataset `question_id`, unchanged | `101549` | Hand-written sets use a prefix: `d6_01` |
| `image_id`, dataset image | `vig_{file stem}` | `vig_4813` (from `4813.jpg`) | Stem of `images_paths[0]` |
| `image_id`, demo photo | `demo_{name}` | `demo_receipt01` | D4 |
| `image_id`, PDF page | `{doc_id}_p{page:03d}` | `invoice01_p000` | `page` is zero-based; only the UI adds 1 |
| `region_id`, perception | `{image_id}_r{n:02d}` | `vig_123_r03` | `n` starts at 1 within each evidence file |
| `region_id`, crop | `{image_id}_c{n:02d}` | `vig_123_c01` | `n` starts at 1 within each question |

---

## 4. Components

| ID | Component | Description | Owner | Scope |
|---|---|---|---|---|
| C1 | Loader | Image loader; `load_pdf` renders pages with PyMuPDF and extracts the text layer with word coordinates (pixel = point × dpi/72) | A | `[course]` |
| C2 | Perception | Qwen3-VL prompt → evidence JSON (§3.1); schema validation and retry; cache | A | `[course]` |
| C3 | Text-layer merge | For digital PDFs, characters come from the text layer and layout from the VLM; fall back to VLM OCR when the text layer is garbled (high share of invalid characters) | A | `[course]` |
| C4 | NLP utils | Unicode NFC; Vietnamese number parsing ("1.234,5" → 1234.5); diacritic-insensitive fuzzy match | B | `[course]` |
| C5 | Planner | Ultra call 1: question → plan (§3.2) via structured output; validate and retry | B | `[course]` |
| C6 | Reasoner | Ultra tool loop over cached evidence; target matching with C4; `max_rounds = 3`; answer + `cited_regions` | B | `[course]` |
| C7 | Tools | `crop_and_ask`, `calculate` (§3.3) | A (crop), B (calc) | `[course]` |
| C8 | Formatter | Formats the answer by `answer_type` and `unit` to match the benchmark's answer style | B | `[course]` |
| C9 | Eval harness | Runs configs, writes result records, ANLS and test metrics (§6) | A | `[course]` |
| C10 | Demo UI | Artifact page over cached examples (D-15): answer, bbox overlay, trace panel (plan → evidence → crops → calculation), B1 vs B3 toggle | B | `[course]` |
| C11 | Distillation | Trace filtering → SFT data → QLoRA on Qwen3-VL-2B → student inference | A | `[paper]` |
| C12 | Invoice data | XML–PDF pairs and synthetic invoice generator (fill XML → render PDF → add scan noise) | B | `[paper]` |

### 4.1 Systems compared

| ID | System | Scope |
|---|---|---|
| B1 | Qwen3-VL-4B answers directly from the image | `[course]` |
| B2 | Perception → Ultra, single pass (no tools, no verification loop) | `[course]` |
| B3 | Full agent: plan + perception + Ultra + `crop_and_ask` + `calculate` | `[course]` |
| B4 | Distilled Qwen3-VL-2B student, single pass | `[paper]` |
| B5 | B3 with Nano Omni as perception | `[paper]` |

---

## 5. Data

| ID | Source | Size | Use | Scope |
|---|---|---|---|---|
| D1 | [ViInfographicVQA](https://huggingface.co/datasets/VLAI-AIVN/ViInfographicVQA/tree/587be24db1adaeef8e090f0699522cd99af147f8), streamed single-image test | 192 images, 1,374 QA. Course runs a stratified subset of 300 first (`data/splits/course_300.txt`, seed 42), then the full set if time allows | Main results | `[course]` |
| D2 | ViInfographicVQA, multi-image test | 509 images, 218 groups, 636 QA | Multi-image results | `[paper]` (2–3 qualitative demo examples in `[course]`) |
| D3 | ViInfographicVQA train (single + multi) | 18,399 QA | Teacher traces for distillation | `[paper]` |
| D4 | Self-captured photos | 10–15 images (menus, price boards, newspaper infographics); no personal data | Demo, real-world samples | `[course]` |
| D5 | Demo PDFs | 3–5 files (2–3 digital, 1–2 scanned); sample or fake-data invoices only | Demo of the PDF path | `[course]` |
| D6 | Unanswerable set | 20 hand-written questions over D1 images, about content not in the image | Test E-06 | `[course]` |
| D7 | Paraphrase set | 20 D1 questions × 3 paraphrases (Ultra-generated, human-checked) | Test E-07 | `[course]` (optional) |
| D8 | Grounding labels | Hand-annotated answer bboxes for about 200 test questions | Grounding metric | `[paper]` |
| D9 | E-invoices, XML–PDF pairs or synthetic | TBD | Field-extraction evaluation | `[paper]` |

Privacy: real invoices are anonymized before use, never sent through free endpoints, and never published without permission.

---

## 6. Experiments

### 6.1 Metrics

| Metric | Definition | Scope |
|---|---|---|
| ANLS | Benchmark metric (normalized Levenshtein similarity, threshold 0.5), max over gold answers | `[course]` |
| Evidence support rate | Share of answered questions where the answer, or every number used in `calculate`, appears in the text of `cited_regions` (after NFC + number normalization) | `[course]` |
| Masking flip rate | Share of questions where removing the `cited_regions` from evidence changes the answer or causes abstention | `[course]` |
| Abstention rate | On D6: share answered with `answerable: false` | `[course]` |
| Paraphrase consistency | On D7: share of question groups whose 3 normalized answers are identical | `[course]` |
| Arithmetic consistency | Share of numeric answers equal to re-executing the logged `calculate` calls | `[course]` |
| Numeric exact-match | Exact match after Vietnamese number normalization, numeric questions only | `[paper]` |
| Grounding | Share of cited bboxes with IoU ≥ 0.5 against the D8 answer bbox | `[paper]` |
| Cost, latency | `cost_usd`, `latency_s`, `n_rounds` per question | `[course]` |

All results are reported overall and broken down by question type (from `plan.type`, or from benchmark labels if they exist; see §9).

### 6.2 Experiment registry

| ID | What | Data | Systems / setting | Proves | Scope |
|---|---|---|---|---|---|
| E-01 | Direct-answer baseline | D1 | B1 | Reference point | `[course]` |
| E-02 | Single-pass reasoning | D1 | B2 | Value of reasoning without verification | `[course]` |
| E-03 | Full agent | D1 | B3 | Main result | `[course]` |
| E-04 | Evidence support rate | E-03 outputs | — | Answers come from evidence, not guessing | `[course]` |
| E-05 | Evidence masking | 50 answered questions from E-03 | B3 with cited regions removed | The system actually depends on evidence | `[course]` |
| E-06 | Unanswerable questions | D6 | B1, B3 | Understands the limits of the question | `[course]` |
| E-07 | Paraphrase consistency | D7 | B3 | Understands meaning, not surface form | `[course]` optional |
| E-08 | Arithmetic re-execution | E-03 outputs | — | Numeric reasoning is correct | `[course]` optional |
| E-09 | Multi-image | D2 | B1–B3 | Framework helps most on multi-image | `[paper]` |
| E-10 | Ablations | D1 + D2 | B3 without crop / without calculate / without plan | Contribution of each part | `[paper]` |
| E-11 | Perception swap | D1 + D2 | B5 | Robustness to the perception model | `[paper]` |
| E-12 | Distillation | D3 → D1 + D2 | B4 | Small local model can match larger VLMs | `[paper]` |
| E-13 | Numeric exact-match + grounding | D1 + D2 + D8 | B1–B4 | Evaluation beyond ANLS | `[paper]` |
| E-14 | Invoice field extraction | D9 | B1, B3, B4 | Transfer to real documents | `[paper]` |
| E-15 | Error taxonomy | Failures from E-03, E-09 | — | Vietnamese-specific errors (diacritics, numbers, tables) | `[paper]` (20-case qualitative version in `[course]`) |
| E-16 | Perception prompt revision | D1 (gate and fresh images first) | `perc_v1`, `perc_v2`, `perc_v3` evidence; B3 with fixed plans | How evidence quality (chart values, list completeness, summary grounding) drives B3 accuracy | `[paper]` |

Reference points from the ViInfographicVQA paper: best single-image result is Ovis2.5-9B at 71.02 ANLS; best multi-image result is fine-tuned Qwen2.5-VL-7B at 55.47 ANLS.

---

## 7. Repository layout

```
configs/        # one YAML per run
schemas/        # JSON Schemas for §3
prompts/        # versioned prompts (perc_v1.txt, plan_v1.txt, ...)
src/
  loader/       # C1, C3
  perception/   # C2
  nlp/          # C4
  agent/        # C5, C6, C8
  tools/        # C7
  eval/         # C9
  app/          # C10
  distill/      # C11 [paper]
data/
  raw/  splits/  demo/
cache/evidence/
results/<exp_id>/<config_hash>.jsonl
report/  slides/  paper/
SPEC.md  TASKS.md
```

---

## 8. Decision log

Append-only. Changing an interface in §3 requires an entry here.

| ID | Date | Decision | Reason | Rejected alternatives |
|---|---|---|---|---|
| D-01 | 2026-12-08 | Pair Ultra with a VLM; Ultra never sees pixels | Ultra accepts text only | Ultra alone |
| D-02 | 2026-12-08 | Qwen3-VL-4B for perception, 2B as student | In the course's model list; fits T4 in fp16 | 7B+ (too slow on T4) |
| D-03 | 2026-12-08 | Perception runs once per image and is cached | Ablations then cost only LLM tokens | Re-running VLM per question |
| D-04 | 2026-12-08 | Question understanding via an LLM-generated plan, not a trained classifier | Zero labeled data needed; train one only if error analysis demands it | PhoBERT intent classifier |
| D-05 | 2026-12-08 | Arithmetic in Python via `calculate` | Deterministic; LLMs miscompute | LLM mental arithmetic |
| D-06 | 2026-12-08 | Course scope = single-image + demo PDFs; multi-image eval, distillation and invoice data deferred to the paper | Deadline 2026-12-13 | Full scope |
| D-07 | 2026-12-08 | Repo markdown (`SPEC.md` + `TASKS.md`) is the source of truth | Versioned with code; readable by coding agents | GitHub Issues, external docs |
| D-08 | 2026-12-08 | T-002 schema review: (1) failed tool calls are logged with `result: {"error": ...}`; (2) tool logs must carry real `args` and `result`, no empty placeholders; (3) abstain token `<ABSTAIN>`, D6 `gold = ["<ABSTAIN>"]`, `gold` non-empty; (4) ID conventions in §3.6, PDF pages zero-based. Tests in `tests/` | Failed calls are the cases error analysis needs; empty logs break E-04, E-08 and distillation; ANLS needs a gold answer; A and B build the same IDs independently | (1) Drop failed calls; (2) keep `{}` to match the old example; (3) `anls: null` for D6, which every aggregate would need to skip; (4) free-form IDs |
| D-09 | 2026-12-08 | (1) `plan.operations` uses a fixed list of 12 operations plus `other` (§3.2), chosen from 60 `course_300` questions; `images_needed` holds at least one ID. (2) Every LLM run writes verbatim message traces to `<config_hash>.traces.jsonl` (§3.5) | (1) Free-text operations drift ("sum", "add", "total"), which breaks error analysis, ablations and distillation. (2) Distillation needs the reasoning, not only `tool_calls` and `pred`; logging from the first course run avoids reruns | (1) Free text; 8 operations without `other`; non-empty `images_needed` only when answerable (`if/then` conflicts with structured output). (2) A `trace` field in the result record; traces without system prompt and evidence |
| D-10 | 2026-12-08 | API schemas are generated by `to_api_schema` from `schemas/*.schema.json`, which inlines every `$ref` and adds `type` to enums, with no keywords dropped. The planner uses strict `json_schema`. Every model output and every tool argument is validated against the FULL repo schema in Python; on failure, retry at most 2 times with the error appended. Requests set `require_parameters: true` and never send `seed` (§3.3) | T-004 ([summary](results/T-004/summary.md)): cross-file `$ref` is rejected by Fireworks and BaseTen (400) and ignored by DeepInfra; plan constraints are enforced by every provider that supports `response_format` (36/36 plans valid on the first try); tool-argument constraints are not enforced by DeepInfra or BaseTen; `seed` is DeepInfra-only, so with `require_parameters` it would route every call there | Hand-written API schemas; dropping size keywords; `json_object`; pinning one provider |
| D-11 | 2026-12-08 | `plan.operations` holds at most 12 steps (`maxItems: 12`, §3.2) | T-004: when pushed to use an operation outside the enum, constrained decoding made the model repeat `lookup` until `max_tokens`, so the call returned no JSON. With `maxItems: 12`, KT, DeepInfra and Fireworks accept the schema, and KT and Fireworks stop at 12 and 10 steps with valid JSON. The longest of 36 real plans had 5 steps. Such a plan is schema-valid but meaningless, so error analysis should flag plans with many repeated steps | No cap (a looping call wastes up to `max_tokens` and returns nothing); a tighter cap such as 8 (little margin for `multi_hop` questions) |
| D-12 | 2026-12-11 | Focus the course discussion on where perception, crop selection, and reasoning fail. | On the [T-021 gate](results/T-021/summary.md), B3 scored 48.41% mean ANLS and B1 scored 61.86% on the same 50 questions. B3 logged seven errors, including five responses that reached the token limit. | Leading with a B3 improvement claim |
| D-13 | 2026-12-11 | Record the B3 formatter rerun alongside the original gate and use the fresh paired comparison in T-029 to assess the revised system. Continue the error-source analysis. | On the [original 50 questions](results/T-021/summary.md), B3 with T-020 scored 62.80% mean ANLS against 61.86% for B1. The cohort has already been used for error analysis. | Generalizing from the rerun alone |
| D-14 | 2026-12-12 | Course B3 runs (T-024, T-025, T-029, M2) use the complete `perc_v1` cache. T-027 is cut; the perception prompt revision continues as paper task T-109 (E-16). | `perc_v2` covers 35 of the 81 validation images. On 43 paired images it grounds the summary better (5 vs. 43 summary numbers absent from regions) but leaves 68% of chart regions empty (v1: 43%) and loses printed values such as `4.134` (QID 145213). [Comparison](results/T-027/v1_v2_comparison.md) | Finishing the `perc_v2` cache before the deadline; mixing v1 and v2 evidence within a run |
| D-15 | 2026-12-12 | The course demo (C10) is a static artifact page over cached B3 results, not a Gradio app. `src/app/backend.py` stays as the facade that runs B3 and builds the cache; `src.app.export_artifact` writes the page data. Run locally (`npm run dev`), the same page calls `src/app/server.py` for live B3 questions and uploads; on claude.ai it is read-only. With `VVQA_CROP_MODEL_DIR` set on a GPU machine, one shared Qwen3-VL-4B runs `crop_and_ask` and perception for uploads (one GPU call at a time); untested on a real GPU so far. Cut for the course: GPU parts on this laptop, live B1 (only saved E-01 answers are shown). | An artifact page runs in a sandbox that blocks requests to other hosts, so it cannot reach OpenRouter or a local server. 7 examples were run once on cached `perc_v1`/`perc_v2` evidence for under $0.05. [Page](https://claude.ai/artifact/651iNoFKY3J56d9JSSYZzN) | Gradio app with a fake or real backend; a separate Node backend; live Claude answers in the page (a different model and pipeline than B3) |

---

## 9. Open questions

- [x] What is Qwen3-VL's bbox output convention (absolute pixels vs normalized 0–1000)? Convert to absolute pixels in C2.
  - T-003 verified normalized 0–1000 coordinates on the single-image FP16 probe on a Tesla T4. Scale x by the original width divided by 1000 and y by the original height divided by 1000, then round to integer pixels. The raw box `[624, 534, 900, 844]` mapped to `[998, 444, 1440, 702]` on the 1600 × 832 pixel source image, with IoU 0.973 against the known box. [Run observation](results/qwan3_vl_smoke_output/bbox_observation.md), [box overlay](results/qwan3_vl_smoke_output/bbox_overlay.png), [Qwen grounding reference](https://github.com/QwenLM/Qwen3-VL/issues/1708).
- [x] Does ViInfographicVQA ship question-type or answer-source labels? If yes, use them for breakdowns; if no, use `plan.type` and hand-check 50.
  - The pinned `single_test` split labels `answer_source` as `image-span`, `multi-span`, `non-extractive`, or `question-span`. Use these labels for answer-source breakdowns and seed-42 stratification. The 300-question sample has 78, 74, 75, and 73 questions in those groups, respectively. Use `plan.type` with a 50-question hand-check for question-operation breakdowns. The streamed release matches the original annotations on question IDs, answer sources, and image names. [Course split](data/splits/course_300.txt).
- [x] What are Ultra's rate limits and latency on OpenRouter? Pick a concurrency level (start at 8) and confirm the budget.
  - T-004 measured four providers behind OpenRouter: KT, DeepInfra, Fireworks and BaseTen. A planner call took 2.1 s at p50 and 3.0 s at p90 when run sequentially, and 2.1 s at p50 and 4.9 s at p90 at concurrency 8, with no 429 responses. Use concurrency 8. One upstream 429 occurred with `Retry-After: 32`, so callers must retry. A plan costs $0.0009 per question and a tool loop costs $0.0021 per question on the SPEC 3.1 evidence example, so E-03 costs at least $0.91 for 300 questions. Real evidence is longer. The key has a $5 credit limit. With strict `json_schema`, all 36 plans validated against the full schema on the first try. Size keywords and enums without `type` are accepted. The cross-file `$ref` in `crop_and_ask` is rejected by Fireworks and BaseTen with HTTP 400 and silently ignored by DeepInfra, so API schemas must inline every `$ref`. Strict mode is not enforced on tool arguments by DeepInfra or BaseTen, so tool arguments are always validated in Python. Do not send `seed`: only DeepInfra supports it, and with `require_parameters` it would route every call to DeepInfra. [Probe summary](results/T-004/summary.md).
- [ ] Which second model goes in the Part A survey alongside Qwen3-VL: CLIP or BLIP-2?
- [ ] What is the paper's target journal (Q2)? Decide before M5.
