# TASKS

Companion to `SPEC.md`. One table per milestone. M0–M3 = course (deadline **Sun 2026-12-13**). M4–M5 = paper.

**Owners:**
- **A**: perception, PDF, evaluation, distillation
- **B**: reasoning agent, tools, NLP utils, demo UI

Fill in names here: A = ______, B = ______.

**Status values:** `todo` · `doing` · `done` · `cut`

**Rules:**
- Update the status in the same commit as the work. Commit messages start with the task ID: `T-015: add tool loop`.
- A task is done only when its "Done when" is true.
- New tasks get the next free ID in their milestone. Never reuse an ID.
- Anything that changes `SPEC.md` §3 (interfaces) needs a decision-log entry first.
- `[course]` tasks may be `cut` if time runs out; record the cut in SPEC §8.

---

## M0 — Setup and freeze interfaces · Tue 2026-12-08 `[course]`

| ID | Task | Owner | Depends | Due | Status | Done when |
|---|---|---|---|---|---|---|
| T-001 | Create repo with SPEC §7 layout, `requirements.txt`, README | A | — | Tue 8 | done | Both can clone and run `python -m src.smoke` |
| T-002 | Write JSON Schemas for evidence, plan, tools, result record (SPEC §3) | A + B | — | Tue 8 | done | Files in `schemas/`, reviewed by both; interfaces frozen |
| T-003 | Kaggle notebook: load Qwen3-VL-4B in fp16, run one image, record bbox convention | A | T-001 | Tue 8 | done | One evidence JSON produced; SPEC §9 bbox question answered |
| T-004 | OpenRouter key; test Ultra with tool calling + structured output; measure latency | B | — | Tue 8 | done | Script returns a valid plan JSON and one tool call; latency noted in SPEC §9 |
| T-005 | Stream ViInfographicVQA, inspect fields, build `course_300` stratified split (seed 42) | A | T-001 | Wed 9 | done | `data/splits/course_300.txt` committed; label question answered in SPEC §9 |

## M1 — Core pipeline · Wed 2026-12-09 → Fri 2026-12-11 `[course]`

| ID | Task | Owner | Depends | Due | Status | Done when |
|---|---|---|---|---|---|---|
| T-010 | Perception prompt `perc_v1` + parser + schema validation/retry (C2) | A | T-002, T-003 | Wed 9 | done | Accepted 9 of 10 sample images with valid evidence. Skipped `vig_15294` after repeated JSON parse failures. [Evidence review](results/t010_review.html). |
| T-011 | Run perception on all 192 single-image test images, cache | A | T-010 | Wed 9 | done | 192 files in `cache/evidence/perc_v1/` |
| T-012 | B1 direct-answer baseline on `course_300` (E-01) | A | T-005 | Wed 9 (night) | done | `results/E-01/*.jsonl` with 300 lines |
| T-013 | NLP utils: NFC, Vietnamese number parse, diacritic-insensitive fuzzy match (C4) | B | — | Wed 9 | done | Unit tests pass ("1.234,5" → 1234.5; "Ha Noi" matches "Hà Nội") |
| T-014 | Planner `plan_v1` with structured output + validation (C5) | B | T-002, T-004 | Wed 9 | done | Valid plans for 20 sample questions |
| T-015 | `calculate` safe AST evaluator (C7) | B | — | Wed 9 | done | Unit tests pass; rejects non-arithmetic input |
| T-016 | Reasoner tool loop over cached evidence, `max_rounds = 3`, cites regions (C6) | B | T-013, T-014, T-015 | Thu 10 | done | 20 answers on real `perc_v1` evidence: 18 answered, 2 `<ABSTAIN>`, all 18 with valid `cited_regions`. `reason_v2` is the better prompt (shorter answers, no error after a failed crop). `crop_and_ask` was a stub (T-017 pending): the model asked for a crop on 5 of 20 questions. Needs `max_tokens` 8192 (one question hit the 4096 cap). [Summary](results/T-016/summary.md). |
| T-017 | `crop_and_ask` for images and PDFs (C7) | A | T-010 | Thu 10 | done | Returns a `crop` region for a given bbox; PDF path re-renders at 400 dpi. Kaggle run on the 5 archived T-016 crop requests: 3 returned a valid `origin: crop` region (1 correct, 1 cut short by the bbox, 1 misread column). In the other 2, Ultra's bbox missed the answer and the tool returned an error instead of inventing text. PDF fixture re-rendered at 400 DPI and read correctly. B3 replay of the same 6 plans with the real tool: rough match 0/6 → 2/6 (101552, 109934, both citing their `_c01` crop), $0.071. Of the 4 remaining failures, 3 are wrong bboxes chosen by Ultra and 1 is a misread column; 11093 hit `max_tokens` 8192 after a failed crop. [Summary](results/T-017/summary.md). |
| T-018 | `load_pdf` + text-layer merge + garbled-text fallback (C1, C3) | A | T-010 | Thu 10 | done | Digital and scanned invoice evidence validated. Both totals were 1.250.000 VND and both 400 DPI crop checks passed. [Checks](results/T-018/checks.json). |
| T-019 | Eval harness: configs, `config_hash`, result writer, ANLS (C9) | A | T-002 | Thu 10 | done | Stable output paths and resume verified for B1 and B3. Five hand-calculated ANLS scores matched. Saved E-01 run verified at 61.16% mean ANLS. |
| T-020 | Formatter by `answer_type` / `unit` (C8) | B | T-016 | Thu 10 | done | `src/agent/formatter.py`, deterministic, no API call, rules from the train split (400-answer stratified sample, counts over all 12,521 in [style_notes.md](results/T-020/style_notes.md)): a computed answer (plan has an arithmetic operation) is a bare number; a looked-up number keeps its unit; decimal comma; numeric lists without labels. Offline ANLS, before → after: T-016 dev 0.414 → 0.493 (numeric 0.399 → 0.596, non-numeric unchanged), T-017 0.306 → 0.306; no answer of 26 got worse. `reason_run` writes `pred` next to `pred_raw`. [Summary](results/T-020/summary.md). |
| T-021 | **Gate:** B3 vs B1 on 50 QA | A + B | T-012, T-016, T-019 | Thu 10 (evening) | done | On the same 50 questions, B1 scored 61.86% mean ANLS, original B3 scored 48.41%, and B3 with T-020 scored 62.80% (+0.95 pp vs. B1). The fresh-set comparison is tracked in T-029 (SPEC D-13). [Gate summary](results/T-021/summary.md) · [B3 improvement plan](results/T-021/b3_improvement_plan.md). |
| T-022 | Crop bbox recovery and Kaggle GPU smoke test | A | T-017 | Fri 11 | done | The same Kaggle GPU setup returned a valid crop for 147131. The text differed from the expected answer. All six T-017 plans returned a crop. The fixed probes recovered the full label for 109934, the eight year labels for 11093, and the dollar sign for 10618. QID 106764 still selected the wrong panel. [Replay results](results/T-022-T-023/summary.md). |
| T-023 | Stop rule after a failed crop | A | T-017 | Fri 11 | done | The injected CUDA out-of-memory replay of 92057 made one crop attempt and one answer-only request, then abstained. All six paid questions completed without hitting the token limit. QID 11093 finished at the 8192-token setting and T-020 formatted the answer to 8. [Replay results](results/T-022-T-023/summary.md). |
| T-024 | B3 finalization for first-call truncation and unexpected tool requests at the final step | B | T-016, T-021, T-023 | Fri 11 | done | Replay the five formatter-run truncations (`130531`, `49109`, `63799`, `79661`, `79662)). Keep the original truncation `90617` and late tool requests `114904` and `44192` as regressions. The bounded answer-only step (`finalize_v1`, off by default; `--finalize`/`finalize_max_tokens: 8192`) left all 13 replay records with a grounded answer or an explicit `<ABSTAIN>`. It fired on 4 questions and recovered 3 (79661, 63799, 44192; ANLS 0.66, 0.55, 0.71). 130531 abstained with `finalize: length` at 4096 and 8192 tokens. The fallback cost $0.028-$0.041 per run and the model still reasons through it. Neither `reasoning.max_tokens` nor `effort` was shown to be honoured, so neither is sent. Only 3 of the 6 truncations repeated, and a tool request at the final step was seen once (44192, recorded crop results replayed without a GPU). Total spend $0.235. [Replay results](results/T-024/summary.md). |
| T-025 | Select evidence by plan targets and expected answer scope | B | T-014, T-021, T-028 | Fri 11 | done | `evidence_selection: targets_v1` (YAML key in the config hash, `--evidence-selection`; off by default, no-selection prompt byte-identical). Offline on 70 development cases: 7 prompts shortened, 2.3% of prompt tokens saved (median full prompt is only 2,034 tokens), 0 gold items lost (125/125, incl. all 18 multi-span and range questions), cited regions of all 47 correct answers kept. The large E-03 `tokens_in` (112145, 92057, 66173) come from resent reasoning, not evidence. Paid replay of 25 gate questions, crop stub in both arms, $0.536: ANLS 0.461 full vs. 0.487 selected (4 wins / 3 losses / 18 ties); 18 pairs with identical prompts differed on 5, so the result is within noise. Multi-span 0.541 → 0.437 (49109 abstained after `finalize: length`). **Recommendation for T-029: do not adopt.** [Summary](results/T-025/summary.md). |
| T-026 | Verify full-panel coverage, requested spans, and arithmetic operands before answering | A + B | T-015, T-022, T-025 | Fri 11 | doing | `verify_v1` scored 41.40% mean ANLS versus 64.13% for full `perc_v1` baseline on four shared development cases. The count abstention caused the main loss. Source review confirmed the full temperature range and the mislabeled mortality operands. The updated `verify_v1.txt` is ready for a separate replay. [Verification and replay](results/T-026/summary.md). |
| T-027 | Compare `perc_v1` and `perc_v2` evidence on difficult development images | A | T-011, T-021, T-028 | Fri 11 | cut | The paired development review is complete. Verified `perc_v2` coverage is 35/81 images (23/46 original gate and 12/35 fresh). On 43 paired images, v2 grounds its summary better but leaves 68% of chart regions empty (v1: 43%). Course runs stay on `perc_v1`; the prompt revision moves to T-109 (SPEC D-14). [Evidence review and coverage](results/T-027/summary.md) · [v1 vs. v2 comparison](results/T-027/v1_v2_comparison.md). |
| T-028 | Freeze a fresh paired validation set before B3 tuning | A | T-021 | Fri 11 | done | 50 seed-42 questions on 35 images with matching saved B1 results. Sampled by answer source after excluding the recorded gate, development and review images. [Frozen split and audit](results/T-028/summary.md). |
| T-029 | Validate the revised B3 against B1 before the full M2 evaluation | A + B | T-020, T-022–T-028 | Fri 11 | done | Imported both three-way comparisons. Original gate ANLS was 61.86% B1, 71.91% B3 baseline, and 55.60% B3 with verification. Fresh ANLS was 64.65%, 57.75%, and 44.89%. Selected B3 baseline for M2 and the webapp. Kept B3 + verify as the [paper verification baseline](paper/roadmap.md). [Results and decision](results/T-029/summary.md). |

## M2 — Evaluation and demo · Fri 2026-12-11 → Sat 2026-12-12 `[course]`

| ID | Task | Owner | Depends | Due | Status | Done when |
|---|---|---|---|---|---|---|
| T-030 | Run E-02 (B2) and E-03 (B3) on `course_300`, concurrency ~8 | A | T-029 | Fri 11 | doing | Prepared E-02 and E-03 for all 300 questions with resumable results and up to eight concurrent questions. Select the B3 arm after T-029. Both 300-row runs are pending. [Evaluation setup](results/M2/summary.md). |
| T-031 | E-04 evidence support rate | A | T-030 | Fri 11 | doing | E-04 support report prepared. Compute cited text and operand support from the completed E-03 result. [Evaluation setup](results/M2/summary.md). |
| T-032 | E-05 evidence masking on 50 questions | A | T-030 | Fri 11 | doing | Prepared a reproducible 50-question E-05 replay with cited boxes removed from cache and source pixels. Live flip-rate result pending. [Evaluation setup](results/M2/summary.md). |
| T-033 | Write D6 (20 unanswerable questions); run E-06 on B1 and B3 | B | T-016 | Fri 11 | doing | Wrote and source-checked 20 unanswerable questions over five D1 images. E-06 B1 and B3 runs and abstention rates pending. [Evaluation setup](results/M2/summary.md). |
| T-034 | E-07 paraphrase consistency (D7) — optional | B | T-030 | Sat 12 | cut | Consistency in results table, or `cut` |
| T-035 | E-08 arithmetic re-execution — optional | A | T-030 | Sat 12 | cut | Consistency in results table, or `cut` |
| T-036 | Results table broken down by question type | A | T-030 | Sat 12 | doing | Prepared paired B1/B2/B3 tables by B3 plan type and a 50-question type review sheet. Full results and manual checks pending. [Evaluation setup](results/M2/summary.md). |
| T-037 | Error analysis: 20 failures, labelled perception vs reasoning (E-15 lite) | A | T-030 | Sat 12 | doing | Prepared the 20-failure sample, source-image and bbox review page, taxonomy table, and three-figure exporter. Root-cause labels and final figures pending. [Evaluation setup](results/M2/summary.md). |
| T-038 | Full 1,374-QA run — optional | A | T-030 | Sat 12 | cut | Full-set numbers, or `cut` |
| T-040 | Gradio app: upload image/PDF + question → answer + bbox overlay (C10) | B | T-016, T-018 | Fri 11 | done | Runs locally on 3 examples Done as an artifact page over 7 cached examples, not Gradio (SPEC D-15): [page](https://claude.ai/artifact/651iNoFKY3J56d9JSSYZzN). `npm run dev` adds live B3 questions and uploads through `src/app/server.py`; with `VVQA_CROP_MODEL_DIR` and `USE_HUB_KERNELS=NO` it also runs perception for uploads and `crop_and_ask` on a local GPU (checked on an RTX 5060 Ti); B3 uses `configs/demo_b3.yaml`, the T-029 baseline. |
| T-041 | Trace panel: plan → evidence → crops → calculation | B | T-040 | Fri 11 | done | Trace visible for a numeric question Trace shows plan, evidence, crops (unused) and calculation; `demo_sum` runs `calculate` (`19 + 28 = 47`). |
| T-042 | B1 vs B3 comparison toggle | B | T-040 | Sat 12 | done | Same question shows both answers side by side Toggle shows B3 and B1 side by side; B1 comes from saved E-01 answers, so 3 of 7 examples have it. |
| T-043 | Collect D4 (10–15 photos), D5 (3–5 PDFs), 2–3 multi-image examples; cache 5–6 demo outputs | B | T-040 | Sat 12 | doing | Files in `data/demo/`; cached outputs load instantly in the app 7 examples cached in `data/demo/examples/` (4 dataset images, 2 invoice PDFs, 1 abstention). Still open: D4 photos and multi-image examples (need Kaggle perception). |

## M3 — Report, slides, submission · Thu 2026-12-10 → Sun 2026-12-13 `[course]`

| ID | Task | Owner | Depends | Due | Status | Done when |
|---|---|---|---|---|---|---|
| T-050 | Part A: multimodal learning, VLM overview, survey of ≥ 2 models (Qwen3-VL + CLIP or BLIP-2) | B | — | Fri 11 | todo | Draft section in `report/` |
| T-051 | Part B: Qwen3-VL deep-dive — architecture diagram, data flow, vision encoder / LLM / connector / alignment, training overview | A | — | Fri 11 | todo | Draft section with diagram |
| T-052 | Part C: system design (from SPEC §3–4), data (SPEC §5), results and tests (SPEC §6), demo screenshots | A + B | T-036, T-037, T-041 | Sat 12 | todo | Draft section with all tables and figures |
| T-053 | Slides, including a roadmap slide (course → paper: multi-image, distillation, grounding) | B | T-052 | Sat 12 | todo | Full deck |
| T-054 | Final review, export report PDF, package source code + demo, submit | A + B | T-050–T-053 | Sun 13 | todo | Submitted |

## M4 — Paper experiments `[paper]` · dates TBD

| ID | Task | Owner | Depends | Due | Status | Done when |
|---|---|---|---|---|---|---|
| T-100 | Run perception on the multi-image test set; run E-09 (B1–B3) | A | M3 | TBD | todo | Multi-image results table |
| T-101 | Ablations E-10: no crop, no calculate, no plan | B | T-100 | TBD | todo | Ablation table |
| T-102 | Nano Omni perception swap E-11 (B5) | B | T-100 | TBD | todo | Results row for B5 |
| T-103 | Run teacher B3 on the train split; cost estimate first | A | M3 | TBD | todo | Traces for D3 saved |
| T-104 | Trace filtering + SFT data build | A | T-103 | TBD | todo | SFT dataset with documented filter criteria |
| T-105 | QLoRA Qwen3-VL-2B student on Kaggle T4; evaluate as B4 (E-12) | A | T-104 | TBD | todo | B4 rows for single + multi-image |
| T-106 | Annotate D8 (about 200 answer bboxes); grounding + numeric exact-match (E-13) | A + B | T-100 | TBD | todo | Metrics for B1–B4 |
| T-107 | Invoice data D9: XML–PDF pairs and/or synthetic generator; run E-14 | B | M3 | TBD | todo | Field-extraction results |
| T-108 | Full error taxonomy E-15 | A + B | T-100, T-105 | TBD | todo | Taxonomy table with counts |
| T-109 | Revise the perception prompt as `perc_v3` and run E-16 | A | T-027, M3 | TBD | todo | `perc_v3` keeps the v2 gains (summary numbers present in regions, correct names) and fixes the v2 regressions: printed chart value labels kept (empty chart regions at or below the v1 rate of 43%), list prefixes kept (`Phường`, `TP.`, `TX.`), summary numbers as printed and summary in Vietnamese. Evidence for v1, v2 and v3 on the same images, including all 23 multi-span questions of the gate and fresh sets. Comparison script committed under `src/`. Report gold coverage by `answer_source`, empty chart regions, numbers found only in one version, and B3 ANLS with fixed plans. Tile-boundary losses (90617, 92057) reported separately. [Starting point](results/T-027/v1_v2_comparison.md). |

## M5 — Paper writing `[paper]` · dates TBD

| ID | Task | Owner | Depends | Due | Status | Done when |
|---|---|---|---|---|---|---|
| T-150 | Choose target journal; note format and page limits | A + B | — | TBD | todo | Recorded in SPEC §9 |
| T-151 | Draft Method from SPEC §3–4 and the decision log | B | M4 | TBD | todo | Draft section |
| T-152 | Draft Experiments + Analysis from SPEC §6 results | A | M4 | TBD | todo | Draft section |
| T-153 | Intro, Related work, Conclusion, Limitations | A + B | T-151, T-152 | TBD | todo | Full draft |
| T-154 | Release code, configs and result files | A | T-153 | TBD | todo | Public repo matches the paper's tables |
