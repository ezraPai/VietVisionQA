# M2 course evaluation setup

Use the saved B1 run `abc0e4da` for the 300-question benchmark. The bundle includes its 300 results and traces, all 148 `perc_v1` images needed by the run, and the separate 20 D6 questions. The resolved B3 config uses the arm selected after T-029.

| Task | Prepared path | Live or review work |
| --- | --- | --- |
| T-030 | E-02 single-pass B2 and E-03 B3 with resumable JSONL and SQLite checkpoints. OpenRouter question concurrency defaults to eight in the notebook. GPU crop calls are serial. | Run B2 and the selected B3 arm for 300 questions. |
| T-031 | E-04 normalizes answer text and numbers, then checks the actual cited text or calculation inputs. It resolves both cached and crop regions. | Generate evidence support from completed E-03. |
| T-032 | E-05 selects 50 answered E-03 questions with resolvable citations using seed 42. The original plans are reused. | Run the masked replay and report the answer flip rate with the evaluable denominator. |
| T-033 | D6 contains 20 authored questions across five original infographics. Each record includes the missing fact and a `<ABSTAIN>` target. | Run E-06 on B1 and the selected B3 arm. Report abstentions and errors separately from course_300. |
| T-036 | Paired B1, B2, and B3 table using the same B3 plan type for each question. A seed-42 audit CSV supports a 50-question manual check. | Review the suggested plan types and record agreement. |
| T-037 | Seed-42 sample of 20 B3 answers with ANLS below 1, source image and citation overlays, and a CSV for reviewing perception and reasoning failures. | Fill category, failure stage, and notes. Select three reviewed IDs to export PNGs. |

E-04 reports textual grounding for answered questions. The denominator excludes empty answers and abstentions. E-05 removes cached regions overlapping the cited boxes, clears the summary so it cannot reveal the masked text, and paints the cited boxes on the local image before any new Qwen crop. The measured treatment includes summary removal. Empty replay outputs are reported separately.

## Kaggle

1. Upload `vietvisionqa-course-evaluation.ipynb`. Attach `vietvisionqa-course-evaluation.zip` as a Dataset. Select GPU T4 x2, turn on Internet, attach the Qwen3-VL-4B-Instruct checkpoint, and enable the `OPENROUTER_API_KEY` secret for paid runs.
2. Run the setup cells. E-02 and B1 on D6 can start while T-029 is running. After choosing the T-029 arm, set `B3_VARIANT` to `"baseline"` or `"verification"` in Cell 1 and rerun setup.
3. In Cells 6 through 10, enable the runs you are ready to start and set each required spending cap. The masking replay uses the completed E-03 result pair. Set `BATCH_LIMIT` in Cell 5 to split an invocation into smaller batches.
4. Cell 11 exports `vietvisionqa-course-evaluation-results.zip` with the completed results, traces, reports, and checkpoints. Attach a prior export and set `RESUME_SOURCE` to resume. The same cell can export three reviewed failure figures when `FIGURE_QIDS` is set.

Use the precise original images when reviewing the D6 fixtures or the error samples.

[D6 questions and missing facts](../../data/splits/unanswerable_20.json) · [T-029 setup](../T-029/summary.md) · [B1 source run](../E-01/abc0e4da.jsonl) · [Experiment definitions](../../SPEC.md#6-experiments)
