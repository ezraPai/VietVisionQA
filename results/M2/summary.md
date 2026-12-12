# M2 course evaluation

The Kaggle export contains completed B2 and B3 runs on the frozen 300-question benchmark, the 50-question masking replay, and both 20-question D6 runs. B3 uses the T-029 baseline with the full perc_v1 cache.

## Course benchmark

| System | Run | Questions | Mean ANLS | Errors | Abstentions |
| --- | --- | ---: | ---: | ---: | ---: |
| B1 direct answer | [E-01 / abc0e4da](../E-01/abc0e4da.jsonl) | 300 | 61.16% | 0 | 0 |
| B2 single pass | [E-02 / 2d52c5ea](../E-02/2d52c5ea.jsonl) | 300 | 37.69% | 10 | 43 |
| B3 baseline | [E-03 / c75587c2](../E-03/c75587c2.jsonl) | 300 | 67.61% | 3 | 12 |

B3 improved on B1 by 6.45 percentage points. B2 had ten responses reach its output token limit. Three B3 answer-only fallbacks reached their token limit and were also counted as abstentions. [Question-type breakdown](reports/baseline/question_type_breakdown.md)

## Evidence and abstention

| Experiment | Result | Report |
| --- | --- | --- |
| E-04 textual evidence support | 75.35% (217/288 answered). The denominator excludes 12 abstentions. | [Evidence support](reports/baseline/evidence_support.md) |
| E-05 evidence masking | 90.00% (45/50 normalized answers changed), including 24 replays that abstained. | [Masking replay](reports/baseline/masking_summary.md) |
| E-06 unanswerable questions | B1 abstained on 15/20 (75.00%) and B3 on 19/20 (95.00%). Both runs had zero errors. | [D6 abstention](reports/baseline/unanswerable_results.md) |

E-04 checks whether the answer text or calculation operands appear in cited evidence. E-05 removes cached regions overlapping the cited boxes, clears the summary, and masks the cited pixels before any new crop. D6 results are reported separately from the 300-question benchmark.

## Review status

- T-036 has a scored breakdown by B3 plan type and a 50-question audit sheet. The manual audit is pending. [Audit CSV](reports/baseline/question_type_review_50.csv)
- T-037 has a fixed sample of 20 of the 166 B3 rows with ANLS below 1. The failure labels and three final figures are pending. [Image and bbox review](reports/baseline/error_review.html) · [Review CSV](reports/baseline/error_review_20.csv)

The [run manifest](reports/baseline/run_manifest.json) lists all five imported run hashes. Configurations are in [configs](configs/), and the SQLite checkpoints are in the Git-ignored results/.checkpoints directory.

## Kaggle

1. Upload `vietvisionqa-course-evaluation.ipynb`. Attach `vietvisionqa-course-evaluation.zip` as a Dataset. Select GPU T4 x2, turn on Internet, attach the Qwen3-VL-4B-Instruct checkpoint, and enable the `OPENROUTER_API_KEY` secret for paid runs.
2. Run Cells 1 through 5. Cell 1 defaults to `B3_VARIANT = "baseline"`, the selected T-029 configuration. Check that Cell 3 validates the 300 benchmark questions, 148 cached images, and 20 D6 questions.
3. In Cells 6 through 10, enable the runs you are ready to start and set each required spending cap. The masking replay uses the completed E-03 result pair. Set `BATCH_LIMIT` in Cell 5 to split an invocation into smaller batches.
4. Cell 11 exports `vietvisionqa-course-evaluation-results.zip` with the completed results, traces, reports, and checkpoints. Attach a prior export and set `RESUME_SOURCE` to resume. The same cell can export three reviewed failure figures when `FIGURE_QIDS` is set.

5. Cell 12 visualizes paired saved scores and lets you inspect a question on the original image. The view includes cited boxes, requested and returned crops, and the masked image when that question has an E-05 result.

Use the precise original images when reviewing the D6 fixtures or the error samples.

[D6 questions and missing facts](../../data/splits/unanswerable_20.json) · [T-029 decision](../T-029/summary.md) · [B1 source run](../E-01/abc0e4da.jsonl) · [Experiment definitions](../../SPEC.md#6-experiments)
