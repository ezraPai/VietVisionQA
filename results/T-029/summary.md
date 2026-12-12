# T-029 paired validation

The Kaggle setup is ready for the live runs. The original gate is the regression set. The fresh set is the paired comparison used for the M2 decision.

| Cohort | Questions | Source images | Saved B1 ANLS |
| --- | ---: | ---: | ---: |
| Original gate | 50 | 46 | 61.86% |
| Fresh validation | 50 | 35 | 64.65% |

B1 uses the saved E-01 run `abc0e4da`. The bundle contains the matching 100 B1 answers and traces, both frozen question manifests, their answer-source labels, and all 81 validated `perc_v1` evidence files. The images are disjoint across the two cohorts.

B3 baseline uses full `perc_v1`, `plan_v1`, `reason_v2`, T-020 formatting, crop recovery with the stop rule, and `finalize_v1`. The verification arm adds the scope instructions, grounded calculator inputs, and `verify_v1`. It reuses the exact question plans saved by the corresponding B3 baseline, including any planner failures, and computes its own reasoner and crop outputs. The report shows actual spend and the reused planning cost separately.

## Kaggle

1. Upload `vietvisionqa-paired-validation.ipynb` and attach `vietvisionqa-paired-validation.zip` as a Dataset. Attach Qwen3-VL-4B-Instruct or enable the checkpoint download in Cell 1. Select GPU T4 x2, enable Internet, and enable the `OPENROUTER_API_KEY` secret.
2. Run Cells 1 through 6. Run the original-gate baseline and then its verification in Cells 7 and 8. Run the fresh baseline and verification in Cells 9 and 10 with the same settings. Each invocation uses the spending cap set in its run cell.
3. Run Cell 11 to export `vietvisionqa-paired-validation-results.zip`. It contains the separate cohort reports, per-question comparison CSV, result and trace pairs, resolved YAML files, and available checkpoints. To resume, attach the results ZIP and set `RESUME_SOURCE` in Cell 1.

The reports include paired ANLS, answer-source breakdowns, wins and losses, errors, abstentions, crop calls, latency, and cost. The CSV includes cited text, crop bounds, verifier decisions, and columns for reviewing evidence support. Confirm whether cited evidence actually answers the question during that review.

The saved B1 rows and evidence were validated offline. The notebook completed all four B3 paths, shared-plan reuse, checkpoint resume, and export with scripted model replies. The live B3 scores and M2 decision are pending.

[Shared B3 configuration](../../configs/paired_validation.yaml) ? [B1 source run](../E-01/abc0e4da.jsonl) ? [Frozen fresh set](../T-028/summary.md)
