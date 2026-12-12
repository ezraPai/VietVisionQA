# T-029 paired validation

Both paired Kaggle runs are complete. The original gate is the regression set. The fresh set determines the main comparison.

| Cohort | Questions | Source images | Saved B1 ANLS |
| --- | ---: | ---: | ---: |
| Original gate | 50 | 46 | 61.86% |
| Fresh validation | 50 | 35 | 64.65% |

B1 uses the saved E-01 run `abc0e4da`. The bundle contains the matching 100 B1 answers and traces, both frozen question manifests, their answer-source labels, and all 81 validated `perc_v1` evidence files. The images are disjoint across the two cohorts.

B3 baseline uses full `perc_v1`, `plan_v1`, `reason_v2`, T-020 formatting, crop recovery with the stop rule, and `finalize_v1`. The verification arm adds the scope instructions, grounded calculator inputs, and `verify_v1`. It reuses the exact question plans saved by the corresponding B3 baseline, including any planner failures, and computes its own reasoner and crop outputs. The report shows actual spend and the reused planning cost separately.

## Live results

| Cohort | B1 mean ANLS | B3 baseline | B3 with verify |
| --- | ---: | ---: | ---: |
| Original gate | 61.86% | 71.91% | 55.60% |
| Fresh validation | 64.65% | 57.75% | 44.89% |

B3 baseline gained 10.05 percentage points over B1 on the original gate, then scored 6.91 points below B1 on the fresh set. Verification scored below baseline on both sets. On fresh non-extractive questions, B3 baseline scored 56.25% and verification scored 7.14%.

| Cohort | B3 arm | Errors | Abstentions | Textual support among answered | Mean API latency | API spend (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original gate | B3 baseline | 0 | 0 | 33/50 (66.00%) | 14.50 s | 0.39073 |
| Original gate | B3 with verify | 12 | 14 | 24/36 (66.67%) | 14.30 s | 0.46147 |
| Fresh validation | B3 baseline | 0 | 5 | 41/45 (91.11%) | 12.39 s | 0.32474 |
| Fresh validation | B3 with verify | 11 | 17 | 30/33 (90.91%) | 12.67 s | 0.42436 |

Textual support uses the E-04 rule on cited region text or calculation operands. Human source-image review remains a separate check. Verification API totals exclude the shared plan cost, which is listed in the cohort reports.

**M2 B3 choice** Use B3 baseline with full `perc_v1`. B1 leads the held-out comparison. Report the original gate gain and the remaining gap on fresh questions.

**Webapp choice** Use B3 baseline for the live infographic workflow. The demo backend supports the baseline reasoning and finalization settings through `VVQA_B3_CONFIG`. From the project folder on the demo branch, run the local API with these settings while the Vite page is running.

```powershell
$env:VVQA_B3_CONFIG = "results/T-029/configs/fresh_validation_baseline.yaml"
$env:VVQA_EVIDENCE = "perc_v1"
.\.venv\Scripts\python.exe -m src.app.server
```

The current demo uses cached evidence and a Crop & Ask stub. The T-029 measurements include real Qwen crops on Kaggle.

**Paper reference** Keep B3 + verify with `verify_v1` as the verification baseline for the [paper roadmap](../../paper/roadmap.md).

[Original gate](original_gate.md) · [Fresh validation](fresh_validation.md) · [Paired predictions](comparison.csv) · [Textual support check](evidence_support.csv) · [Run manifest](run_manifest.json)

## Kaggle

1. Upload `vietvisionqa-paired-validation.ipynb` and attach `vietvisionqa-paired-validation.zip` as a Dataset. Attach Qwen3-VL-4B-Instruct or enable the checkpoint download in Cell 1. Select GPU T4 x2, enable Internet, and enable the `OPENROUTER_API_KEY` secret.
2. Run Cells 1 through 6. Run the original-gate baseline and then its verification in Cells 7 and 8. Run the fresh baseline and verification in Cells 9 and 10 with the same settings. Each invocation uses the spending cap set in its run cell.
3. Run Cell 11 to export `vietvisionqa-paired-validation-results.zip`. It contains the separate cohort reports, per-question comparison CSV, result and trace pairs, resolved YAML files, and available checkpoints. To resume, attach the results ZIP and set `RESUME_SOURCE` in Cell 1.

The reports include paired ANLS, answer-source breakdowns, wins and losses, errors, abstentions, crop calls, latency, and cost. The CSV includes cited text, crop bounds, verifier decisions, and columns for reviewing evidence support. Confirm whether cited evidence actually answers the question during that review.

The saved B1 rows and evidence were validated offline. The notebook completed all four B3 paths, shared-plan reuse, checkpoint resume, and export with scripted model replies. The four live result and trace pairs were validated against the frozen question IDs, B1 gold answers, saved shared plans, and run configuration hashes.

[Shared B3 configuration](../../configs/paired_validation.yaml) · [B1 source run](../E-01/abc0e4da.jsonl) · [Frozen fresh set](../T-028/summary.md)
