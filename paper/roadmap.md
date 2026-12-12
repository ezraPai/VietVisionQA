# VietVisionQA paper roadmap

## Verification reference

Use the frozen T-029 **B3 + verify** arm as the reference for later verification work. It uses full `perc_v1` evidence, the same saved plans as B3 baseline, scope instructions, grounded calculator inputs, and `verify_v1`.

| Cohort | Run | Mean ANLS | Abstentions |
| --- | --- | ---: | ---: |
| Original 50 regression questions | `c54ac24c` | 55.60% | 14/50 |
| Fresh 50 validation questions | `e60c144c` | 44.89% | 17/50 |

Compare changes on matched questions and report ANLS, evidence support, abstentions, errors, latency, and cost together. The original gate served as a regression check. The fresh cohort provides the held-out course result.

[Resolved verification config](../results/T-029/configs/fresh_validation_verification.yaml) · [T-029 results and run manifest](../results/T-029/summary.md) · [Paper experiment tracker](../TASKS.md#m4--paper-experiments-paper--dates-tbd)
