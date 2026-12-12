# Fresh Validation

| Answer source | Questions | B1 ANLS | B3 baseline ANLS | B3 with verify ANLS |
| --- | ---: | ---: | ---: | ---: |
| Overall | 50 | 64.65% | 57.75% | 44.89% |
| image-span | 14 | 73.54% | 67.78% | 68.05% |
| multi-span | 10 | 54.30% | 41.49% | 37.60% |
| non-extractive | 14 | 47.14% | 56.25% | 7.14% |
| question-span | 12 | 83.33% | 61.32% | 67.99% |

| Comparison | Delta (pp) | Wins | Ties | Losses |
| --- | ---: | ---: | ---: | ---: |
| B3 baseline vs. B1 | -6.91 | 8 | 28 | 14 |
| B3 with verify vs. B1 | -19.76 | 6 | 25 | 19 |
| B3 with verify vs. B3 baseline | -12.85 | 4 | 34 | 12 |

| Arm | Errors | Abstentions | Crop calls | Mean latency (s) | API USD | Shared planner USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 0 | 0 | 0 | 3.24 | 0.00000 | 0.00000 |
| B3 baseline | 0 | 5 | 20 | 12.39 | 0.32474 | 0.00000 |
| B3 with verify | 11 | 17 | 18 | 12.67 | 0.42436 | 0.06263 |

Review the cited evidence and the source images in the CSV to assess support. Resolvable citations and the verifier's verdict are recorded separately from human evidence review.

Verification API totals exclude planning reused from B3 baseline. The shared planner column shows that cost separately. B1 uses saved results.
