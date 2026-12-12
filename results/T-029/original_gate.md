# Original Gate

| Answer source | Questions | B1 ANLS | B3 baseline ANLS | B3 with verify ANLS |
| --- | ---: | ---: | ---: | ---: |
| Overall | 50 | 61.86% | 71.91% | 55.60% |
| image-span | 12 | 63.29% | 77.84% | 72.74% |
| multi-span | 13 | 50.16% | 66.28% | 26.96% |
| non-extractive | 12 | 65.46% | 70.83% | 45.83% |
| question-span | 13 | 68.91% | 73.08% | 77.43% |

| Comparison | Delta (pp) | Wins | Ties | Losses |
| --- | ---: | ---: | ---: | ---: |
| B3 baseline vs. B1 | +10.05 | 14 | 27 | 9 |
| B3 with verify vs. B1 | -6.26 | 8 | 30 | 12 |
| B3 with verify vs. B3 baseline | -16.31 | 4 | 32 | 14 |

| Arm | Errors | Abstentions | Crop calls | Mean latency (s) | API USD | Shared planner USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 0 | 0 | 0 | 3.43 | 0.00000 | 0.00000 |
| B3 baseline | 0 | 0 | 18 | 14.50 | 0.39073 | 0.00000 |
| B3 with verify | 12 | 14 | 20 | 14.30 | 0.46147 | 0.04923 |

Review the cited evidence and the source images in the CSV to assess support. Resolvable citations and the verifier's verdict are recorded separately from human evidence review.

Verification API totals exclude planning reused from B3 baseline. The shared planner column shows that cost separately. B1 uses saved results.
