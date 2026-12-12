# T-028 fresh paired validation split

Froze **50 questions across 35 images** from `course_300`. All 50 have validated B1 results and matching source images in run `abc0e4da`.

Dataset VLAI-AIVN/ViInfographicVQA, split `single_test`, revision `587be24db1adaeef8e090f0699522cd99af147f8`. The sample uses seed 42 and the proportional `answer_source` allocation already used for the course split. The sampler used question IDs, image filenames and answer-source labels.

| Answer source | Eligible questions | Frozen questions |
| --- | ---: | ---: |
| image-span | 31 | 14 |
| multi-span | 22 | 10 |
| non-extractive | 31 | 14 |
| question-span | 25 | 12 |
| Total | 109 | 50 |

Excluded **81 distinct images** before sampling. Exclusions apply to every question on an image.

| Source | Images excluded by source |
| --- | ---: |
| T-004 planner probes | 33 |
| T-010 and perception v2 review | 10 |
| T-014 planner development | 10 |
| T-016 reasoner development | 10 |
| T-017 crop development | 6 |
| T-021 original gate and formatter rerun | 46 |
| T-022 and T-023 crop recovery checks | 8 |

SPEC D-09 mentions a 60-question planner design review. The project does not archive the review IDs, so overlap with that review could not be checked. The saved T-004 and T-014 planner development records were included in the exclusions.

All selected images have schema-valid `perc_v1` evidence. Use the frozen split for evaluation after selecting the B3 configuration. Track its results separately from the original 50-question regression replay.

Question manifest SHA-256 `8f9adfc4a87b4f0e961d6a111734ae1bcc38c8f9f8a5af644b46af1bd5f46c0e`.

[Frozen IDs](../../data/splits/fresh_50.txt) · [Answer-source and image labels](../../data/splits/fresh_50_labels.json) · [B1 results](../E-01/abc0e4da.jsonl) · [B1 traces](../E-01/abc0e4da.traces.jsonl) · [SPEC decision log](../../SPEC.md#8-decision-log)
