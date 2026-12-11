# T-021 B3 vs. B1 gate

The T-020 formatter rerun scored **62.80% mean ANLS**, compared with **61.86% for B1** and **48.41% for the original B3 run**. All three scores use the same 50 questions.

| Answer source | Questions | B1 mean ANLS | Original B3 mean ANLS | B3 with T-020 mean ANLS | B3 with T-020 vs. B1 (pp) |
|---|---:|---:|---:|---:|---:|
| Overall | 50 | 61.86% | 48.41% | 62.80% | +0.95 |
| image-span | 12 | 63.29% | 65.04% | 60.59% | -2.71 |
| multi-span | 13 | 50.16% | 45.72% | 40.64% | -9.52 |
| non-extractive | 12 | 65.46% | 12.50% | 86.46% | +21.00 |
| question-span | 13 | 68.91% | 68.91% | 65.18% | -3.73 |

| Run | Errors | Abstentions |
|---|---:|---:|
| B1 | 0 | 0 |
| Original B3 | 7 | 2 |
| B3 with T-020 | 5 | 5 |

B3 with T-020 won 15 pairs, tied 24, and lost 11 against B1. Its biggest gain was on non-extractive questions. All five rerun errors were responses that reached the token limit.

Applying T-020 offline to the original B3 predictions scored 63.23% mean ANLS on those same saved answers. The 62.80% result comes from a separate live rerun.

The formatter rerun beat B1 by 0.95 percentage points on the original gate. T-029 will test the revised system on the fresh paired set.

## Run artifacts

- B1 `abc0e4da` · [Results](../E-01/abc0e4da.jsonl) · [Traces](../E-01/abc0e4da.traces.jsonl)
- Original B3 `2d3f5b7f` · [Config](../../configs/reasoned_answer_gate.yaml) · [Results](../E-03/2d3f5b7f.jsonl) · [Traces](../E-03/2d3f5b7f.traces.jsonl)
- B3 with T-020 `e6145dda` · [Config](../../configs/reasoned_answer_gate_t020.yaml) · [Results](../E-03/e6145dda.jsonl) · [Traces](../E-03/e6145dda.traces.jsonl)
