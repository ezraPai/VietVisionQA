# Crop recovery and failed-crop replay

Live Qwen crop smoke test: passed.
Smoke crop text compared with expected answer: differed.
Injected OOM stop-rule replay: passed.
Completed paid replays: 6/6.

| QID | T-017 answer | Replayed answer | T-017 raw ANLS | Replay raw ANLS | Crop calls |
| --- | --- | --- | ---: | ---: | ---: |
| 101552 | da | da | 100.00% | 100.00% | 1 |
| 10618 | <ABSTAIN> | $ | 0.00% | 100.00% | 1 |
| 106764 | COVID-19 VACCINE | 96,91% | 0.00% | 0.00% | 1 |
| 109613 | 145.1% | 145.1% | 0.00% | 0.00% | 1 |
| 109934 | 3.201 ca mắc COVID-19 | 3.201 ca mắc COVID-19 | 83.33% | 83.33% | 1 |
| 11093 | — | 8 năm | 0.00% | 0.00% | 1 |

11093 answered or abstained within the 8192-token setting yes.
Questions ending at the token limit: none.

## Tool outcomes

- 101552 crop [347, 199, 639, 599] → [303, 139, 683, 659]
- 10618 crop [0, 0, 2500, 500] → [0, 0, 2500, 1704]
- 106764 crop [1000, 438, 1170, 550] → [974, 421, 1196, 567]
- 109613 crop [29, 444, 1116, 998] → [0, 360, 1240, 1082]
- 109934 crop [200, 200, 500, 450] → [155, 162, 545, 488]
- 11093 crop [100, 510, 1251, 1225] → [0, 0, 2501, 1590]

## Verification notes

All six archived T-017 plans replayed at the same 8,192-token setting. Every live crop returned a valid region and all six questions produced an answer. The GPU smoke test for `147131` returned a valid region, with a text mismatch recorded separately. The injected CUDA out-of-memory replay for `92057` ran one crop attempt, made one answer-only request, and returned `<ABSTAIN>`. The original trace had three crop requests.

| QID | Fixed-bbox probe and B3 replay |
| --- | --- |
| `109934` | Padding recovered the full `3.201 ca mắc COVID-19` label in the fixed probe. The paid answer kept its 83.33% raw ANLS. |
| `11093` | The wider crop read all eight year labels from 2011 through 2018. B3 finished with `8 năm`, which T-020 formatted to the expected `8`. |
| `10618` | The wider crop found the dollar sign and B3 gave the exact answer. |
| `106764` | B3 again cropped the bar-chart area and returned `96,91%`. The question referred to the vaccination illustration. |

Raw mean ANLS rose from **30.56%** to **47.22%** on the six questions. The replay scored **63.89%** when using the saved T-020 formatted answers. QID `109613` still returned the wrong result from the chart comparison.

[GPU smoke](smoke.json) · [Fixed crops](fixed_crops.json) · [Injected OOM replay](oom_replay.json) · [Replay answers](answers.jsonl) · [Replay traces](answers.traces.jsonl) · [T-017 comparison](../T-017/summary.md)
