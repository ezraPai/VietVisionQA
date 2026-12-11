# T-017 crop_and_ask: Kaggle check on real images

The check ran on Kaggle with a T4 GPU, local Qwen3-VL-4B-Instruct in FP16 and prompt `crop_v1`. The notebook is [notebooks/vietvisionqa-crop-and-ask-6q.ipynb](../../notebooks/vietvisionqa-crop-and-ask-6q.ipynb).

The input was the six T-016 questions whose `perc_v1` evidence missed the answer: 101552, 10618, 106764, 109613, 109934 and 11093. Five of these questions had a crop request in the T-016 `reason_v2` run, which used the crop stub at the time. Each request (`image_id`, `bbox`, sub-question) went unchanged to the real tool. Question 106764 had no crop request in `reason_v2`. This step did not call Ultra.

Files:
- [direct_crops.jsonl](direct_crops.jsonl): the five image crops.
- [pdf_crop.json](pdf_crop.json): the PDF fixture clip.

## Done-when check

- **Returns a `crop` region for a given bbox.** Three of the five image requests returned a schema-valid region with `origin: crop`, the requested bbox, and the assigned `_c01` ID. In the other two, the answer was not in the requested box. The tool returned an error and did not invent text.
- **PDF path re-renders at 400 DPI.** A synthetic page was rendered at 144 DPI, and its clip was re-rendered at 400 DPI. Qwen read `42` correctly. The unit tests cover rotated pages (`tests/test_crop_and_ask.py`). Real PDFs wait for T-018.

## Image crops, checked by eye against the original JPEG

| qid | gold | Ultra's crop question (T-016) | Qwen's answer from the crop | Verdict |
|---|---|---|---|---|
| 101552 | da | Is "ớn lạnh" listed under da, đầu or cơ? | "ớn lạnh" is listed under "Da" | Correct, and gives the missing answer |
| 109934 | ca mắc covid-19 | What text is on the large purple circle? | "3.201 ca mắc" | Correct for the box; the box cuts off the "COVID-19" line below |
| 109613 | 31,89 | Under-5 mortality, 1990–1993 and 2010–2014? | 39,73 and 16,21 | Wrong: Qwen read the under-1 column. The under-5 values are 51,63 and 19,74 (difference 31,89 = gold) |
| 11093 | 8 | Which years are on the x-axis? | not visible (error) | Bad bbox: y 1150–1225 covers the bars; the year labels are at about y 1550 |
| 10618 | $ | Is there a money bag at the top, and which currency sign? | not visible (error) | Bad bbox: y 0–500 covers the FDI title; the money bag is at about y 590–850 |

## What this shows

- **The tool works as specified.** Coordinates match the source image, upscaling works, and IDs and schema are valid. When the answer is not in the box, the tool reports an error and does not invent text.
- **Bbox choice is the main failure, not reading.** Ultra never sees pixels, so it picks a crop bbox from evidence bboxes or guesses one.
  - In 11093, it reused the lower edge of region `r11` (chart, `[100, 510, 1251, 1225]`). That bbox is too high for the axis labels.
  - In 10618, no region describes the money bag, so the bbox was a guess.
  - In 109934, the box was slightly too small.

  Padding the requested bbox before cropping, for example by 10–20%, would probably fix 109934 and might fix 11093. It is a cheap follow-up, but it changes the tool's output, so it needs its own run.
- **One reading error.** In a stacked chart with two columns (109613), Qwen read the wrong column. The crop question did not name the column ("dưới 5 tuổi" vs "dưới 1 tuổi").

## B3 replay with the real tool

The six T-016 plans were replayed with Ultra (`nvidia/nemotron-3-ultra-550b-a55b`, temperature 0, `reason_v2`, `max_tokens` 8192, `max_rounds = 3`) and the real crop tool. The planner was not called again, so the only change from T-016 `reason_v2` is the crop tool. Ultra wrote new crop requests in this run; it did not reuse the T-016 requests from the table above.

- Files: [answers_20261211_084557.jsonl](answers_20261211_084557.jsonl) and its [traces](answers_20261211_084557.traces.jsonl).
- Cost: reasoner $0.071 in total ($0.012 per question). These are the hardest questions; T-016 averaged $0.005 per question.

| qid | gold | T-016 `reason_v2` | T-017 B3 | Crop request → result | Rough match |
|---|---|---|---|---|---|
| 101552 | da | `<ABSTAIN>` (crop stub) | `da` | same bbox as T-016 → "ớn lạnh" under da | no → **exact**; cites `vig_13631_c01` |
| 109934 | ca mắc covid-19 | `3.201 (=3201)` | `3.201 ca mắc COVID-19` | taller bbox `[200, 200, 500, 450]` → "3.201 ca mắc COVID-19" | no → **contains**; cites `vig_14591_c01` |
| 109613 | 31,89 | `150%` | `145.1%` | same chart → 39,73 and 16,21 (under-1 column again), then `calculate` gives a ratio | no → no |
| 106764 | một người đang được tiêm vaccine. | `COVID-19 VACCINE` | `COVID-19 VACCINE` | `[1000, 438, 1170, 550]`, top-right corner of the bar chart → "96,91%". The picture is above the chart, at about x 900–1130, y 100–380 | no → no; Ultra ignored the crop |
| 10618 | $ | `<ABSTAIN>` | `<ABSTAIN>` | same bad bbox `[0, 0, 2500, 500]` → not visible | no → no (abstains) |
| 11093 | 8 | `5 năm` | no answer (`finish_reason=length`) | whole region `r11` `[100, 510, 1251, 1225]` → not visible; Ultra then used all 8192 tokens | no → error |

Totals:
- **Rough match: 0/6 → 2/6.** Both new hits cite their crop region.
- Ultra made 6 crop calls. Four returned a region; two returned "not visible".
- No citation was dropped.

What changes from the direct-crop analysis:
- **Crops fix questions when the bbox is right.** Both questions that turned correct (101552 and 109934) had a bbox containing the answer. In 109934, Ultra asked for a taller box than in T-016, and that alone fixed the answer.
- **The bbox is wrong in 3 of the 4 remaining failures (106764, 10618, 11093).** Ultra trusts `perc_v1` region bboxes and spatial words ("góc trên bên phải") without seeing pixels. Bbox padding, or a fallback crop at half of the image, is the most promising follow-up.
- **A failed crop can still cost the answer.** In 11093, Ultra kept reasoning after "not visible" and hit `max_tokens` 8192. This is the same pattern as T-016 v1 at 4096, so the reasoner needs a stop rule after a failed crop (answer from evidence or abstain).
- **Qwen misread one chart, consistently.** In 109613 it read the under-1 column in both runs. Ultra's sub-question did not name the column header, and Ultra did not check the values against `r04`.
- **The run is not deterministic at temperature 0.** On the same plans, Ultra wrote different crop requests than in T-016 (109934, 11093, 106764).
