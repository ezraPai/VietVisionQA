# `perc_v1` vs. `perc_v2` evidence comparison

The comparison covers the **43 images** that have both evidence versions, checked against the gold answers of **38 questions** from the original gate and the fresh set. A gold answer counts as covered when its text appears in the region text or the summary (NFC, lowercase; diacritic-insensitive and digit-only matching as fallbacks). For multi-span answers each item is checked separately. This shows whether a value is present, not whether it is attached to the right label.

B3 has run only on `perc_v1` so far, so none of the observations below comes from a B3 result on `perc_v2`. The course runs stay on `perc_v1` (SPEC D-14), and the prompt revision continues as paper task T-109 (E-16).

## Prompt differences

| | `perc_v1` | `perc_v2` |
|---|---|---|
| Steps | One call returns the summary and the regions | Regions first; then a text-only call writes the summary from the region text ([perc_v2_summary.txt](../../prompts/perc_v2_summary.txt)) |
| Reading scope | Not specified | Smaller panels, secondary charts, captions and footnotes; labels kept with their panel |
| Charts | Include readable labels and values | Record a value only when the image clearly links it; leave out values that need estimating |
| Summary | Unconstrained | Numbers only with a clear series or category; no calculation; document language; numbers as printed |

## Aggregate measurements

| | v1 | v2 |
|---|---:|---:|
| Regions | 1181 | 1168 |
| Regions with empty text | 134 | 163 |
| Chart regions with empty text | 32/75 (43%) | 63/92 (68%) |
| Distinct numbers found only in this version | 120 | 75 (55 from `vig_18239`) |
| Numbers in the summary that appear in no region | 43 | 5 |
| Summary numbers formatted `1.234` / `1,234` | 52 / 105 | 0 / 102 |
| Region text / summary characters | 44,218 / 47,486 | 39,726 / 28,631 |

| Answer source | Questions | Gold coverage v1 | Gold coverage v2 |
|---|---:|---:|---:|
| image-span | 13 | 0.69 | 0.62 |
| multi-span | 7 | 0.95 | 0.93 |
| non-extractive | 10 | 0.80 | 0.80 |
| question-span | 8 | 0.62 | 0.62 |

## Improvements in v2

- **The summary is grounded.** Numbers in the summary that appear in no region fall from 43 to 5, because the summary is written from the region text.
- **Proper names are correct**, for example the hospital name in `vig_12051` ([T-027 review](summary.md)).
- **More chart values on some images**: `vig_18239` (+55 numbers), `vig_12628` (+7), `vig_12479` (+6).

## Regressions in v2

- **Empty chart regions.** All six chart regions in `vig_12522` are empty, so `1.527.664` and `90.978` are lost. The largest losses are `vig_15294` (29 numbers), `vig_15187` (19), `vig_14886` (13), `vig_18087` (13) and `vig_1475` (10). QID 145213 (gold `4.134`) is covered by v1 region `r38` but by nothing in v2. The likely cause is the instruction to leave out estimated values, which the 4B model also applies to printed value labels.
- **List prefixes are dropped.** In QID 143105, v1 has `Phường Dịch Vọng Hậu, quận Cầu Giấy` and v2 has `Dịch Vọng Hậu, `.
- **Summary numbers use English formatting** (`307,273 doses`) despite the instruction to copy them as printed.
- **Some summary numbers carry the wrong label**, as in `vig_12522` and `vig_15167` ([T-027 review](summary.md)).

## Errors in both versions

| QID | Answer source | Problem | Cause |
|---|---|---|---|
| 92057 | multi-span | Both miss the first three series values; the chart regions are identical | Part of the chart is not read, possibly because of the view split. A prompt change cannot fix this. |
| 90617 | image-span | The title is split into `SỐ NGƯỜI CÁCH LY TẠI VIỆT` and `AI VIỆT NAM QUA CÁC NGÀY` | The title crosses a tile boundary |
| 114904, 13560 | question-span | Colour answers (`màu đỏ`, `màu xanh lam`) | Visual attribute, not text; needs a crop or a direct question to the VLM |
| 154933 | image-span | `St Petersburg` is in neither version | Missed by perception |
| All | | Summaries are in English in both versions | Possibly related to QID 44192, where B3 answered in English |

## Multi-span coverage is still unmeasured

Only 7 of the 23 multi-span questions in the two cohorts have `perc_v2` evidence. All multi-span questions that B3 failed in T-021 (130531, 49109, 63799, 79661, 44192, 54101, 130537) are on images without v2 evidence. Measure them in T-109 before drawing conclusions about multi-span.
