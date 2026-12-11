# T-020 gold answer style (train split only)

Source: `single_train` of ViInfographicVQA at the pinned revision (`587be24d…`), text columns only. 12,521 QA: image-span 3,253, question-span 3,123, multi-span 3,087, non-extractive 3,058.
`python -m src.agent.style_study` writes the 400-answer stratified sample (100 per `answer_source`, seed 42) to [train_style_sample.jsonl](train_style_sample.jsonl) and every count below to [style_counts.json](style_counts.json) (`full` = all 12,521; `sample` = the 400). The sample points the same way as the full split on every item, and it is too small for the rare ones, so the counts below are the full-split counts. No `course_300` gold was read except the 20 dev qids already in the T-016 files.

`non-extractive` answers are computed (counts, sums, differences, rounding). The planner does not know the `answer_source`, so the formatter uses the plan instead: an answer is **computed** when `plan.operations` holds `sum`, `difference`, `ratio`, `percent_change`, `average`, `count` or `round`. All 20 dev plans separate cleanly on this signal (102891 sum, 106759 difference, 106763 round, 109613 percent_change, 11093 count are computed; 102888 is a plain lookup).

## Rules found

| Item | What the data shows | Rule in `format_answer` |
|---|---|---|
| **Units, computed** | 3,028 of 3,028 single-number non-extractive answers are a bare number. With a percentage question: 209 of 209 bare. | Computed number: drop the unit and `%`. |
| **Units, extractive** | Single-number answers of image-span / question-span: 560 keep a unit, 520 are bare. Whether the question names the unit does **not** predict it: "bao nhiêu phần trăm" → `%` kept 38, bare 2; "bao nhiêu <noun>" without percent → unit kept 123, bare 71. The gold copies what the image prints. | Lookup number: keep the unit as written. Strip nothing. |
| **`%`** | Extractive: `%` kept (89 vs 38 bare, percentage questions). Computed: never. | Lookup: `phần trăm` → `%` attached to the number (`36%`). Computed: dropped with the unit. |
| **Decimal mark** | Comma is the decimal mark: 865 comma vs 131 dot tokens. Computed: comma 216 vs dot 82 (72 %); extractive: comma 649 vs dot 49 (93 %). Computed answers have 1 to 3 decimals (193 / 91 / 64 of 351). | `16.91` → `16,91` when a single dot is followed by a number of digits other than 3. Never rounds. |
| **Thousands dot** (years left out) | Extractive: dot-grouped 771, bare 42 (95 %). Computed: bare 186, dot-grouped 91 (67 % bare). | Computed integer: remove the dots (`59.422` → `59422`). Lookup integer ≥ 1000 that is not a year: group with dots. A single dot plus exactly 3 digits (`1.234`) stays, as in `src/nlp/numbers.py`. |
| **`~`** | 34 answers in 12,521; none in computed answers; tight (`~77.000`) 29, spaced (`~ 59.000`) 4. | Kept for lookup answers, dropped for computed ones. Spacing is not changed. |
| **List separator** | `, ` in 3,040 of 3,087 multi-span answers (98.5 %); `;` never; ` và ` 2. | Join list items with `, `; `;` and line breaks become `, `. |
| **Numeric lists** | Multi-span answers whose every item holds one number (609): numbers only 312, number + unit 90, labelled 207. | `answer_type: list` with a `plan.unit` and exactly one number per item: numbers only, no labels or units. Without `plan.unit` the list is left alone, since labelled lists are real answers (`2 ca tử vong, 2.758 ca mắc mới`). |
| **Casing** | 12,521 of 12,521 golds are lowercase. | No change: `anls` lowercases the prediction, so casing cannot move the score, and a lowercased proper noun would only hurt the demo. |
| **Trailing period** | 370 of 12,521 (3 %); `anls` strips it anyway. | Removed only after a number. |
| **Dates** | Zero padding is rare: `d/m/y` unpadded 372 vs padded 12; `d/m` 200 vs 17; `m/yyyy` 71 vs 0. Single-date answers: bare `d/m(/y)` 98, `ngày d/m(/y)` 22, long form `ngày d tháng m` 3. | Remove zero padding; ISO `2021-11-02` and `ngày 2 tháng 11 năm 2021` → `2/11/2021`. The word `ngày` is not added or removed otherwise. |
| **Yes / no** | Only 5 answers in 12,521 are a bare yes/no word (`đúng` 4, `không phải` 1). Yes/no-looking questions are answered with the option text (`chẵn`, `đơn giản`, `tiêu cực`). | No mapping to `có`/`không`: cleanup only. |

## Cleanup (every answer type)

From the T-016 error analysis, not from the data: `(=…)` plain-value hints (the exact form `annotate_numbers` emits), markdown (`**`, backticks, `#`, bullets), answer prefixes (`Đáp án:`), surrounding quotes and whitespace, and everything after the first line (v2 has none; v1 did).

## Safety

The formatter returns the cleanup-only text when it cannot parse the answer (several numbers where one is expected, a long sentence around the number, an unknown suffix) and whenever the numbers of the result are not a sub-multiset of the numbers of the cleaned input. `<ABSTAIN>` passes through unchanged.

## Not derived from data

- **Question wording.** The plan proposed using the question to decide the unit. The counts above show it does not predict the unit, so `format_answer(pred_raw, plan)` keeps the signature in SPEC §4 C8.
- **Computed vs lookup** is a proxy for `answer_source`. A plan with `lookup` plus `round` may still be an extractive question; 106763 is the only such case among the 20 dev plans, and its gold is bare.
