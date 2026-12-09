# T-010 evidence review, v1 feedback

- Prompt: `perc_v1`
- Model: `Qwen/Qwen3-VL-4B-Instruct`
- Review page: [t010_review.html](t010_review.html) (open in a browser; boxes are drawn over the original image)
- Reviewer: 
- Date: 2026-12-09

Verdict values: `ok` / `minor` / `major` / `unusable`.

## Overall

- Verdict: `minor` for most images, `major` for dense infographics
- Summary: All problems found are in the image summary. Summaries do not follow the image's reading order, are not thorough, and leave out details. The model does worst on infographics with many overlapping data series or a messy layout. Images not listed under issues are fine.

## Per image

| Image | Size (w x h) | Regions | Verdict | Notes |
|---|---|---|---|---|
| vig_12051 | 1675 x 3871 | 32 | minor | Summary misreads "TWQĐ" as "Tuoan" |
| vig_1018 | 2500 x 2961 | 97 | minor | Summary is roundabout and does not follow the image's order |
| vig_13071 | 1750 x 3227 | 19 | ok |  |
| vig_12522 | 1240 x 4074 | 20 | major | Wrong values for other countries; second graph not summarized in detail |
| vig_14953 | 1200 x 2133 | 24 | ok |  |
| vig_15167 | 1200 x 3066 | 25 | ok |  |
| vig_15187 | 1200 x 2666 | 13 | ok |  |
| vig_12252 | 2250 x 5051 | 91 | major | Wrong topic in first sentence; wrong case total |
| vig_13451 | 730 x 1983 | 19 | ok |  |
| vig_15294 | skipped | n/a | n/a | Repeated JSON parse failures |

## Issues found

| # | Image | Region ID | Type | Description | Severity |
|---|---|---|---|---|---|
| 1 | vig_12051 | summary | `text-wrong` | "TWQĐ" (Trung ương Quân đội) is written as "Tuoan": "Central Hub - Tuoan 108 Hospital". | minor |
| 2 | vig_1018 | summary | `summary-wrong` | The summary is roundabout and jumps around instead of following the image's order. | minor |
| 3 | vig_12522 | summary | `summary-wrong` | This sentence is wrong: "Other countries' populations are shown with blue, brown, and green lines, with values at the end of the period being 281,752, 277,719, 243,695, and 241,080 respectively." | major |
| 4 | vig_12522 | summary | `summary-wrong` | The second graph is not summarized in detail. | major |
| 5 | vig_12252 | summary | `summary-wrong` | The first sentence gives the wrong topic: "Infographic showing the global distribution of the H1N1 influenza virus". A later sentence corrects the topic. | major |
| 6 | vig_12252 | summary | `summary-wrong` | This sentence is also wrong: "Infographic showing COVID-19 cases in Vietnam as of February 24, 2020, with a total of 833 confirmed cases." | major |

Types: `box-offset`, `box-missing`, `box-extra`, `text-wrong`, `text-missing`, `wrong-type`, `summary-wrong`, `other`.

## Patterns

- Summaries do not follow the image's reading order.
- Summaries are not thorough and leave out details, for example the second graph in vig_12522.
- Summaries state wrong facts and figures, then sometimes contradict themselves (vig_12252).
- Abbreviations in Vietnamese are misread (vig_12051).
- Quality drops on infographics with many overlapping data series or a messy layout (vig_12522, vig_12252).

## Questions to answer

- Are the boxes accurate enough for `crop_and_ask` (T-017)? No problems noted in this review.
- Is Vietnamese text read correctly, including diacritics? Mostly; one abbreviation was misread (vig_12051).
- Does the summary describe the whole image, or only some parts? Often only some parts, and out of order.
- Are tall images (height over 3000 px) handled worse than short ones? The two `major` images are tall (4074 px and 5051 px) and also dense, so density may be the cause rather than height.
- Is the 9 of 10 acceptance rate good enough to run all 192 images (T-011)? 

## Decision

- [ ] Go: run T-011 on all 192 images with `perc_v1` as is
- [ ] Go after fixes: list the fixes below
- [ ] No-go: revise the prompt to `perc_v2` and re-run T-010

Fixes or follow-ups:

- 
