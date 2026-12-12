# T-027 perception evidence review

> **Superseded on 2026-12-12 (SPEC D-14):** course B3 runs, including T-029, use `perc_v1`. The `perc_v2` recommendation below is kept as a record. The prompt revision continues as paper task T-109. [v1 vs. v2 comparison](v1_v2_comparison.md)

**Use `perc_v2` for B3 in T-029.** The review below explains the quality trade-offs. The combined validation cache covers 35 of 81 evaluation images. The remaining 46 are pending.

## Review

I compared the current `perc_v1` cache with the eight saved image records in the `perc_v2` review archive. Both versions used the same source image and dimensions for each pair, and all 16 records passed the evidence schema and bbox bounds checks. I checked four difficult examples against the original JPEGs at the pinned dataset revision. The visual checks covered answer-bearing text, its relation to the correct label or panel, and whether a bbox contained the relevant visual content.

| Development image | Source check | Comparison |
| --- | --- | --- |
| `vig_12051` | The sign refers to Bệnh viện Trung ương Quân đội 108. The left immunology caption reads `600 mẫu/giờ` and the right clinical-chemistry caption reads `3.600 test/giờ`. | v2 gives the hospital name correctly in the summary, fixing v1's “Tuoan.” Both transcribe the lab values. The primary v2 caption boxes cover the printed text more closely, while the primary v1 boxes sit mostly over the icons. [Original](https://huggingface.co/datasets/VLAI-AIVN/ViInfographicVQA/resolve/587be24db1adaeef8e090f0699522cd99af147f8/images/12051.jpg) |
| `vig_12522` | The red U.S. series ends at `1.527.664` cases and `90.978` deaths. The yellow U.K. deaths series ends at `34.636`. | v1's summary incorrectly calls the cases series population, but its chart evidence retains `90.978`. v2 identifies both rankings, then calls the U.S. case count a global total and assigns the U.K. death count to the U.S. All six v2 chart boxes have empty text, and `90.978` is missing from its evidence. [Original](https://huggingface.co/datasets/VLAI-AIVN/ViInfographicVQA/resolve/587be24db1adaeef8e090f0699522cd99af147f8/images/12522.jpg) |
| `vig_15294` | The age-group table includes `16.751.922` second booster doses for adults, and the bar chart has a labeled date axis. | Both versions preserve the table row. v2 gives a more detailed table summary, while the second booster remains available only in its region text. The v1 chart evidence preserves more date-axis text. In v2, the two large chart boxes covering the bars and date axis return empty text. [Original](https://huggingface.co/datasets/VLAI-AIVN/ViInfographicVQA/resolve/587be24db1adaeef8e090f0699522cd99af147f8/images/15294.jpg) |
| `vig_15167` | The adult column lists `183.467.186` total doses, `70.914.086` first doses, and `67.825.981` second doses. | v1 preserves the adult value–row pairs in the table and summary. v2 recovers the numbers but shifts the row associations in the summary, for example labeling `70.914.086` as total doses and `67.825.981` as first doses. The summary also calls the age-group dose totals counts of individuals. [Original](https://huggingface.co/datasets/VLAI-AIVN/ViInfographicVQA/resolve/587be24db1adaeef8e090f0699522cd99af147f8/images/15167.jpg) |

A visible chart bbox and usable chart evidence are separate checks. The v2 chart failures above matter for B3 because it receives the bound region text and the image summary. A shorter summary can still attach a correct number to the wrong label.

## Coverage at the time of review

| Set | Images | Valid `perc_v1` | Valid `perc_v2` |
| --- | ---: | ---: | ---: |
| T-010 development images | 10 | 10 | 8 |
| T-017 difficult replay images | 6 | 6 | 0 |
| T-021 original gate | 46 | 46 | 0 |
| T-028 fresh validation | 35 | 35 | 0 |

The saved v2 review logged CUDA out-of-memory failures for `vig_1018` and `vig_12252`, leaving the six T-017 replay images without paired v2 evidence. The fresh set was checked for cache coverage. The detailed visual judgment comes from the four development examples above.

[T-010 review notes](../review_t010_v1/feedback.md) · [T-017 development replay](../T-017/summary.md) · [Frozen T-028 split](../T-028/summary.md)

## T-029 evidence selection

Set `evidence: perc_v1` in the frozen B3 configuration. The original gate has **46/46** valid images and the fresh validation set has **35/35**. All 192 test images also passed the cache checks. The original T-021 gate and the revised B3 regression replay use the same perception version.

## Partial `perc_v2` validation trial

| Set | Valid `perc_v2` | Cohort images | Missing `perc_v2` |
| --- | ---: | ---: | ---: |
| T-021 original gate | 26 | 46 | 20 |
| T-028 fresh validation | 23 | 35 | 12 |
| Total | 49 | 81 | 32 |

The latest cumulative export contains 49 valid records. It uses the same generation settings as the earlier exports. It added 14 records to the 35 previously reported. Verification checked the pinned source URLs, image dimensions, region bounds, and prompt version.

The combined log records 16 CUDA out-of-memory attempts across 7 images. Later attempts recovered `vig_1302`. Images with a GPU memory failure and no saved v2 record include `vig_16707`, `vig_18174`, `vig_18784`, `vig_19138`, `vig_402`, `vig_5016`.

[Coverage and missing IDs](coverage.json) · [Generation settings](generation_settings.json) · [Batch failure log](evidence_cache_failures.jsonl)
