## Errors (hand-classified from the traces; v2 unless noted)

Judged by reading each answer against the evidence and the gold, not by a metric. Rough exact match above is low because
gold answers keep dataset style (`16,91`, `~ 59.000 tấn gạo`) and our answers carry units, extra words or lists; that is T-019/T-020.

Hand-judged outcome of v2 (20 questions): 8 correct in value (102888, 102891, 105913, 10616, 106756, 106759, 106763, 109930),
4 partly right (101549, 102890, 106865, 109928), 8 wrong or abstained (101552, 10618, 106764, 109613, 109934, 110885, 110886, 11093).
v1 has the same 8 correct; its other 12 are the same questions plus 2 errored and 2 verbose-but-partial answers.

| Class | v2 qids | n | Note |
|---|---|---|---|
| Planner error | none | 0 | All 20 plans are sensible. 109928 has 6 operations (D-11 warning) and still reasoned fine. |
| Evidence misses the value | 101552, 10618, 106764, 109613, 109934, 11093 | 6 | The answer is a picture or icon (`da`, `$`, a person being vaccinated), the text on a coloured circle, an x-axis with more labels than were read (11093: 5 read, 8 in gold), or a figure that is not in any region (109613). The model asked `crop_and_ask` in 5 of them; the stub returned an error each time. This is what T-017 has to fix. |
| Evidence text is wrong | 101549, 10616 | 2 | OCR typos copied through (`Ngũ mạn … mạn tâm hóa chất`, `Luật được s lần đầu tiên`). |
| Wrong number parsing | none | 0 | `59.000`, `16,91`, `3.201`, `1.997` were all read with the right value. |
| Wrong arithmetic | none | 0 | All 4 `calculate` calls in v2 (and 3 in v1) are correct for their inputs. 109613 computes `(2.5 - 1) * 100` correctly but on the wrong input: 2.5 comes from the evidence `summary` ("2.5-fold"), not from a region. |
| Wrong citation | none clear | 0 | No cited ID was dropped (all in the evidence or crops). Weak spot: 109613 cites r04, which does not hold the 2.5 it used; a `summary` cannot be cited. |
| Wrong answer span or list (reasoning, format) | 106865, 109928, 110886, 110885, 102890 | 5 | 106865 adds a second line; 109928 adds province names where gold has numbers only; 110886 lists more numbers than gold; 102890 loses list order. 110885 asks "large or small" and v2 returns `1.009` (v1 answered `nhỏ`, also wrong; gold `lớn`). |
| Plain-value note leaked into the answer | 109934 (`3.201 (=3201)`), 110886 (`1.009 (=1009)`) | 2 | v2 copies the `(=…)` hint that `render_evidence` adds. Strip it in T-020, not in the prompt. |

## v1 vs v2

- v1 failures that v2 removed: the 2 questions that errored after a failed crop: 109613 now ends in an answer in v2, 11093 only with `max_tokens=8192` (below); 6 of 16 v1 answers were markdown or multi-line and the median answer was 81.5 characters; v2 has no multi-line answer and a median of 22 characters. Mean output tokens per question fell from 2278 to 1950, reasoner cost from $0.111 to $0.100.
- v2 did not raise correctness: the same 8 questions are right. Rough "gold inside prediction" went from 6 to 8 of 20 only because the answers are shorter.
- v2 costs: it guesses where v1 abstained or stalled (109613 returns `150%` from the summary; a wrong answer where `<ABSTAIN>` would have been right if the value is truly absent), it leaks `(=…)`, and it answers 110885 worse.
- 11093 still hit `finish_reason=length` at `max_tokens=4096` in v2 (and, by token counts, in v1). The reasoning model spends its budget after the failed crop. It was rerun alone with `max_tokens=8192` (file `answers_20261210_100716.jsonl`) and answered `5 năm` (wrong). The table above uses that record for 11093; the failed 4096 record is still in `answers_20261210_100354.jsonl`.
- No `plan_v2` was needed.

## Spend (this session)

v1 $0.1317 (planner and reasoner, incl. the resumed 11093 call; the 20 records sum to $0.1295, the rest is calls not attributed to a record) + v2 $0.1030 (incl. the failed 11093 call, $0.0220) + 11093 rerun $0.0188 = $0.2535 by the `Budget` counter, of the $0.30 cap.
(The table's v1/v2 cost rows differ from these because v2 reuses v1's plans and its totals use the 8192 record for 11093.)
