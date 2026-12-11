# B3 improvements after the T-021 gate

On the same 50 questions, B3 scored **48.41% mean ANLS** and B1 scored **61.86%**. B3 won 11 pairs, tied 25, and lost 14. The largest loss was on the 12 non-extractive questions, where B3 scored 12.50% and B1 scored 65.46%. The original gate remains the record of that run. [Paired results](summary.md)

The live T-020 rerun scored 62.80% on the same gate, including 86.46% on non-extractive questions. Five token-limit failures remained. T-029 tracks the comparison on fresh questions. [Updated gate summary](summary.md)

## What the gate exposed

| Finding | Evidence | Follow-up |
| --- | --- | --- |
| Correct numbers lost points because of extra words | QID `5765` returned `12 sản phẩm` for gold `12`. An offline rescore stripped the planner's unit suffix from numeric predictions on `counting` plans only. Seven answers went from zero to full credit and the same-set score rose to 62.41%. This diagnostic used the saved answers from the gate. | T-020 |
| The reasoner sometimes produced no answer | Five questions reached the token limit before any tool call. Two requested tools again after the final-answer request. QID `90617` reached the limit even though the cached title fragments contained the relevant wording. | T-024 and T-025 |
| Crop placement and repeated crop failures affected completion | QID `114904` got three "not visible" crop results and then requested another tool after the final-answer request. Improve the requested box under T-022 and stop retrying under T-023. | T-022 and T-023 |
| Local crops left some visual questions incomplete | QID `16611` confirmed three individual icons and reported `3`. The question asked for the count across the entire relevant area, and B1 correctly answered `8`. The verified crop regions supported the existence of three icons without establishing the total. | T-026 |
| Evidence and answer scope can be wrong even when a call succeeds | On QID `60170`, B3 returned one endpoint (`18°C`) where the benchmark expected the displayed range (`18° - 21°C`). The prior development run also found a case with correct calculator arithmetic over the wrong operand. | T-025, T-026 and T-027 |

[Saved B3 answers](../E-03/2d3f5b7f.jsonl) · [Saved B3 traces](../E-03/2d3f5b7f.traces.jsonl) · [Earlier failure analysis](../T-016/error_analysis.md)

## Work before M2

1. **Freeze the validation set first (T-028).** Draw 50 fresh, stratified questions from the remaining `course_300` questions. Exclude every image used in the original gate or in tuning and reviews. Keep the original gate and previous review cases for regression checks and development. Save the fresh IDs and match them to the existing B1 results. Run the fresh set only after selecting the B3 configuration.
2. **Format answers and make finalization reliable (T-020, T-023, T-024).** Apply the formatter to B3's final prediction and keep the raw model response in the trace. Cover plain counts, requested units, Vietnamese numeric separators, ranges, dates, list order, and leaked numeric annotations such as `(=1234)`. In the finalization path, make a bounded answer-only attempt that sends no tool definitions. Handle first-call truncation and requests for tools at the final step. Capture the failure cause and abstain if the grounded answer still cannot be produced. Record cost and token use on the replay.
3. **Give the reasoner evidence it can use (T-022, T-025, T-027).** Use the planner's targets and expected answer shape to select relevant regions plus nearby labels, table headers and chart legends. Retain a way to read more evidence when matches are weak or the question asks for all items. Keep region IDs for citations. Compare `perc_v1` and `perc_v2` on the same difficult development images for transcription, label–value alignment, visual coverage, and conflicting summaries. Choose the evidence version based on that review and check coverage for the validation set. T-022 handles bbox adjustment and retry geometry.
4. **Verify the scope of the answer (T-026).** For counting, lists, and global comparisons, use the existing crop tool to examine the entire relevant panel when the cached regions are incomplete. Count distinct supported items. For numerical questions, identify the correct labels, series, dates, units, and operands in cited evidence before calling `calculate`. Check that the final span answers exactly what was asked. Keep B3's evidence-and-tools approach throughout the comparison.
5. **Measure before the full benchmark (T-029).** Replay the original 50 as a regression check, then run the frozen B3 candidate once on the fresh 50. Publish both comparisons with overall and per-`answer_source` ANLS, paired wins and losses, errors, abstentions, evidence support, latency, and cost. Record the code revision, configuration, prompt and evidence versions and save a new result and trace pair. A win requires higher paired ANLS on the fresh set. If scores tie or B1 leads, carry the error-source analysis into M2 and report the measured outcome.

The original gate was used to diagnose and prioritize fixes. Report gains on it as regression results. When reporting the full `course_300` run in M2, identify the questions drawn from development or the original gate so readers can interpret the fresh-set comparison separately. [Task tracker](../../TASKS.md)
