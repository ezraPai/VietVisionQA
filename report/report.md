# VietVisionQA

*Perceive → Reason → Verify*

**Course report outline**

## Part A. Multimodal learning and vision-language models

<!-- T-050 · Owner B -->

### A.1 Multimodal learning and visual question answering

Explain how vision-language models connect image content with natural-language inputs and outputs. Introduce document and infographic QA as the task that motivates the comparison.

### A.2 Model survey

Compare Qwen3-VL with the second model selected in [SPEC §9](../SPEC.md#9-open-questions). Describe each model’s architecture, training objective, supported tasks, and suitability for document QA.

## Part B. Qwen3-VL architecture

<!-- T-051 · Owner A -->

### B.1 Architecture and data flow

Add a labeled architecture diagram that follows an image through preprocessing, the vision encoder, the vision-language connector, and the language model. Show where text enters and where the model generates its answer.

### B.2 Alignment and training

Explain how the visual and language representations are aligned. Summarize the training stages and cite the model’s primary technical sources.

## Part C. VietVisionQA system

<!-- T-052 · Owners A and B -->

### C.1 Goal

The system answers questions about Vietnamese documents and infographics and cites the image regions that support each answer. The course evaluation tests whether the full agent improves on direct visual answering, especially for numeric and reasoning questions.

### C.2 System design

The proposed pipeline uses Qwen3-VL-4B to extract structured evidence from each image or PDF page. Nemotron 3 Ultra receives the question and text evidence, produces a question plan, and can use `crop_and_ask` to inspect a region or `calculate` to perform arithmetic. The result contains the answer and its cited regions. For digital PDFs, the design combines text-layer characters with the layout inferred by the vision-language model.

Add a system diagram and a worked trace covering the question plan, evidence, tool calls, and final answer. Describe evidence caching, the tool round limit, and abstention. See [SPEC §3–4](../SPEC.md#3-interfaces-freeze-in-m0-change-only-via-the-decision-log).

### C.3 Data and evaluation protocol

The primary comparison is planned on a stratified 300-question subset of the single-image ViInfographicVQA test split, sampled with seed 42. The demo uses self-captured photos and sample PDFs. A 20-question unanswerable set tests abstention. See [SPEC §5](../SPEC.md#5-data).

### C.4 Main results

| System | Experiment | Overall ANLS | Latency per question | Cost per question |
| --- | --- | --- | --- | --- |
| B1 · Direct visual answer | E-01 | Pending | Pending | Pending |
| B2 · Single-pass reasoning | E-02 | Pending | Pending | Pending |
| B3 · Full agent | E-03 | Pending | Pending | Pending |

Add the ANLS breakdown by question type from T-036. Report the measured sample sizes and run IDs with the results.

### C.5 Grounding and verification tests

| Experiment | What to report | Result |
| --- | --- | --- |
| E-04 | Evidence support rate on answered B3 questions | Pending |
| E-05 | Answer change or abstention after masking cited regions on 50 answered questions | Pending |
| E-06 | B1 and B3 abstention rates on 20 unanswerable questions | Pending |
| E-07 · Optional | Answer consistency across paraphrases | Pending |
| E-08 · Optional | Agreement with re-executed arithmetic calls | Pending |

Use the metric definitions in [SPEC §6](../SPEC.md#6-experiments).

### C.6 Error analysis and discussion

Summarize 20 failures by whether they originate in perception or reasoning. Include three illustrated cases with the source region, prediction, expected answer, and explanation. Interpret the observed B1–B3 differences and relate them to the decision log and study limitations.

### C.7 Demo

Add screenshots of document input, the evidence overlay, and a numeric question trace. Include the B1 and B3 answers to the same question and show the PDF workflow.

## References

Add the dataset paper, primary model sources, and the source for each external figure or benchmark result used in the report.
