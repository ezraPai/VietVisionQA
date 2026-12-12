# T-026 evidence verification

**Status** Implementation and offline regression checks complete. The paired OpenRouter and Qwen replay is pending.

## What B3 checks

Scope instructions guide the reasoner to the complete relevant panel, list, range, or chart series. If visible evidence is incomplete, the reasoner can ask for a broader crop within the existing tool rounds. Each calculation must supply a visible source quote for each operand, or derive it from an earlier successful calculation. The final verifier reviews the actual crop bounds, the cited items, and the operand labels, dates and units. It has one tool-free call for an eligible candidate, including an answer produced by finalization. The answer becomes `<ABSTAIN>` if it fails verification. The trace records the verifier's reason, and usage includes its tokens, latency, and cost.

Full `perc_v1` evidence is used in both replay arms, following the [T-025 review](../T-025/summary.md). Both arms reuse the same four saved plans, T-020 formatting, T-022 crop recovery and T-024 finalization. The candidate adds `verify_v1` with an 8,192-token cap. The saved gate used different settings and is included here for context.

| QID | Earlier result | Check for the paired replay |
| --- | --- | --- |
| 44192 | The T-020 rerun answered in English. T-024 got partial credit from a recorded crop. | Return all six Vietnamese legend entries in order and cite each item. |
| 60170 | The T-020 rerun returned only `18 °C`. | Cite the Hanoi low-temperature row and return both bounds, `18° - 21°C`. |
| 16611 | The original gate counted three local icons. The T-020 rerun answered eight after its broad crop failed. | Check the entire consumer-rights panel and cite evidence for eight distinct circular icons, or abstain if coverage is incomplete. |
| 109613 | T-022/T-023 read under-one values instead of under-five values. | Bind `51,63` and `19,74` to the under-five series and the two periods. The benchmark asks for a percentage increase, while its gold `31,89` is the absolute difference. Report whether the operands and operation match the question separately from benchmark ANLS. |

The offline tests use scripted model and crop responses. They check acceptance of a cited complete list, both range endpoints, eight distinct icons, and labeled operands. They also check that omissions, translations absent from the evidence, a partial panel, repeated icons, an answer that disagrees with the calculator, and missing operand citations lead to abstention. The arithmetic fixture explicitly asks for the absolute difference. [Offline regressions](../../tests/test_verification.py)

All 229 unit tests passed. An offline runner smoke check used the existing cache and scripted model responses to publish and reload four schema-valid result and trace pairs for each configuration (baseline `8f1cfc73`, verifier `1d860b68`).

## Paired replay

Use the Qwen checkpoint on CUDA, the cached images in `cache/evidence/perc_v1/`, and the pinned benchmark images. Each command uses the spending cap you set in `$T026Budget` for that invocation. Point `$QwenCheckpoint` to the checkpoint folder.

```powershell
.\.venv\Scripts\python.exe -m src.eval.reasoned_answer --config configs/evidence_verification_baseline.yaml --results-dir results/T-026 --crop-model-dir $QwenCheckpoint --budget $T026Budget
.\.venv\Scripts\python.exe -m src.eval.reasoned_answer --config configs/evidence_verification.yaml --results-dir results/T-026 --crop-model-dir $QwenCheckpoint --budget $T026Budget
```

Compare each answer and citation against its source and actual crop bounds. Record paired ANLS, scope support, abstentions, errors, crop calls, latency, tokens, and cost. Use the fresh validation set in T-029 after the B3 configuration is frozen.

[Prior gate](../T-021/summary.md) · [Chart operand review](../T-017/summary.md) · [Crop recovery](../T-022-T-023/summary.md)
