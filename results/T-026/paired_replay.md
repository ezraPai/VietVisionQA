# T-026 paired replay

| Arm | Questions | Mean ANLS | Abstentions | Errors | Crop calls | API latency (s) | USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 4 | 0.6413 | 0 | 0 | 3 | 40.92 | 0.01723 |
| verification | 4 | 0.4140 | 1 | 1 | 3 | 50.63 | 0.02362 |

| Question | Baseline ANLS | Verification ANLS | Verification status |
| --- | ---: | ---: | --- |
| 44192 | 0.8984 | 0.9894 | supported |
| 60170 | 0.6667 | 0.6667 | supported |
| 16611 | 1.0000 | 0.0000 | unsupported |
| 109613 | 0.0000 | 0.0000 | supported |

QID 109613 asks for a percentage increase, while the gold is the absolute difference. Review its chart operands and operation separately from benchmark ANLS.
