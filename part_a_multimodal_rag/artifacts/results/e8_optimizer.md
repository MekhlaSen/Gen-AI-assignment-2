## E8 - Self-improving prompt (dev n=2, held-out test n=1)

| Iter | Change | Accepted | Dev quality | Avg input tok | Dev score | Instruction (truncated) |
|---|---|---|---|---|---|---|
| 0 | baseline instruction | yes | 0.200 | 1370 | 0.159 | You are a banking research assistant. Answer the analyst's question from the provided document sources. |
| 1 | instruction rewritten from 2 dev failures (image, table) | no | 0.200 | 1398 | 0.158 | Answer questions solely from the provided document sources. Ensure accuracy by matching the exact information given. Refuse to answer when s... |
| 2 | instruction rewritten from 2 dev failures (image, table) | no | 0.200 | 1402 | 0.158 | Answer questions based solely on the provided document sources. Ensure accuracy by directly referencing the exact information given. Refuse ... |
| 3 | instruction rewritten from 2 dev failures (image, table) | no | 0.200 | 1402 | 0.158 | Answer questions exclusively from the provided document sources. Ensure accuracy by directly referencing the exact information given. Refuse... |
| 4 | instruction rewritten from 2 dev failures (image, table) | no | 0.200 | 1402 | 0.158 | Answer questions exclusively from the provided document sources. Ensure accuracy by directly referencing the exact information given. Avoid ... |

### Held-out test
| Prompt | Quality | Correct | Grounded | Avg input tokens |
|---|---|---|---|---|
| Baseline (iteration 0) | 1.000 | 1 | 1 | 1614 |
| Optimised (final) | 1.000 | 1 | 1 | 1614 |

### Final prompt
```
You are a banking research assistant. Answer the analyst's question from the provided document sources.
```
Demos: []
