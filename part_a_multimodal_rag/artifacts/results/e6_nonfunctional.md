## E6 - Non-functional tests

### NFR1 Consistency (5 runs per query, cache disabled)

| Metric | Value |
|---|---|
| Identical retrieved items (share) | 1.000 |
| Identical answers (share) | 1.000 |
| Queries with all runs identical | 3/3 |

### FR3 End-to-end latency over all golden queries x runs

| P50 (s) | P95 (s) | Max (s) | n | P95 < 90 s |
|---|---|---|---|---|
| 1.489 | 2.907 | 2.955 | 15 | True |

### FR4 DoS + guardrail overhead

|  | P50 (s) | P95 (s) |
|---|---|---|
| Query with guards | 1.609 | 2.867 |
| Query without guards | 1.567 | 2.901 |
| Guard components only | 0.001 | 0.001 |

DoS burst: 45/50 requests blocked; 0.001 ms per check; oversized query -> 'Request too large (5000 > 1000 characters).'. FR4 pass: True


### NFR2 Token consumption vs naive baseline

Naive baseline = whole pages of the top-3 pages from plain dense search (all elements, images counted as VLM visual tokens), no ontology filter, no budget.

| Design | Mean context tokens / query |
|---|---|
| Naive (whole pages, images as pixels) | 2489.333 |
| Ours (OCR + ontology filter + top-k budget) | 1085 |
| Reduction | 56.4% |

Our mean total LLM input tokens per query (prompt + context): 1451
