# Phase 2 — per-stage latency budget

Funnel driven in-process, 2000 requests on random test users (warmup 100), ranker=`main_mixneg`, retrieval=Flat. macOS, CPU (TorchScript). k6 HTTP load test is a Phase 6 artifact.

| stage | P50 ms | P95 ms | P99 ms | budget P95 | pass |
|---|---|---|---|---|---|
| features | 0.40 | 0.67 | 0.81 | 5 | ✅ |
| retrieve | 0.33 | 0.53 | 0.61 | 15 | ✅ |
| rank | 0.71 | 1.17 | 1.38 | 25 | ✅ |
| rerank | 0.57 | 0.90 | 1.27 | 5 | ✅ |
| total | 2.02 | 3.07 | 3.50 | 60 | ✅ |

End-to-end wall (incl. Python overhead): P50 2.06 / P95 3.13 / P99 3.57 ms.

_Reproduce: `make latency`_
