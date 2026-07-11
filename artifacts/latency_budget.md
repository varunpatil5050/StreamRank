# Phase 2 — per-stage latency budget

Funnel driven in-process, 2000 requests on random test users (warmup 100), ranker=`main_mixneg`, retrieval=Flat. macOS, CPU (TorchScript). k6 HTTP load test is a Phase 6 artifact.

| stage | P50 ms | P95 ms | P99 ms | budget P95 | pass |
|---|---|---|---|---|---|
| features | 0.56 | 0.97 | 1.39 | 5 | ✅ |
| retrieve | 0.35 | 0.45 | 0.53 | 15 | ✅ |
| rank | 1.00 | 1.33 | 1.54 | 25 | ✅ |
| rerank | 0.00 | 0.00 | 0.00 | 5 | ✅ |
| total | 1.95 | 2.60 | 3.00 | 60 | ✅ |

End-to-end wall (incl. Python overhead): P50 1.97 / P95 2.62 / P99 3.03 ms.

_Reproduce: `make latency`_
