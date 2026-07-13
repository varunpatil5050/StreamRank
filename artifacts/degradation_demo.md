# Phase 6 — graceful degradation (fallback ladder, demonstrated)

Each row breaks ONE dependency in-process and asserts `/recommend` still returns a full slate with the expected fallback — the ladder is executed, not claimed (plan §8.2).

| fault injected | still served? | fallback observed | pass |
|---|---|---|---|
| healthy (no fault) | yes | — | ✅ |
| redis down | yes | redis_unavailable->batch_features | ✅ |
| bandit down | yes | reranker=topk-utility | ✅ |
| ranker (encoder) down | yes | ranker_error->retrieval_order | ✅ |
| retrieval index down | yes | index_error->popularity | ✅ |
| unknown user | yes | cold_user->popularity | ✅ |

**All fallbacks hold: True.** Every failure degrades to a lower tier of the funnel (bandit→static, ranker→retrieval order, index→popularity, redis→batch features) rather than returning a 5xx. The K8s liveness/readiness probes (`k8s/serving.yaml`) restart a pod only when `/healthz` itself fails.

_Reproduce: `make degradation`_
