# Phase 6 — k6 open-loop load test (coordinated-omission-aware)

Constant-arrival-rate executors at 50 → 150 → 300 RPS (20 s each), single uvicorn worker,
laptop CPU, TorchScript models, compose Redis. Open-loop: requests are issued on schedule
regardless of in-flight completions, so latency spikes surface as tail instead of hiding
behind back-pressure (plan §10.4 — the coordinated-omission trap closed-loop VU tests
fall into).

| measure | value | threshold |
|---|---|---|
| requests | 10,003 | — |
| failures | **0 (0.00%)** | < 1% ✅ |
| checks (status 200) | 100.00% | — |
| latency p50 / p90 / p95 | 3.84 / 7.05 / **9.22 ms** | — |
| latency max | 150.6 ms | p99 < 150 ms ✅ |
| sustained throughput | 143 req/s avg (peaks at 300 RPS arrival) | — |
| VUs needed at 300 RPS | ≤ 2 | — |

Reading: at 300 requests/second arrival the funnel needs at most 2 concurrent workers —
per-request service time (~4 ms) times arrival rate stays far below saturation. The 150 ms
max is a single outlier (first-request TorchScript warm path); p95 has 6× headroom against
the 60 ms budget even under 100× the demo load.

**K8s deployment evidence** (same session): `make kind-up` — kind cluster, 2.11 GB image
loaded, `kubectl apply -k k8s/` created 7 resources; `deployment successfully rolled out`,
2 API pods + Redis all 1/1 Running with passing probes; `/recommend` served through the
cluster Service (bandit arm + propensity intact). One real finding: API pods started before
Redis and cached the dead connection — served degraded (batch features, flagged) until a
`rollout restart` reconnected; the honest fix at production scale is a readiness gate or
connection retry loop, noted for the writeup.

A port-forward-tunneled k6 run was discarded: `kubectl port-forward` is a single-connection
tunnel that inflates latency (217 VUs to sustain 50 RPS) — it measures the tunnel, not the
service. Numbers above are against the service directly.

_Reproduce: `make image && make kind-up && make load-test`_
