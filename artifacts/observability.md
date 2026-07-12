# Phase 5 — observability

Live interactive dashboard: **http://localhost:3000/d/streamrank-main** (Grafana, anonymous viewer enabled; provisioned from `monitoring/grafana/provisioning/`). `artifacts/grafana_dashboard.png` renders the key panels from the same live Prometheus series (a browser is needed to screenshot Grafana itself; the numbers here are the real scraped metrics).

Snapshot values at capture:

- end-to-end latency: p50 2.27 / p95 2.99 / p99 4.76 ms
- per-stage p95: features 0.96ms, retrieve 0.48ms, rank 1.29ms, rerank 0.98ms, total 2.99ms
- bandit arms: balanced=18708, fresh=504, engagement=498, diverse=484
- drift PSI: category/control=0.018, category/shift(cat=8)=0.278, hour/control=0.021, watch_ratio/control=0.004, watch_ratio/shift(cat=8)=0.001
- total requests scraped: 20194

Panels: request rate, end-to-end + per-stage latency percentiles, bandit arm distribution, fallbacks, drift PSI (thresholded), cache hit rate, consumer lag. Data flow: serving `/metrics` + offline drift job → Pushgateway → Prometheus → Grafana.

_Reproduce: `make observability` (after `make serve` + load + `make drift`)_
