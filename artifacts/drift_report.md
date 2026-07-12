# Phase 5 — drift detection (PSI features + KL embeddings)

Reference = train window. PSI thresholds: warn ≥ 0.1, alert ≥ 0.2 (industry convention). Bins are reference quantiles (shared partition).

| signal | window | PSI | flag |
|---|---|---|---|
| watch_ratio | control | 0.0042 | 🟢 ok |
| watch_ratio | shift(cat=8) | 0.0015 | 🟢 ok |
| hour | control | 0.0209 | 🟢 ok |
| category | control | 0.0184 | 🟢 ok |
| category | shift(cat=8) | 0.2781 | 🔴 alert |
| item-embedding (PCA-1) | control | 0.1780 (KL) | 🟡 warn |

**Two-sided acceptance**: fires on injected shift = **True**, silent on control = **True**. Both hold — the detector discriminates real drift from noise.

Drift gauges (`streamrank_drift_psi{feature=...}`) are exported to Prometheus; the Grafana dashboard renders them live. The replay producer's `--inject-shift` mode (Phase 3) is the live counterpart of this offline proof.

_Reproduce: `make drift` (control) · `make drift-shift` (injected)_
