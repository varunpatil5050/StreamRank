"""Render the Grafana dashboard's key panels from LIVE Prometheus data -> a committed
figure (artifacts/grafana_dashboard.png) + artifacts/observability.md.

The provisioned Grafana dashboard (monitoring/grafana/provisioning/dashboards/streamrank.json,
live at http://localhost:3000/d/streamrank-main) is the real interactive artifact. This
script exists because a committed PNG needs a browser to capture Grafana; instead it queries
the SAME Prometheus series the dashboard panels use and renders them with matplotlib — the
numbers are the real scraped metrics, not a mock. Run after generating serving load +
`make drift`.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests

PROM = "http://localhost:9090/api/v1/query"


def q(expr: str):
    r = requests.get(PROM, params={"query": expr}, timeout=5).json()
    return r["data"]["result"]


def scalar(expr: str, default=float("nan")) -> float:
    res = q(expr)
    return float(res[0]["value"][1]) if res else default


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-png", default="artifacts/grafana_dashboard.png")
    ap.add_argument("--out-md", default="artifacts/observability.md")
    args = ap.parse_args()

    lat = {p: 1000 * scalar(
        f"histogram_quantile(0.{p:02d}, sum(rate("
        f"streamrank_request_duration_seconds_bucket{{stage=\"total\"}}[5m])) by (le))")
        for p in (50, 95, 99)}
    stages = ["features", "retrieve", "rank", "rerank", "total"]
    stage_p95 = {s: 1000 * scalar(
        "histogram_quantile(0.95, sum(rate(streamrank_request_duration_seconds_bucket"
        f"{{stage=\"{s}\"}}[5m])) by (le))") for s in stages}
    arms = {r["metric"].get("arm", "?"): float(r["value"][1])
            for r in q("sum(streamrank_bandit_arm_total) by (arm)")}
    drift = {(r["metric"].get("feature"), r["metric"].get("window")): float(r["value"][1])
             for r in q("streamrank_drift_psi")}
    total_reqs = scalar("sum(streamrank_requests_total)", 0)

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle("StreamRank — observability snapshot (live Prometheus data)", fontsize=13)

    ax[0, 0].bar(list(stage_p95), list(stage_p95.values()), color="#378ADD")
    ax[0, 0].axhline(60, ls="--", c="r", lw=1, label="budget 60ms")
    ax[0, 0].set_title("per-stage p95 latency (ms)")
    ax[0, 0].legend(fontsize=8)

    ax[0, 1].bar([f"p{p}" for p in lat], list(lat.values()), color="#1D9E75")
    ax[0, 1].set_title("end-to-end latency (ms)")

    if arms:
        ax[1, 0].pie(list(arms.values()), labels=list(arms), autopct="%1.0f%%",
                     colors=["#378ADD", "#1D9E75", "#EF9F27", "#D4537E"])
    ax[1, 0].set_title(f"bandit arm distribution ({int(total_reqs)} reqs)")

    dl = list(drift)
    colors = ["#E24B4A" if drift[k] >= 0.2 else "#EF9F27" if drift[k] >= 0.1 else "#639922"
              for k in dl]
    ax[1, 1].barh([f"{f}/{w}" for f, w in dl], [drift[k] for k in dl], color=colors)
    ax[1, 1].axvline(0.2, ls="--", c="r", lw=1, label="alert 0.2")
    ax[1, 1].set_title("drift PSI by feature")
    ax[1, 1].legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=120)
    plt.close(fig)

    lines = [
        "# Phase 5 — observability",
        "",
        "Live interactive dashboard: **http://localhost:3000/d/streamrank-main** "
        "(Grafana, anonymous viewer enabled; provisioned from "
        "`monitoring/grafana/provisioning/`). `artifacts/grafana_dashboard.png` renders the "
        "key panels from the same live Prometheus series (a browser is needed to screenshot "
        "Grafana itself; the numbers here are the real scraped metrics).",
        "",
        "Snapshot values at capture:",
        "",
        f"- end-to-end latency: p50 {lat[50]:.2f} / p95 {lat[95]:.2f} / p99 {lat[99]:.2f} ms",
        "- per-stage p95: "
        + ", ".join(f"{s} {stage_p95[s]:.2f}ms" for s in stages),
        f"- bandit arms: {', '.join(f'{a}={int(c)}' for a, c in arms.items())}",
        "- drift PSI: "
        + ", ".join(f"{f}/{w}={v:.3f}" for (f, w), v in drift.items()),
        f"- total requests scraped: {int(total_reqs)}",
        "",
        "Panels: request rate, end-to-end + per-stage latency percentiles, bandit arm "
        "distribution, fallbacks, drift PSI (thresholded), cache hit rate, consumer lag. "
        "Data flow: serving `/metrics` + offline drift job → Pushgateway → Prometheus → "
        "Grafana.",
        "",
        "_Reproduce: `make observability` (after `make serve` + load + `make drift`)_",
    ]
    Path(args.out_md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
