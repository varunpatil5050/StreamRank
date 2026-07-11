"""Per-stage latency budget (plan §8.1) -> artifacts/latency_budget.md.

Drives the funnel in-process on random eligible users (isolating model/serving cost from
HTTP framing) and reports P50/P95/P99 per stage against the budget. The k6 open-loop HTTP
load test (throughput + tail under concurrency) is a separate Phase 6 artifact.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl

from streamrank.config import load_config, processed_dir

BUDGET_P95 = {"features": 5, "retrieve": 15, "rank": 25, "rerank": 5, "total": 60}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--ranker", default="main")
    ap.add_argument("--out", default="artifacts/latency_budget.md")
    args = ap.parse_args()

    from streamrank.serving.funnel import Funnel
    from streamrank.serving.history import HistoryProvider
    from streamrank.serving.state import ServingState

    state = ServingState(ranker_run=args.ranker)
    funnel = Funnel(state, HistoryProvider(state))

    dcfg = load_config("config/data.yaml")
    test = pl.read_parquet(processed_dir(dcfg) / "test.parquet")
    users = test["user_id"].unique().to_numpy()
    rng = np.random.default_rng(dcfg["seed"])
    picks = rng.choice(users, size=args.requests + args.warmup, replace=True)
    ts = int(test["ts"].max())

    stages = ["features", "retrieve", "rank", "rerank", "total"]
    samples: dict[str, list[float]] = {s: [] for s in stages}
    server_ms = []
    for i, u in enumerate(picks):
        t0 = time.perf_counter()
        resp = funnel.recommend(int(u), ts, 10)
        wall = (time.perf_counter() - t0) * 1000
        if i < args.warmup:
            continue
        for s in stages:
            if s in resp["stage_latencies_ms"]:
                samples[s].append(resp["stage_latencies_ms"][s])
        server_ms.append(wall)

    def pct(x, p):
        return float(np.percentile(x, p)) if x else float("nan")

    lines = [
        "# Phase 2 — per-stage latency budget",
        "",
        f"Funnel driven in-process, {args.requests} requests on random test users "
        f"(warmup {args.warmup}), ranker=`{args.ranker}`, retrieval=Flat. macOS, CPU "
        "(TorchScript). k6 HTTP load test is a Phase 6 artifact.",
        "",
        "| stage | P50 ms | P95 ms | P99 ms | budget P95 | pass |",
        "|---|---|---|---|---|---|",
    ]
    for s in stages:
        p50, p95, p99 = pct(samples[s], 50), pct(samples[s], 95), pct(samples[s], 99)
        b = BUDGET_P95.get(s)
        ok = "✅" if (b is None or p95 <= b) else "⚠️"
        btxt = f"{b}" if b is not None else "—"
        lines.append(f"| {s} | {p50:.2f} | {p95:.2f} | {p99:.2f} | {btxt} | {ok} |")
    lines += [
        "",
        f"End-to-end wall (incl. Python overhead): P50 {pct(server_ms, 50):.2f} / "
        f"P95 {pct(server_ms, 95):.2f} / P99 {pct(server_ms, 99):.2f} ms.",
        "",
        "_Reproduce: `make latency`_",
    ]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
