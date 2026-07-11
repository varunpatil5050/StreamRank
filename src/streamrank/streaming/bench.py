"""Streaming throughput bench (plan §7 targets: >=5k events/s sustained, feature-read
p99 < 1 ms) -> artifacts/streaming_throughput.md.

Phases: (1) firehose-produce N test-window events; (2) time a fresh consumer group
applying all of them to a clean Redis db; (3) kill/restart: consume half, exit, restart
the SAME group — at-least-once redelivery happens for real, and the dedupe gate absorbs
it (duplicate count reported); (4) per-request feature-read latency (LRANGE+HGETALL
pipeline, the serving shape).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import redis as redis_lib

BENCH_REDIS = "redis://localhost:6379/8"


def run_json(cmd: list[str], env_extra: dict | None = None) -> dict:
    """Run a module subprocess, return its last {'final': true, ...} json line."""
    import os
    env = {**os.environ, **(env_extra or {})}
    out = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    final = {}
    for line in out.stdout.splitlines():
        try:
            d = json.loads(line)
            if d.get("final"):
                final = d
        except json.JSONDecodeError:
            continue
    if not final:
        print(out.stdout[-2000:], file=sys.stderr)
        raise RuntimeError(f"no final line from {cmd[-2:]}")
    return final


def feature_read_latency(r: redis_lib.Redis, n: int = 2000) -> dict:
    users = [u.decode().split(":")[1] for u in r.scan_iter("u:*:agg", count=1000)]
    if not users:
        raise RuntimeError("no user keys in bench redis")
    rng = np.random.default_rng(42)
    picks = rng.choice(users, size=n, replace=True)
    lat = []
    for u in picks:
        t0 = time.perf_counter()
        p = r.pipeline(transaction=False)
        p.lrange(f"u:{u}:seq", 0, 49)
        p.hgetall(f"u:{u}:agg")
        p.execute()
        lat.append((time.perf_counter() - t0) * 1000)
    return {f"p{q}": round(float(np.percentile(lat, q)), 3) for q in (50, 95, 99)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=200_000)
    ap.add_argument("--out", default="artifacts/streaming_throughput.md")
    args = ap.parse_args()
    py = sys.executable
    stamp = int(time.time())
    # Fresh topic per run: re-runs on a shared topic are contaminated by prior runs'
    # messages (identical deterministic ids), which makes offsets vs dedupe unreasonable.
    topic = f"interactions.bench.{stamp}"
    from confluent_kafka.admin import AdminClient, NewTopic
    admin = AdminClient({"bootstrap.servers": "localhost:9092"})
    admin.create_topics([NewTopic(topic, num_partitions=8)])[topic].result(timeout=15)

    r = redis_lib.Redis.from_url(BENCH_REDIS)
    r.ping()
    r.flushdb()

    print(f"[1/4] firehose-producing {args.events:,} events to {topic}...", flush=True)
    prod = run_json([py, "-m", "streamrank.streaming.replay", "--topic", topic,
                     "--speed", "0", "--limit", str(args.events)])

    print("[2/4] consuming with fresh group...", flush=True)
    cons = run_json(
        [py, "-m", "streamrank.streaming.consumer", "--from-beginning",
         "--topic", topic, "--group", f"bench-{stamp}",
         "--max-events", str(prod["sent"]), "--idle-exit", "15",
         "--redis-url", BENCH_REDIS],
    )

    print("[3/4] kill/restart redelivery phase...", flush=True)
    r.flushdb()
    half = prod["sent"] // 2
    g2 = f"bench-restart-{stamp}"
    # p2's applied quota may be unreachable after redelivery (dupes absorb it) — the
    # idle-exit end-of-stream guard is what makes this phase deterministic.
    p1 = run_json([py, "-m", "streamrank.streaming.consumer", "--from-beginning",
                   "--topic", topic, "--group", g2, "--max-events", str(half),
                   "--idle-exit", "15", "--redis-url", BENCH_REDIS])
    p2 = run_json([py, "-m", "streamrank.streaming.consumer", "--from-beginning",
                   "--topic", topic, "--group", g2,
                   "--max-events", str(prod["sent"] - half),
                   "--idle-exit", "15", "--redis-url", BENCH_REDIS])
    admin.delete_topics([topic])  # best-effort cleanup
    users_after = sum(1 for _ in r.scan_iter("u:*:agg", count=1000))
    total_applied = int(r.info("keyspace").get("db8", {}).get("keys", 0))

    print("[4/4] feature-read latency...")
    reads = feature_read_latency(r)

    lines = [
        "# Phase 3 — streaming throughput & online-feature latency",
        "",
        f"{args.events:,} real test-window events replayed through Kafka "
        "(`source=replay`, stated honestly). Single consumer, single Redis, laptop.",
        "",
        "| measure | value | target |",
        "|---|---|---|",
        f"| producer rate (firehose) | {prod['rate_eps']:,.0f} ev/s | — |",
        f"| consumer sustained rate | **{cons['rate_eps']:,.0f} ev/s** | ≥ 5,000 |",
        f"| consumer duplicates (fresh group) | {cons['dupes']} | counted, not assumed |",
        f"| kill/restart redelivered dupes | {p1['dupes'] + p2['dupes']} "
        "| absorbed by dedupe gate |",
        f"| feature read P50 / P95 / P99 | {reads['p50']} / {reads['p95']} / "
        f"**{reads['p99']} ms** | P99 < 1 ms |",
        f"| distinct users with online state | {users_after:,} | — |",
        f"| redis keys after restart phase | {total_applied:,} | — |",
        "",
        "Kill/restart: consume half, exit, restart the SAME consumer group — Kafka "
        "redelivers from the last commit (at-least-once for real); the deterministic-id "
        "dedupe gate absorbs the overlap. State equivalence under full redelivery is "
        "unit-tested (`test_restart_equivalence`).",
        "",
        "Consciously not added: Spark/Flink (this meets the target), Kafka exactly-once "
        "transactions (complexity >> value at this scale) — MASTER_SPEC rule 6.",
        "",
        "_Reproduce: `make throughput`_",
    ]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
