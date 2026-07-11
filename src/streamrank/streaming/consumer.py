"""Online-features consumer (plan §7): Kafka `interactions.raw` -> Redis.

Correctness model: delivery is AT-LEAST-ONCE (auto-commit) and `LPUSH` is not idempotent,
so every apply is gated by `SET event:{id} NX` — a duplicate delivery (rebalance, restart,
re-replay) is counted and skipped. The measured duplicate rate is a bench artifact, not an
assumption. Kafka exactly-once transactions were consciously rejected: complexity >> value
at this scale (writeup line).

Redis writes per event (one pipeline):
- u:{uid}:seq     LPUSH "item:ts:wclip", LTRIM to max_len   (feeds SeqRank's sequence)
- u:{uid}:agg     HINCRBY cnt / engaged, HINCRBYFLOAT w_sum, HSET last_ts
- i:{iid}:s:{hr}  HINCRBY imp / engaged per UTC-hour bucket, EXPIRE 2h
                  (readers sum current+previous bucket => rolling ~1h stats without a
                  decay job; monitoring/drift consumers only — the ranker head keeps its
                  batch scalars until a retrain includes online variants, else §8.3 skew)
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time

import redis as redis_lib
from confluent_kafka import Consumer

from streamrank.streaming.events import TOPIC_INTERACTIONS, InteractionEvent

MAX_SEQ = 50
ENGAGED_TAU = 1.0  # mirrors config labels.tau


def _apply_ops(p, ev: InteractionEvent) -> None:
    w = ev.watch_ratio if ev.watch_ratio is not None else 0.0
    w_clip = max(0.0, min(w, 3.0))
    engaged = int(w >= ENGAGED_TAU)
    hour = ev.ts // 3600
    p.lpush(f"u:{ev.user_id}:seq", f"{ev.item_id}:{ev.ts}:{w_clip}")
    p.ltrim(f"u:{ev.user_id}:seq", 0, MAX_SEQ - 1)
    p.expire(f"u:{ev.user_id}:seq", 7 * 86400)
    p.hincrby(f"u:{ev.user_id}:agg", "cnt", 1)
    p.hincrby(f"u:{ev.user_id}:agg", "engaged", engaged)
    p.hincrbyfloat(f"u:{ev.user_id}:agg", "w_sum", w_clip)
    p.hset(f"u:{ev.user_id}:agg", "last_ts", ev.ts)
    p.hincrby(f"i:{ev.item_id}:s:{hour}", "imp", 1)
    p.hincrby(f"i:{ev.item_id}:s:{hour}", "engaged", engaged)
    p.expire(f"i:{ev.item_id}:s:{hour}", 7200)


def apply_batch(r: redis_lib.Redis, events: list[InteractionEvent],
                dedupe_ttl: int = 3600) -> tuple[int, int]:
    """Apply a batch with 2 Redis round trips total: one pipelined SETNX gate for all
    dedupes, one pipeline for all surviving applies. The per-event version (2 RTTs each)
    measured ~2 orders of magnitude under the 5k ev/s target — RTT count, not Redis
    op cost, is the budget. Returns (applied, duplicates)."""
    if not events:
        return 0, 0
    p = r.pipeline(transaction=False)
    for ev in events:
        p.set(f"event:{ev.event_id}", 1, nx=True, ex=dedupe_ttl)
    gates = p.execute()
    fresh = [ev for ev, ok in zip(events, gates, strict=True) if ok]
    if fresh:
        p = r.pipeline(transaction=False)
        for ev in fresh:
            _apply_ops(p, ev)
        p.execute()
    return len(fresh), len(events) - len(fresh)


def apply_event(r: redis_lib.Redis, ev: InteractionEvent, dedupe_ttl: int = 3600) -> bool:
    """Single-event path (serving fallback + tests); returns False on duplicate."""
    applied, _ = apply_batch(r, [ev], dedupe_ttl)
    return applied == 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default=os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092"))
    ap.add_argument("--redis-url", default=os.environ.get("REDIS_URL",
                                                          "redis://localhost:6379/0"))
    ap.add_argument("--group", default="online-features")
    ap.add_argument("--topic", default=TOPIC_INTERACTIONS)
    ap.add_argument("--max-events", type=int, default=0, help="exit after N applied (bench)")
    ap.add_argument("--idle-exit", type=int, default=0,
                    help="exit after N consecutive empty polls (bench end-of-stream guard: "
                         "max-events counts APPLIED events, and redelivered duplicates after "
                         "a restart mean the quota may be unreachable — without this the "
                         "consumer polls an empty stream forever, which is how the first "
                         "bench design hung)")
    ap.add_argument("--from-beginning", action="store_true")
    args = ap.parse_args()

    r = redis_lib.Redis.from_url(args.redis_url)
    r.ping()
    consumer = Consumer({
        "bootstrap.servers": args.bootstrap,
        "group.id": args.group,
        "auto.offset.reset": "earliest" if args.from_beginning else "latest",
        "enable.auto.commit": True,
    })
    consumer.subscribe([args.topic])

    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    processed = dupes = errors = idle = 0
    t0 = last_report = t_last_applied = time.time()
    while running:
        msgs = consumer.consume(num_messages=500, timeout=1.0)
        if not msgs:
            idle += 1
            if args.idle_exit and idle >= args.idle_exit:
                print(json.dumps({"idle_exit": True}), flush=True)
                break
            continue
        idle = 0
        batch = []
        for m in msgs:
            if m is None or m.error():
                continue
            try:
                batch.append(InteractionEvent.from_json(m.value()))
            except (json.JSONDecodeError, TypeError):
                errors += 1
        applied, dup = apply_batch(r, batch)
        processed += applied
        dupes += dup
        if applied:
            t_last_applied = time.time()
        now = time.time()
        if now - last_report >= 5:
            rate = processed / max(now - t0, 1e-9)
            print(json.dumps({"processed": processed, "dupes": dupes, "errors": errors,
                              "rate_eps": round(rate, 1)}), flush=True)
            last_report = now
        if args.max_events and processed >= args.max_events:
            break
    consumer.close()
    active = t_last_applied - t0  # excludes trailing idle-exit silence (honest rate)
    print(json.dumps({"final": True, "processed": processed, "dupes": dupes,
                      "errors": errors, "wall_s": round(time.time() - t0, 2),
                      "rate_eps": round(processed / max(active, 1e-9), 1)}), flush=True)


if __name__ == "__main__":
    main()
