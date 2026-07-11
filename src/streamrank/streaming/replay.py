"""Replay producer (plan §7): test-window interactions -> Kafka, honestly.

The stream is a REPLAY of real logged events (`source=replay`, stated in WRITEUP) at
`--speed`x logged time (60x: a logged day ~ 24 wall-min). `--speed 0` = firehose (bench).
`--inject-shift CAT --shift-boost N` oversamples a category by emitting each matching
event N times with jittered ids — the synthetic distribution shift Phase 5's drift
detector must catch (and must stay silent without).
"""

from __future__ import annotations

import argparse
import json
import time

import polars as pl
from confluent_kafka import Producer

from streamrank.config import load_config, processed_dir
from streamrank.streaming.events import TOPIC_INTERACTIONS, InteractionEvent


def load_events(dcfg, users: list[int] | None, limit: int, shift_cat: int | None):
    proc = processed_dir(dcfg)
    df = pl.read_parquet(proc / "test.parquet").sort("ts")
    if users:
        df = df.filter(pl.col("user_id").is_in(users))
    if limit:
        df = df.head(limit)
    cats = None
    if shift_cat is not None:
        items = pl.read_parquet(proc / "retrieval" / "item_features.parquet")
        cats = dict(zip(items["item_id"].to_list(), items["cat_id"].to_list(), strict=True))
    return df, cats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--topic", default=TOPIC_INTERACTIONS)
    ap.add_argument("--speed", type=float, default=60.0, help="0 = firehose")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--users", type=int, nargs="*", default=None)
    ap.add_argument("--inject-shift", type=int, default=None, help="category id to boost")
    ap.add_argument("--shift-boost", type=int, default=5)
    args = ap.parse_args()

    dcfg = load_config("config/data.yaml")
    df, cats = load_events(dcfg, args.users, args.limit, args.inject_shift)
    producer = Producer({"bootstrap.servers": args.bootstrap,
                         "linger.ms": 5, "batch.num.messages": 10_000})

    n_sent = 0
    t0 = time.time()
    prev_ts = None
    for row in df.iter_rows(named=True):
        if args.speed > 0 and prev_ts is not None:
            gap = (row["ts"] - prev_ts) / args.speed
            if 0 < gap < 30:
                time.sleep(gap)
        prev_ts = row["ts"]
        ev = InteractionEvent.make(
            row["user_id"], row["item_id"], row["ts"], row["watch_ratio"], "replay")
        copies = 1
        if cats is not None and cats.get(row["item_id"], -1) == args.inject_shift:
            copies = args.shift_boost
        for c in range(copies):
            e = ev if c == 0 else InteractionEvent.make(
                row["user_id"], row["item_id"], row["ts"] + c, row["watch_ratio"], "replay")
            while True:
                try:
                    producer.produce(args.topic, key=e.user_id, value=e.to_json())
                    break
                except BufferError:      # local queue full -> drain and retry
                    producer.poll(0.5)
            n_sent += 1
        if n_sent % 20_000 < copies:
            producer.poll(0)
            print(json.dumps({"sent": n_sent,
                              "rate_eps": round(n_sent / max(time.time() - t0, 1e-9), 1)}),
                  flush=True)
    producer.flush(30)
    wall = time.time() - t0
    print(json.dumps({"final": True, "sent": n_sent, "wall_s": round(wall, 2),
                      "rate_eps": round(n_sent / max(wall, 1e-9), 1)}), flush=True)


if __name__ == "__main__":
    main()
