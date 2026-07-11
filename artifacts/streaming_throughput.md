# Phase 3 — streaming throughput & online-feature latency

200,000 real test-window events replayed through Kafka (`source=replay`, stated honestly). Single consumer, single Redis, laptop.

| measure | value | target |
|---|---|---|
| producer rate (firehose) | 156,755 ev/s | — |
| consumer sustained rate | **14,317 ev/s** | ≥ 5,000 |
| consumer duplicates (fresh group) | 57561 | counted, not assumed |
| kill/restart redelivered dupes | 57561 | absorbed by dedupe gate |
| feature read P50 / P95 / P99 | 0.137 / 0.175 / **0.229 ms** | P99 < 1 ms |
| distinct users with online state | 5,687 | — |
| redis keys after restart phase | 171,490 | — |

Kill/restart: consume half, exit, restart the SAME consumer group — Kafka redelivers from the last commit (at-least-once for real); the deterministic-id dedupe gate absorbs the overlap. State equivalence under full redelivery is unit-tested (`test_restart_equivalence`).

Consciously not added: Spark/Flink (this meets the target), Kafka exactly-once transactions (complexity >> value at this scale) — MASTER_SPEC rule 6.

_Reproduce: `make throughput`_
