# Kafka topics

| Topic | Key | Partitions | Retention | Value schema | Producers | Consumers |
|---|---|---|---|---|---|---|
| `interactions.raw` | `user_id` | 8 | 7 d | `interaction_event.avsc` | replay producer, `/feedback` endpoint | `online-features` consumer group (→ Redis), drift sampler |
| `recs.served` | `user_id` | 4 | 7 d | `rec_served.avsc` | serving API (async, off the request path) | OPE jobs, reward-join for (stretch) incremental training |

Design notes
- **Keyed by `user_id`** → per-user ordering within a partition, which the rolling
  session features in Redis require for correctness.
- Wire format in v1 is JSON matching these Avro contracts; the `.avsc` files are the
  documented contract. A schema registry is consciously out of scope at portfolio
  scale — one sentence in `WRITEUP.md` says so (MASTER_SPEC §3 spirit: cut and justify).
- `interactions.raw` carries both replayed logged events (`source=replay`) and live
  demo events (`source=live`) so no analysis can ever silently mix them.
- `recs.served` exists because OPE and any online-learning join need the *decision log*
  (slate, scores, arm, propensity), not just outcomes. If it isn't logged at decision
  time, it cannot be reconstructed later.
