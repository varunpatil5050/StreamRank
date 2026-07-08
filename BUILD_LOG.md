# BUILD_LOG

Raw material for `WRITEUP.md`. One entry per phase boundary (MASTER_SPEC rule 10):
what was built, headline numbers **with baselines**, and at least one honest
"what didn't work / what surprised us."

---

## Phase 0 — Foundation, Data & Schemas (2026-07-08)

### Built
- Repo scaffold: `pyproject` (py3.11+, polars/numpy/pyarrow), `Makefile` targets for every
  stage, compose stack (Kafka KRaft, Redis, Postgres, MLflow, Prometheus, Grafana) up with
  one command; Kafka topics `interactions.raw` (8 partitions) + `recs.served` (4) created
  with 7-day retention.
- **Metrics module first** (`src/streamrank/metrics/`): Recall@K, NDCG@K (graded + binary),
  MRR@K, MAP@K + popularity / most-recent / random baselines. 19 unit + property tests
  (perfect-ranking NDCG=1, recall monotone in K, tail-permutation invariance, hand-computed
  fixtures, undefined-user exclusion semantics).
- KuaiRec 2.0 ingested (Zenodo): big matrix **12,530,806 interactions** (0 rows dropped),
  7,176 users × 10,728 items, 2020-06-23 → 2020-09-09. Small matrix kept in full
  (4,676,570 rows) as the reward oracle. SHA-256 `data/MANIFEST.json`.
- **Chronological split** at global time boundaries (pinned in `config/data.yaml`:
  train_end=1598650255, val_end=1598870571 → 10.02M / 1.25M / 1.25M rows). Leakage
  assertion runs at every entrypoint; a pytest proves it **fires on a random split**.
- Labels (plan §3.3): `engaged` (τ=1.0 → 34.2% positive rate on train; sensitivity
  τ∈{0.7,1.0,2.0} → 51.5%/33.8%/7.5% committed), `w_clip`, duration-decile `q_w`
  (train-fit CDFs, verified ∈[0,1], monotone within decile, covers unseen items).
- EDA artifacts (`artifacts/eda/`): watch-ratio distribution (p99=4.79 ⇒ clip at 3 justified),
  **duration confound measured**: median watch_ratio 1.84 (shortest decile) → 0.15 (longest)
  — a 12× spread; q_w label design is empirically required, not stylistic.
- Postgres schema v001 applied via migration (items, users, interactions, experiments with
  NOT NULL baseline columns, schema_migrations).
- Phase 0 acceptance table (`artifacts/phase0_baseline_table.md`), 6,866 eligible test users:

| model | Recall@100 | Recall@500 | NDCG@100 | MRR@100 | MAP@100 |
|---|---|---|---|---|---|
| random | 0.0082 | 0.0416 | 0.0071 | 0.0219 | 0.0005 |
| most-recent | **0.0381** | **0.1934** | **0.0357** | **0.0914** | **0.0042** |
| popularity | 0.0048 | 0.0269 | 0.0045 | 0.0140 | 0.0003 |

### Honest notes (what didn't work / surprised us)
1. **All-time popularity is worse than random** on this split. Catalog churn dominates:
   test-window engagement concentrates on items that barely existed in the train window, so
   2-month cumulative popularity is anti-signal, while most-recent wins by ~7×. Consequences:
   (a) freshness features are load-bearing, (b) the retrieval bar to beat is most-recent
   (0.193 Recall@500), not popularity, (c) a *windowed*-popularity baseline (last 7 train
   days) should be added in Phase 1 as the honest strong baseline.
2. **First ingest silently shrank the oracle.** The timestamp filter dropped 182k
   small-matrix rows (~3.9%) — but the oracle is keyed (user, item); ts is irrelevant there.
   Fixed (`require_ts=False`); oracle kept complete. Lesson: filters justified for one
   consumer can quietly damage another.
3. **KuaiRec durations are milliseconds**, not seconds — caught reviewing the decile stats
   (median "4005 s" ≈ 67 min is not a short video). EDA column renamed `dur_ms`.
4. `bitnami/kafka` no longer exists on Docker Hub (Broadcom catalog removal) → official
   `apache/kafka:3.9.0`. MLflow's backend store collides with our `experiments` table →
   MLflow got its own database. macOS AirPlay owns port 5000 → MLflow on 5001.

### Acceptance criteria — all pass
- `make data` reproduces parquet + split from scratch; leakage assertion passes, and
  demonstrably fails on a random split (pytest).
- Metrics harness emits the baseline table on random predictions before any model exists.
- Postgres migration applies cleanly (`schema_migrations` = 001).
- 19/19 tests pass; ruff clean; all 6 compose services healthy.

**STOP — awaiting human approval for Phase 1 (two-tower retrieval + ANN).**
