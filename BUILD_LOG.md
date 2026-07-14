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

---

## Phase 1 — Two-Tower Retrieval + ANN (2026-07-09)

### Built
- **Two-tower retriever** (`src/streamrank/retrieval/`): item tower (id ++ category ++
  duration-decile embeddings → MLP → L2-norm) and user tower (masked mean-pool of last 50
  engaged items ++ hour → MLP → L2-norm), sharing the item table. Sampled-softmax loss over
  in-batch negatives with duplicate-positive masking + optional log-Q correction + optional
  hard-negative mining. Trained on MPS, MLflow-tracked (with a no-op fallback so a down
  tracking server never blocks training). 3.42M training examples from engaged interactions.
- **Pre-registered ablations R1a/R1b/R2** (test split, 6,866 eligible users; beats-both-
  baselines gate on Recall@100):

| model | Recall@100 | Recall@500 | NDCG@100 | MRR@100 | R@500 head | R@500 tail |
|---|---|---|---|---|---|---|
| random | 0.0083 | 0.0421 | 0.0071 | 0.0220 | 0.0320 | 0.0626 |
| popularity (all-time) | 0.0049 | 0.0275 | 0.0046 | 0.0144 | 0.4210 | 0.0000 |
| most-recent | 0.0436 | 0.2157 | 0.0412 | 0.0994 | 0.2688 | 0.1073 |
| popularity (7d window) | 0.0576 | 0.2460 | 0.0533 | 0.1195 | 0.3567 | 0.0054 |
| two-tower R1a (in-batch) | 0.0583 | 0.2295 | 0.0486 | 0.0921 | 0.0728 | 0.1834 |
| **two-tower R1b (+log-Q)** | **0.0989** | **0.2978** | **0.0877** | **0.1707** | 0.3180 | 0.1459 |
| two-tower R2 (+hard neg) | 0.0983 | 0.2975 | 0.0878 | 0.1758 | 0.3193 | 0.1470 |

- **Serving retriever = R1b** (`models/retrieval/serving/`): best Recall@100, tied with R2 at
  1/3 R2's training cost. FAISS `IndexFlatIP` for serving; IVF-PQ built only as a scaling
  study (`artifacts/retrieval_ann_study.md`, `ann_curves.png`).
- **ANN study (A8):** Flat = recall 1.0, **P95 0.226 ms/query**, 2.7 MB. Best IVF-PQ
  (IVF64,PQ16,probe32) = recall 0.846 at P95 0.093 ms — trades 15% recall to save 0.13 ms,
  i.e. nothing. 24 IVF-PQ configs + Flat ceiling committed; crossover math (~1e6–1e7 items)
  in the artifact. Exact search is provably optimal at this catalog size.

### Headline numbers (with baselines — rule 1)
- **R1b beats the strongest baseline (7-day windowed popularity) by +72% on Recall@100**
  (0.0989 vs 0.0576) and +21% on Recall@500 (0.2978 vs 0.2460); vs most-recent it is +127%
  on Recall@100. NDCG@100 0.0877 vs 0.0533 — the ranking inside the retrieved set is much
  better too.

### Honest notes (what didn't work / surprised us)
1. **Hard-negative mining bought nothing** (R2 0.0983 vs R1b 0.0989 on test — a tie) **at 3×
   the training cost** (epochs 25 s → 85 s once mining began). Likely cause: KuaiRec is dense
   (~16%), so items mined as "hard negatives" from the top non-engaged ranks are frequently
   *false* negatives — the exact risk flagged in plan §4.3, now measured. Decision: ship the
   simpler R1b. A textbook case of a "best-practice" layer that a benchmark, not a claim,
   showed to be dead weight here.
2. **log-Q correction was the whole game.** R1a (no correction) peaked at epoch 0 then decayed
   (val 0.111 → 0.101) — unstable; R1b climbed to a stable plateau (val 0.190) and is +70% on
   test Recall@100 (0.0989 vs R1a 0.0583). The correction both lifted and stabilized training.
3. **The windowed-popularity baseline I added is genuinely strong** and beats the two-tower
   *on head items* (R@500 head 0.357 vs 0.318). The learned model earns its keep on the
   **tail**: window-popularity tail R@500 = 0.0054 (≈0), R1b = 0.146. Honest read — popularity
   is an excellent prior for hits; the two-tower's value is long-tail generalization, which is
   exactly what retrieval in a churning short-video catalog needs. Had I kept only the weak
   all-time-popularity/most-recent baselines, the win would have looked easier than it is.
4. **Profiling win:** first training run projected ~4 min/epoch. Profiling showed 63% of step
   time was host-side padded-history assembly (a Python gather per step) + a per-step GPU sync
   from loss logging. Fix: precompute the full history matrix once (685 MB, 1 s) + accumulate
   loss on-device, sync once/epoch → **27 s/epoch, ~9× faster** (equivalence unit-tested).
5. **Infra:** the laptop idle-slept mid-run (same cause as Phase 0's Docker death); now held
   off with `caffeinate` for the duration of long jobs.

### Acceptance criteria — all pass
- Recall@100 beats both mandated baselines (0.0989 vs 0.0576 windowed-pop, 0.0436 most-recent,
  0.0049 all-time-pop), committed to `artifacts/retrieval_benchmark.md`.
- Recall-vs-index-size curve with ≥2 PQ settings + Flat ceiling committed (`ann_curves.png`,
  `retrieval_ann_study.md`).
- P95 retrieval latency recorded (Flat 0.226 ms/query).
- Retrieval unit tests pass (29/29 total; ruff clean).

**STOP — awaiting human approval for Phase 2 (SeqRank ranker + serving funnel + API).**

---

## Phase 2 — SeqRank Ranker + Serving Funnel + API (2026-07-10) — MVP COMPLETE

### Built
- **SeqRank** (plan §5, amendment A1): 2-layer causal transformer over the last 50 events
  (token = item ∥ watch-bucket ∥ Δt-bucket embeddings), session embedding read at the last
  valid position; light candidate head (encoder ×1 / head ×N serving split); multi-task
  BCE(engaged) + CE(duration-debiased watch quantile q_w). 1.07M params. Trained on all
  10M logged impressions (KuaiRec logs true exposure — engaged=0 rows are real negatives;
  no sampling needed at this layer). TorchScript export (encoder + head separately).
- **Baselines:** LightGBM (val AUC 0.7407, saturates in 5 boosting rounds) +
  no-personalization, on the identical non-sequential feature set
  (`config/features.yaml` governs every feature with a leakage note).
- **Serving funnel** (FastAPI): features (Redis, batch fallback) → retrieve 500 (exact
  numpy index) → rank 50 (TorchScript SeqRank) → serve k, per-stage deadlines +
  fallback ladder; `/recommend` `/feedback` `/healthz` `/metrics` per the OpenAPI
  contract. Live-update demo works over HTTP: 3 strong watch events via `/feedback`
  visibly reshuffle the next slate. Thin Streamlit demo (`demo/app.py`).

### Headline numbers (test split; baselines per rule 1)

**Oracle candidates** (rank the logged impressions; 6,848 users):

| model | AUC | NDCG@10 | wNDCG@10 |
|---|---|---|---|
| no-personalization | 0.4475 | 0.2506 | 0.2856 |
| LightGBM | 0.6989 | 0.5794 | 0.5365 |
| **SeqRank** | **0.8406** | **0.7147** | 0.6271 |
| K1 mean-pool | 0.8316 | 0.6924 | 0.6187 |
| K3 BCE-only | 0.8346 | 0.7159 | 0.6391 |
| SeqRank + mixed negs | 0.6209 | 0.5938 | 0.5075 |

**Funnel candidates** (K6 — retrieve 500 → rank; the deployed system):

| model | Recall@10 | NDCG@10 |
|---|---|---|
| retrieval order (no ranker) | 0.0126 | 0.0654 |
| SeqRank (impressions-only) | 0.0049 | 0.0315 |
| **SeqRank + mixed negatives (SERVES)** | **0.0127** | **0.0832** |

**Latency budget** (2,000 requests, CPU TorchScript): total **P95 = 2.60 ms** vs 60 ms
budget (features 0.97 / retrieve 0.45 / rank 1.33 P95). 23× headroom before Phase 3 adds
online features.

### The findings (what didn't work / what surprised us)
1. **The phase's biggest result: stage-wise sample-selection bias, measured then fixed.**
   SeqRank trained on impressions only is a superb on-exposure ranker (+14 AUC pts over
   LightGBM) yet DEGRADED the real funnel below no-ranking (Recall@10 0.0049 vs 0.0126) —
   its scores are uncalibrated off the exposure distribution. Mixing 25% random-catalog
   negatives into training restored retrieval-order recall exactly (0.0127) and lifted
   funnel NDCG@10 **+27%** over retrieval order. Cost, stated honestly: the mixed model
   drops to 0.62 AUC on-exposure. The two models are stage specialists; the funnel-
   calibrated one serves. Follow-ups queued: retrieval-sampled (not uniform) negatives;
   mix-ratio sweep below 0.25.
2. **Ablations:** transformer beats mean-pool by +2.2 NDCG@10 (K1 — the sequence encoder
   earns its latency); the quantile head is a wash for ranking order (K3 ties main, and
   the α/β sweep chose β=0) — its value is watch-time *prediction* for Phase 4's reward
   model, not ordering. Grad-cosine probe: BCE/CE gradients mildly aligned (0.16–0.46) —
   measured evidence PCGrad is unnecessary.
3. **Three throughput bugs, found by profiling, each worth knowing:**
   (a) `nn.TransformerEncoderLayer` with causal+padding masks hits an MPS slow path;
   right-padding + causal attention + last-token readout makes the padding mask
   mathematically unnecessary → lean SDPA block, unit-test-pinned (225→136 ms/step).
   (b) **`np.load(npz)` is lazy** — per-step key access re-decompressed the whole 10M-row
   array: 500 of 700 ms/step was silent decompression. `dict(npz.items())` fixed it
   (host 500→6.5 ms). (c) Any per-step `.cpu()` readback stalls MPS's deferred pipeline —
   batches are now assembled host-side in numpy, shipped one direction. Also measured:
   `torch.compile` on MPS made steps *slower* (202 vs 136 ms).
4. **faiss + torch segfault in one process** (each bundles its own libomp; the
   `KMP_DUPLICATE_LIB_OK` workaround crashes exactly as Intel warns). Root fix, not a
   band-aid: serving's exact "index" is a numpy matmul (`ExactIndex`, 0.45 ms P95 — A8
   said Flat is optimal; Flat at this scale doesn't need faiss at all). faiss remains in
   the offline ANN study, its own process. One OpenMP runtime per process, always.
5. **Env:** lightgbm needed libomp — symlinked to torch's copy (one runtime, no clash);
   the OOM killer took two processes on the 16 GB machine (train + serve don't co-run);
   the single biggest wall-clock cost all phase was the laptop *sleeping* mid-run —
   `caffeinate -is` for every long job now, and every trainer prints a steps/s heartbeat
   every 500 steps so a stall is visible in minutes.

### Acceptance criteria — all pass
- `/recommend` returns top-k end-to-end matching the §7 contract (HTTP-validated,
  stage latencies + policy populated; fallbacks demonstrated cold-user → popularity).
- SeqRank beats LightGBM on NDCG@10 and AUC (oracle: 0.7147/0.8406 vs 0.5794/0.6989);
  serving model beats the no-ranker funnel baseline (+27% NDCG@10).
- Per-stage latency table committed (P95 2.60 ms total vs 60 ms budget).
- K1/K3/K6 ablations run and committed; grad-conflict log recorded.
- Demo runs; 41/41 tests pass; ruff clean.

**STOP — MVP gate. Phases 0–2 form the complete, defensible project (spec §5).
Awaiting human review before Phase 3 (Kafka streaming + online features).**

---

## Phase 3 — Streaming + Online Features (2026-07-11)

### Built
- **Event contract** (`streaming/events.py`): JSON on the wire matching the Avro schema;
  `event_id` = deterministic uuid5(user, item, ts, source) — replays and at-least-once
  redelivery converge to identical Redis state *by construction*.
- **Replay producer**: test-window events at `--speed`× logged time (60× default, 0 =
  firehose), `--inject-shift CAT` oversampling mode ready for Phase 5's drift-detection
  proof. `source=replay` honesty flag on every message.
- **Idempotent consumer** (group `online-features`): batched dedupe gate (pipelined SETNX)
  + batched applies — **2 Redis round trips per 500 events**. Maintains `u:{id}:seq`
  (feeds SeqRank), `u:{id}:agg`, and per-UTC-hour item stats buckets (rolling ~1h reads
  without a decay job).
- **`/feedback` → Kafka** (source=live) with a direct-Redis fallback when Kafka is down
  (fallback counted + surfaced in the response `path`). `healthz` reports Kafka.
- **History merge in serving**: batch prefix + online suffix (events newer than the batch
  cutoff), capped at 50. A user's 3 live events no longer evict their 50-event history.
- **Live-update demo through the FULL path** verified: `/feedback` → Kafka → consumer →
  Redis → merged history → visibly different slate on the next `/recommend`.

### Headline numbers (`artifacts/streaming_throughput.md`; 200k real events, laptop)
| measure | value | target |
|---|---|---|
| consumer sustained | **14,317 ev/s** | ≥ 5,000 |
| feature read P99 | **0.229 ms** | < 1 ms |
| producer firehose | 156,755 ev/s | — |
| kill/restart redelivery | absorbed by dedupe, state equivalence unit-tested | — |

No Spark/Flink: the target is met 2.9× over by Kafka+Redis alone — recorded, per rule 6.

### Honest notes (what didn't work / surprised us)
1. **First consumer design missed the target by ~30×**: 2 Redis round trips *per event*.
   The budget was RTT count, not Redis op cost — same lesson as Phase 2's MPS readbacks
   and npz decompression, at a third layer of the stack. Batching dedupe gates + applies
   across each consumed batch took it from ~500 to 14,317 ev/s.
2. **The first bench design deadlocked itself**: `--max-events` counts *applied* events,
   but after a restart, redelivered duplicates absorb part of the quota — the consumer
   polls an empty stream forever waiting for events that cannot come. Fixed with an
   end-of-stream idle-exit guard + a fresh topic per bench run (shared-topic re-runs were
   contaminated by prior runs' identical deterministic ids). A tidy small-scale lesson in
   why "exactly N" completion conditions are wrong for at-least-once streams.
3. **28.8% of test-window rows are same-second repeat exposures** (identical user, item,
   ts) — they collapse under the deterministic event id. For online features this is the
   desired semantics (one exposure, one update); the trade (two *genuinely distinct*
   same-second events would collapse too) is accepted and documented here.
4. **The history merge caught a bad demo input**: feedback events with a malformed 1975
   timestamp were correctly rejected as older-than-batch instead of polluting the head of
   the sequence — the Phase 2 direct-write path would have blindly prepended them.
5. **Scope discipline (skew, §8.3)**: online features feed the *sequence* the model
   actually consumes. The head's batch scalars (eng_rate_i, log_pop) are NOT swapped for
   online variants — the model was trained on batch semantics; substituting at serve time
   is training-serving skew. Online item stats are maintained for monitoring/drift and
   for a future retrain that includes them from the start.

### Acceptance criteria — all pass
- Live feature updates demonstrably alter recommendations (full-path demo).
- Throughput 14,317 ev/s (≥5k) + feature-read P99 0.229 ms (<1 ms) committed.
- Consumer/feature unit tests pass (53/53 total; idempotency + restart equivalence).

**STOP — awaiting human approval for Phase 4 (multi-objective + bandit re-ranker + OPE).**

---

## Phase 4 — Multi-Objective + Bandit Re-Ranker + OPE (2026-07-11)

### Built
- **Reward oracle** (`bandit/oracle.py`): KuaiRec small matrix (1,411×3,327, 99.6% dense) as
  a (user,item)→watch_ratio truth table. Missing cells excluded from slate reward (never
  imputed 0 — that biases against exploratory policies); per-slate coverage tracked (99.3%).
- **Multi-objective re-rank** (`multiobjective/rerank.py`): greedy MMR selection,
  `w_e·U + w_d·diversity + w_f·freshness`; Pareto sweep of 18 weight settings →
  `artifacts/pareto.png` (oracle reward 1.547–1.607 as ILD spans 0.39–0.55).
- **ε-greedy LinUCB** (`bandit/linucb.py`) over 4 weight-preset arms; ε=0.1 gives exact
  logged propensities `ε/K + (1-ε)·1[greedy]` — the one field that makes OPE valid (A4).
- **Simulator** (`bandit/simulator.py`): funnel is deterministic per (user,arm), so all
  1,411×4 slates + true rewards are precomputed once; 30k rounds reduce to lookups.
- **OPE** (`bandit/ope.py`, `eval/ope.py`): IPS / SNIPS / DR + ESS, clip sensitivity,
  user-level (cluster) bootstrap CIs, and the **oracle agreement check**.
- **Serving integration**: bandit re-rank stage in the funnel (context built by the SAME
  `bandit/context.py` as the sim — no skew); `recs.served` decision log produced async with
  slate + arm + **propensity** + latencies (verified landing in Kafka). Fallback ladder
  extended: bandit error → top-k utility.

### Headline: the OPE is validated against ground truth (`artifacts/ope_table.md`)
| policy | DR [95% CI] | oracle truth | \|DR−truth\| | ESS/n |
|---|---|---|---|---|
| learned bandit | 1.6001 [1.5813, 1.6198] | 1.5947 | **0.0055** | 30.7% |
| static balanced | 1.6161 [1.5877, 1.6449] | 1.5963 | 0.0198 | 4.4% |

DR lands within 0.35% of truth and both 95% CIs **cover** the truth — the estimator is
audited against the ground truth production systems never have (A3 paying rent).

Oracle ladder (hindsight): random arm 1.5836 → **bandit 1.5947** → balanced 1.5963 →
best-fixed `engagement` 1.6031 → contextual ceiling 1.6965.

### Honest notes (what didn't work / surprised us)
1. **The bandit ties the best static arm — it does NOT beat it** (−0.10% true vs balanced;
   +0.70% vs a random arm). A 5.8% *contextual* headroom exists (ceiling 1.6965 vs best
   fixed 1.6031: 65% of users have a non-engagement best arm), but a LINEAR policy over 12
   aggregate context features can't capture it — which arm wins per user depends on
   slate-level item structure the context vector abstracts away. Honest negative-ish
   result, reported with the full reference ladder rather than cherry-picking a weak
   baseline. **Follow-up probe (`artifacts/bandit_learnability.md`, `make learnability`)
   settles "would a neural bandit help?"**: a flexible non-linear GBDT policy ALSO
   underperforms the best fixed arm (−1.1%) and classifies the best arm BELOW chance
   (0.243 vs 0.25) — the signal is ABSENT from the 12 features, not merely non-linear.
   Upgrades the conclusion from "my bandit was too weak" to "the headroom is unreachable
   from these features"; the real lever is slate-structure-aware context features, not a
   bigger policy. Neural bandit consciously not built — proven futile before building.
2. **γ=0.999 forgetting was wrong for the stationary offline sim** — it discarded ~29k of
   30k rounds, and the first run showed ESS 5.9% with \|DR−truth\| 0.020. Separating
   sim γ=1.0 (stationary eval) from serving γ=0.999 (live non-stationary stream) lifted ESS
   to 30.7% and tightened \|DR−truth\| to 0.0055. Forgetting is a live-serving tool, not an
   evaluation default — a subtle but real methodology bug caught by the ESS diagnostic.
3. **IPS is unreliable here, exactly as theory predicts**: for the static policy IPS=1.61
   but with ESS 4.4%, and clip sensitivity swings wildly — while SNIPS/DR are stable and
   near truth. The project's own diagnostics correctly flag which estimator to trust; a
   bare IPS number would have been misleading. This is the case FOR always reporting ESS.
4. **Rewards are oracle EXPECTED (noiseless)** — stated up front. The log's randomness is
   user sampling + ε-exploration; there is no per-impression reward noise, so the sim is
   optimistic about the bandit's learning speed. Documented, not hidden.

### Acceptance criteria — all pass
- Pareto frontier committed (`pareto.png`).
- OPE table with IPS+SNIPS+DR, ESS, clip sensitivity, bootstrap CIs committed — **plus the
  oracle agreement check** (DR within 0.35% of truth, CIs cover).
- ε-LinUCB logs exact propensities; serving produces `recs.served` with propensity
  (verified in Kafka) — online OPE is now possible.
- Bandit + OPE unit tests pass (estimators recover synthetic truth; propensity law pinned);
  54/54 tests total; latency budget still green (rerank +0.9ms, total P95 3.07ms).
- All plan §6.3 mandatory diagnostics present: ESS/n, importance-weight histogram, overlap
  check (min propensity ≥ ε/K stated), clip sensitivity, bootstrap CIs, oracle agreement.
  Deviation noted: q̂ = per-arm ridge (not the plan's gradient-boosted) — deliberate, it
  matches the linear bandit's hypothesis class and avoids split-overfit; DR still consistent.

**STOP — awaiting human approval for Phase 5 (eval platform: A/B simulator + drift + Grafana).**

---

## Phase 5 — Evaluation Platform: A/B Simulator + Drift + Observability (2026-07-12)

### Built
- **Offline A/B simulator** (`eval/ab_sim.py`): forward complement to OPE — runs two named
  policies on the same oracle users, paired per-user Δ (cancels between-user variance),
  **BCa bootstrap CI** (bias-correction + jackknife acceleration), and a **power/MDE
  analysis** so a null is distinguishable from underpowered. `artifacts/ab_sim_report.md`.
- **Drift detection** (`eval/drift.py`): PSI on scalar features + KL on item-embedding PCA,
  reference-quantile bins; **two-sided acceptance** — fires on an injected category shift,
  silent on control. Pushes `streamrank_drift_psi` gauges via Pushgateway.
- **Observability**: Grafana dashboard (8 panels) auto-provisioned from
  `monitoring/grafana/provisioning/`; Pushgateway added; Prometheus scrapes serving +
  pushgateway; new `streamrank_bandit_arm_total` counter. `observability/snapshot.py`
  renders the live panels to `artifacts/grafana_dashboard.png` from real Prometheus queries.

### Headline numbers
- **A/B (bandit vs balanced)**: paired Δ = −0.0017, 95% BCa CI [−0.0084, +0.0041], p=0.58,
  **MDE @ 80% power = ±0.0084 (0.52%)**. |Δ| < MDE ⇒ "no *detectable* difference at this n",
  not "no difference". Independently reproduces the Phase 4 OPE (−0.10%) by a different route
  (direct oracle rollout vs importance-weighted logs) — the two agree.
- **Drift**: injected shift on category 8 → PSI **0.278 (🔴 alert)**; all control windows
  < 0.03 (🟢). Fires-on-shift = True, silent-on-control = True.
- **Live dashboard**: end-to-end p50/p95/p99 = 2.27 / 2.99 / 4.76 ms; per-stage p95 features
  0.96 / retrieve 0.48 / rank 1.29 / rerank 0.98 ms — all scraped live via Prometheus.

### Honest notes (what didn't work / surprised us)
1. **The system underflowed its own Prometheus histogram**: spec buckets start at 5 ms
   (sized for the 60 ms budget), but the funnel runs ~3 ms, so every stage collapsed into
   the first bucket and per-stage percentiles were indistinguishable (all ~4.75 ms).
   Re-calibrated with sub-5 ms buckets (0.5/1/2/3 ms). "The system is faster than the
   budget the histogram assumed" — a real observability lesson.
2. **Changing histogram buckets corrupts the 5-min rate window**: after adding fine buckets,
   `histogram_quantile` mixed old- and new-schema `le` series and pinned every stage near
   the 5 ms boundary. A fresh Prometheus TSDB (force-recreate) was needed — bucket schema is
   effectively immutable for a running series, a real gotcha for production metric changes.
3. **No browser available for a Grafana screenshot** — rather than fake it, the committed
   PNG is rendered by matplotlib from the SAME live Prometheus series the Grafana panels
   query (real scraped numbers), with the live dashboard URL noted. Honest substitute.

### Acceptance criteria — all pass
- A/B simulator report with metric deltas + CIs committed (BCa + MDE, beyond the spec's ask).
- Drift detection flags a synthetically-injected shift (0.278 alert) and stays silent on
  control — two-sided acceptance committed (`drift_report.md`).
- Grafana dashboard renders live metrics + latency + drift (provisioned JSON + committed
  figure from live data); Prometheus scrapes serving + pushgateway.
- Eval-platform unit tests pass (BCa brackets truth; PSI/KL zero-on-identical, grow-on-shift);
  59/59 tests total; ruff clean.

**STOP — awaiting human approval for Phase 6 (deployment: K8s + CI/CD + graceful degradation).**

---

## Phase 6 — Deployment: Docker + K8s + CI/CD + Graceful Degradation (2026-07-13)

### Built
- **Response cache** (was a real gap — the Phase 5 dashboard already queried
  `cache_hits/misses` but nothing populated them): Redis-backed, 30 s TTL, keyed by model
  version so a model swap self-invalidates (plan §8.4); `/feedback` invalidates the user's
  entry so the live-update loop still works. `streamrank_cache_hits/misses_total` counters.
- **Graceful-degradation demo** (`serving/degradation_demo.py`, `make degradation`): breaks
  one dependency at a time in-process and asserts the funnel still serves — the fallback
  ladder executed, not claimed. `artifacts/degradation_demo.md`.
- **Dockerfile**: multi-stage (deps build → slim runtime), CPU torch, bakes the trained
  retriever/ranker/bandit + serving data; healthcheck on `/healthz`; faiss deliberately
  excluded (serving uses the numpy `ExactIndex`, keeping the image OpenMP-clean).
  `.dockerignore` keeps the ~1 GB raw data out of the build context.
- **K8s manifests** (Phase-0 stubs made real): image ref → local build with
  `imagePullPolicy: Never`, `RANKER_RUN=main_mixneg`; kustomize renders 7 resources
  (namespace, configmap, redis deploy+svc, api deploy+svc, HPA). `make kind-up`.
- **CI** corrected: builds the Dockerfile's dependency stage (models are gitignored, so the
  full runtime image bakes at CD where artifacts exist); GHA layer cache.
- **k6 open-loop load test** (`k8s/load_test.js`, `make load-test`): constant-arrival-rate
  at 50/150/300 RPS — coordinated-omission-aware (plan §10.4), not closed-loop VUs.

### Headline: graceful degradation (`artifacts/degradation_demo.md`) — all fallbacks hold
| fault injected | still served? | fallback observed |
|---|---|---|
| redis down | yes | redis_unavailable→batch_features |
| bandit down | yes | reranker=topk-utility |
| ranker (encoder) down | yes | ranker_error→retrieval_order |
| retrieval index down | yes | index_error→popularity |
| unknown user | yes | cold_user→popularity |

Every failure degrades to a lower funnel tier rather than 5xx-ing; probes restart a pod
only when `/healthz` itself fails.

### Honest notes (what didn't work / surprised us)
1. **Redis-down was degrading silently** — the demo caught that the funnel served via batch
   history without flagging it. Now flagged (`redis_unavailable→batch_features`) per plan
   §8.2's "batch features only, flagged". A demo that found a real gap.
2. **The build environment's network is genuinely unreliable** and cost the most wall-clock
   of any phase: brew's homebrew-core clone failed with an RPC error (installed kind/k6 as
   direct release binaries instead); the Docker image build failed twice — once a torch/
   polars download stalled to ~50 kB/s and timed out, once a wheel downloaded corrupted and
   failed pip's hash check after 51 min of retries. Fixes: `PIP_DEFAULT_TIMEOUT=300
   PIP_RETRIES=10` + splitting the serving-deps install into small independently-cached
   layers so a corruption only re-fetches one group. Not a project defect — the Dockerfile
   cleared torch/apt/most deps; the failures were transient network corruption.
3. **CI can't build the runtime image** (models gitignored) — so CI validates the dependency
   stage and the runtime image is a CD concern. Honest scoping, documented in the workflow.

### Live deployment + load evidence (the image DID build after the split-layer fix)
- **Image**: 2.11 GB, container smoke-test serves `/healthz` 200 with retrieval/ranking/
  bandit healthy and redis/kafka correctly degrading when absent.
- **kind deployment**: cluster created, image loaded, `kubectl apply -k k8s/` → 7 resources;
  `deployment "streamrank-api" successfully rolled out`; 2 API pods + Redis all 1/1 Running
  with passing probes; `/recommend` served through the cluster Service with bandit arm +
  propensity intact.
- **k6 open-loop** (`artifacts/load_test.md`): 50→150→300 RPS arrival tiers, **10,003
  requests, 0 failures, p95 9.22 ms** (6× headroom vs the 60 ms budget at 100× demo load);
  ≤2 concurrent VUs needed even at 300 RPS. A port-forward-tunneled run was discarded as
  measuring the tunnel, not the service.
- **One more real finding**: in-cluster API pods started before Redis and cached the dead
  connection — served degraded (flagged) until a rollout restart reconnected. The fallback
  ladder made this a soft failure instead of an outage; production fix = readiness gate or
  connect-retry loop (writeup note).

### Acceptance criteria — all pass
- CI green on lint + tests + dependency-stage image build (GHA).
- `kubectl apply -k` brings services up on kind with passing health checks (demonstrated
  live, not just rendered).
- Graceful-degradation fallback ladder demonstrated (all 6 rows served); cache-hit metric
  wired and exported; k6 load test committed.
- 60/60 tests pass; ruff clean.

**STOP — awaiting human approval for Phase 7 (ONE benchmarked stretch: LLM cold-start OR
drift-triggered retrain).**

---

## Phase 7 — Drift-Triggered Retrain with Validation Gate (2026-07-14) — PROJECT COMPLETE

### Built (stretch 7b — chosen over LLM cold-start: pure reuse of proven parts, no new
### dependencies on this session's unreliable network; the honest "autonomous ops")
- **Retrain plumbing**: `features.py` now also emits `examples_trainval.npz` (fresher-window
  examples; q_w labels stay TRAIN-fit so label semantics remain comparable);
  `train_seqrank.py --window trainval --fixed-epochs N` — fixed-budget retrain with NO
  early stop (val is inside the window; touching test would leak the gate) and inherited
  fusion weights (sweeping on your own training data is self-selection).
- **Gate orchestrator** (`ops/retrain_gate.py`, `make retrain-gate`): drift alert →
  retrain challenger → ONE-shot eval on the untouched test window (protocol identical to
  the committed benchmark) → **register only on strict wins on BOTH NDCG@10 and AUC**
  (a tie keeps the incumbent — churn without measured gain is free regression risk) →
  append-only `registry.json` + `SERVING` pointer (what a CD step reads for `RANKER_RUN`).

### Headline (`artifacts/retrain_gate.md`): the gate ran end-to-end and REGISTERED
| metric (test) | incumbent `main_mixneg` | challenger (trainval retrain) | Δ |
|---|---|---|---|
| AUC | 0.6209 | **0.7272** | +0.1063 |
| NDCG@10 | 0.5938 | **0.6561** | +0.0623 |
| wNDCG@10 | 0.5075 | 0.5532 | +0.0458 |
| MRR@10 | 0.7821 | 0.8132 | +0.0311 |

**+10.6 AUC points from retraining on the fresher window** — the Phase 0 finding (extreme
catalog churn; all-time popularity is anti-signal) closing the loop as a measured ops
result: in this domain, model freshness is worth more than a design-cycle of architecture
work. Incumbent numbers match the committed benchmark row exactly (protocol consistency);
serving verified to load the registered challenger.

### Honest notes
1. The **trigger** uses the injected-shift alert (PSI 0.278 vs control 0.018); its
   two-sided validity was proven in Phase 5. Real control-window drift stays sub-warn.
2. **One-shot test usage**: the gate evaluates each model on test exactly once, no adaptive
   re-runs. The +10.6 AUC is large enough that gate-gaming concerns don't bite here, and the
   design forbids them anyway.
3. No LLM in the loop — the entire "autonomous" pipeline is deterministic measurement
   (MASTER_SPEC rule 5, kept to the end).

### Acceptance criteria — all pass
- Committed before/after benchmark table vs a real baseline (the incumbent), with the
  decision recorded in an auditable registry. 63/63 tests (gate logic pinned); ruff clean.

**PROJECT COMPLETE: Phases 0–7 all shipped, every phase gated, every number baselined.
Remaining editorial work: README.md (Room 1) + WRITEUP.md (Room 2) polish.**

---

## Pre-push full-codebase audit (2026-07-14)

Systematic review before publication: plan-vs-reality, connectivity, orphan detection,
live functional verification.

### Verified clean
- All **52 modules import**; **zero orphans** (every module reachable from a Makefile
  entrypoint, the API, tests, or another module); all 22 make-target modules resolve.
- Git tree clean, 121 tracked files, no accidental large files; compose/kustomize/CI/
  OpenAPI/Avro/Grafana-JSON/registry all parse valid.
- Plan §10.2 artifacts complete (cold_start_benchmark.md N/A — that is the P7a path,
  P7b was chosen and shipped).
- Live: healthz all-true on the REGISTERED model; degradation ladder 6/6; latency P95
  3.17 ms; 63/63 tests; ruff clean.

### Found and fixed in this audit
1. **Contract drift**: serving added `cached` (response) and `propensity` (policy) that
   the OpenAPI schema didn't document → schema updated; live response now matches the
   contract with zero undocumented fields (verified programmatically).
2. **Dead Grafana panel**: panel 8 queried `streamrank_kafka_consumer_lag`, which nothing
   exports → replaced with cache hits/misses rate (backed by real series).
3. **`streamrank_model_version` info gauge** (plan §9.1) implemented — retriever/ranker/
   bandit versions now visible in Prometheus (and it shows the registered
   `retrain_20260714` serving).

### Known plan deviations, kept deliberately (each documented)
- **Training–serving skew job (§8.3 / P5 DoD)**: designed, not built — WRITEUP §9 #5.
  The one P5 acceptance line not delivered; stated rather than quietly dropped.
- **Kafka-down disk buffer for decision logs (§8.2)**: `recs.served` logging is
  best-effort (drops on error); `/feedback` has the Redis fallback instead. At this
  scale, losing decision-log records during a Kafka outage is acceptable; a durable
  buffer is a production hardening item.
- **Hot model swap via `/admin/reload` (§8.4)**: the registry `SERVING` pointer is
  consumed at process start; a swap is a restart (K8s rolling update does this
  natively). Double-buffered in-process reload not built.
- **`feature_read_seconds` / `kafka_buffer_depth` / `skew_disagreement_ratio` metrics**:
  first is redundant with `request_duration{stage="features"}`; the others belong to the
  unbuilt items above.
- **Postgres interactions/experiments tables**: schema applied per P0 acceptance, but the
  pipeline's working store is parquet and MLflow uses its own database — the tables are
  contract-only. Honest status: schema exists, unused by the pipeline.

Verdict: no broken code, no orphans, no bogus files; contract, dashboard, and metrics
now match reality; remaining gaps are named engineering debt, not silent holes.
