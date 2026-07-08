# StreamRank — Technical Design & Implementation Plan (v2)

**Precedence:** `MASTER_SPEC.md` governs process (phases, STOP gates, non-negotiable rules,
scope discipline). This document governs *design*: architectures, math, schemas, budgets,
and evaluation methodology. Where the two conflict, this document wins (§1 lists every
conflict explicitly). Every design decision below carries either a formula, a number, or an
acceptance test — if a claim has none of the three, it does not belong in this file.

**v2 changes over v1** — v1 was a companion doc that adopted the spec's skeleton. v2 is a
standalone design and additionally corrects two v1 errors found on re-derivation (§4.4 ANN
sizing: `nlist ∈ {1024,4096}` was copied intuition for million-item corpora, wrong for a
10.7k-item catalog; and IVF-PQ was framed as the serving index when exact search is optimal
at this scale — it is now a *scaling study* with the crossover math). It also adds: duration
debiasing for watch-time labels (D2Q-style quantile targets), exposure-bias handling and
popularity-stratified metrics, training–serving skew detection, consumer idempotency,
embedding-space version consistency, paired-design A/B with a power analysis, OPE
diagnostics beyond point estimates, coordinated-omission-aware load testing, pre-registered
ablation matrices, and a portfolio→production scale analysis.

---

## §1. Deviations from MASTER_SPEC.md (binding amendments)

| # | Spec says | This plan says | Why |
|---|---|---|---|
| A1 | Ranker is DeepFM | Ranker is **SeqRank**, a sequential multi-task transformer (§5); LightGBM stays the mandatory baseline; DeepFM optional 2nd baseline | Order is the signal in short-video; bags-of-features discard it. Sequence rankers are the 2026 industrial standard (SASRec lineage → HSTU/OneRec). "One architecture owned deeply" is preserved |
| A2 | (silent on labels) | Labels defined in §3.3 incl. duration-debiased quantile watch target | The first deep-dive question is "what did you predict and why"; the spec has no answer |
| A3 | KuaiRec = training data | KuaiRec small matrix = **reward oracle** for A/B sim + bandit validation (§10.3) | ~fully-observed matrix removes the "you evaluated on logged positives" objection; it is the dataset's entire reason to exist |
| A4 | "LinUCB or Thompson" + OPE | **ε-greedy LinUCB with logged propensities** (§6.2) | Deterministic argmax logging makes IPS/DR undefined; without stored propensities the spec's Phase 4 numbers would be invalid |
| A5 | Recall@100 | Recall@100 **and** Recall@500 + ranker eval on funnel candidates (§10.2) | Metrics must match funnel geometry (retrieve-500) |
| A6 | (vague "online") | Online features + drift-gated retrain = the online-learning floor; minute-cadence head fine-tune = stretch (§9.3) | Honest, bounded, measurable |
| A7 | — | Old `STREAMRANK_BUILD_SPEC.md` stays out of the repo | One source of truth |
| A8 | FAISS IVF-PQ as the index | **Flat index serves; IVF-PQ is a measured scaling study** (§4.4) | At 10.7k×64d, exact search is < 1 ms and optimal; pretending PQ is needed is exactly the padding the spec bans. The crossover math is the better interview answer |
| A9 | (silent on bias) | Exposure/duration/popularity bias named and mitigated where feasible, measured where not (§3.4) | Bias-awareness is the sharpest recsys seniority signal there is |

---

## §2. Architecture

```mermaid
flowchart TB
  subgraph OFF["Offline (batch, MLflow-tracked)"]
    KR["KuaiRec big matrix<br/>12.5M rows, 7,176 u × 10,728 i"] --> SPL["chronological split<br/>+ leakage assertion (CI)"]
    SPL --> TT["two-tower retriever<br/>sampled softmax + log-Q + hard negs"]
    SPL --> SR["SeqRank ranker<br/>2-task: engage + watch-quantile"]
    SPL --> LGB["LightGBM baseline"]
    TT --> IDX["FAISS Flat (serving)<br/>IVF-PQ (scaling study)"]
    TT --> EMB["item embeddings<br/>stamped space_id"]
  end

  subgraph STR["Streaming (replay of real logs — stated in WRITEUP)"]
    REP["replay producer<br/>speed ×N, drift-inject mode"] --> K1[("interactions.raw<br/>key=user_id, 8 part.")]
    K1 --> CON["consumer group online-features<br/>at-least-once + idempotent"]
    CON --> RED[("Redis<br/>seq, aggs, item stats, emb")]
  end

  subgraph SRV["Serving (FastAPI, asyncio, per-stage deadlines)"]
    RQ["POST /recommend"] --> S1["features (Redis pipeline)"]
    S1 --> S2["encode user ×1"]
    S2 --> S3["retrieve 500 (ANN)"]
    S3 --> S4["score 500 (head-only batch) → top-50"]
    S4 --> S5["multi-objective + ε-LinUCB → top-10"]
    S5 --> RSP["response + stage_latencies_ms"]
  end

  IDX --> S3
  RED --> S1
  RSP -- "async, off request path" --> K2[("recs.served<br/>slate, scores, arm, propensity,<br/>1% feature snapshots")]
  FB["POST /feedback (source=live)"] --> K1

  subgraph EVAL["Evaluation & ops platform"]
    K2 --> OPE["OPE: IPS/SNIPS/DR + ESS + overlap diagnostics"]
    ORC["small matrix oracle<br/>1,411 u × 3,327 i, ~fully observed"] --> AB["paired A/B simulator<br/>bootstrap CIs + MDE"]
    K2 --> SKW["training–serving skew job<br/>(recompute vs snapshot)"]
    DRF["drift: PSI/KL, features + embeddings"] --> GATE["retrain gate:<br/>register only if > incumbent"]
    PRM["Prometheus"] --> GRF["Grafana"]
  end
  RSP -. /metrics .-> PRM
```

**Component responsibility table** (each row = one owned module, one measured deliverable):

| Module (`src/streamrank/…`) | Owns | Headline deliverable |
|---|---|---|
| `data/` | ingest, split, labels, manifest | leakage assertion + τ/quantile label EDA |
| `metrics/` | Recall/NDCG/MRR/MAP + baselines | property-tested harness, runs before any model |
| `retrieval/` | two-tower, negatives, ANN | `retrieval_benchmark.md` + ANN crossover study |
| `ranking/` | SeqRank, LightGBM, features | `ranking_benchmark.md` (oracle + funnel) |
| `bandit/` | ε-LinUCB, OPE | `ope_table.md` + diagnostics |
| `multiobjective/` | MMR re-rank, Pareto | `pareto.png` |
| `streaming/` | replay, consumer, Redis features | events/s + p99 read + dupe rate |
| `serving/` | funnel orchestration, fallbacks, versioning | `latency_budget.md` + degradation demo |
| `eval/` | A/B sim, drift, skew, latency harness | `ab_sim_report.md`, `drift_report.md`, `skew_report.md` |
| `observability/` | Prometheus/Grafana assets | live dashboard |

---

## §3. Data & labels

### §3.1 KuaiRec facts the design depends on

- `big_matrix`: ~12.53M interactions, 7,176 users × 10,728 items, `watch_ratio = play_duration / video_duration` (exceeds 1.0 on loops; long tail), timestamps spanning ~2 months.
- `small_matrix`: 1,411 users × 3,327 items at ~99.6% density — the reward oracle (A3).
- `item_categories.csv` + `item_daily_features.csv`: categories, daily stats → item features, freshness, drift studies.
- Provenance: logged from a live recommender ⇒ **exposure-biased** (§3.4).

### §3.2 Split protocol + leakage assertion

Global-time split on `big_matrix`: train = first 80%, val = next 10%, test = final 10% (exact
boundary timestamps frozen in `config/data.yaml` after EDA; never row-percent per user — that
leaks). Users with < 5 train interactions are excluded from ranking eval and routed to the
cold-start track. The assertion below runs in CI and at the top of every training entrypoint;
a pytest case proves it **fires** on a random split (spec P0 acceptance):

```python
def assert_no_temporal_leakage(train, val, test) -> None:
    if not (train["ts"].max() <= val["ts"].min() and val["ts"].max() <= test["ts"].min()):
        raise LeakageError(
            f"train_max={train['ts'].max()} val_min={val['ts'].min()} "
            f"val_max={val['ts'].max()} test_min={test['ts'].min()}")
```

**Data manifest:** `data/MANIFEST.json` = SHA-256 + row count of every raw and processed
file. Every artifact and MLflow run records the manifest hash (lightweight DVC substitute —
justified cut, one line in WRITEUP).

### §3.3 Label engineering (A2)

Let `w̃ = clip(watch_ratio, 0, 3)`.

| Target | Definition | Consumer |
|---|---|---|
| `engaged` ∈ {0,1} | `watch_ratio ≥ τ`. τ chosen from the EDA distribution; default 1.0, sensitivity reported at τ ∈ {0.7, 1.0, 2.0} (KuaiRec paper uses 2.0 for strong positives) | retrieval positives; ranker BCE head; stratified metrics |
| `q_w` ∈ [0,1] | **duration-debiased watch quantile**: empirical CDF of `w̃` computed *within the item's duration decile* on train | ranker distributional head (§5.2) |
| slate reward | mean `w̃` of served items, oracle-read from small matrix | bandit reward, A/B simulator |

Why `q_w` and not raw regression: watch ratio is heavy-tailed and **confounded by duration**
(short clips loop → inflated ratios), so a raw-target model learns "recommend short videos."
Quantile-within-duration-group targets remove the confound and put every item on a common
[0,1] scale — this is the core idea of Kuaishou's D2Q (Zhan et al., KDD 2022), implemented
here at portfolio scale. The EDA artifact must show the watch-ratio-vs-duration trend that
justifies it.

### §3.4 Bias register (A9)

| Bias | In this data? | Handling |
|---|---|---|
| Exposure/selection (logs come from a live recommender) | yes | can't fully remove offline; mitigate via small-matrix oracle eval (A3) + report **popularity-stratified Recall** (head/torso/tail by train item frequency deciles: top-10% / mid / bottom-50%) |
| Duration confound in watch time | yes | `q_w` labels (§3.3) |
| In-batch sampling bias (training) | yes | log-Q correction (§4.2) |
| Position bias | position not recorded in KuaiRec | named as a known limitation in WRITEUP; do **not** invent a position model without position data |
| Popularity feedback loop (our own serving) | in replay demos | exploration slots via bandit arms incl. freshness preset; drift monitors category entropy of served slates |

---

## §4. Retrieval layer

### §4.1 Two-tower architecture

- **Item tower:** item-id embedding d=64 + category embedding d=16 + duration-decile embedding d=8 → MLP [88→128→64] → L2-normalize.
- **User tower:** mean-pool of last 50 engaged-item embeddings (shared item table) + hour-of-day embedding d=8 → MLP [72→128→64] → L2-normalize.
  Pooling, not attention, *here*: the sequence-depth budget is spent in the ranker where per-candidate scoring exploits it; retrieval needs a cheap, cacheable user vector. (Writeup line.)
- Score = cosine/τ. Output dim 64 is frozen project-wide and stamped as `space_id` (§8.4).

### §4.2 Training objective (exact)

Sampled softmax over in-batch negatives with **log-Q correction**:

```
L = −log  exp(s(u,i⁺)/τ − log q̂(i⁺)) / Σ_{j ∈ B} exp(s(u,j)/τ − log q̂(j))
```

where `B` = batch items incl. i⁺, `q̂(j)` = train frequency of item j (floored at 1e-6).
In-batch negatives are drawn ∝ popularity; uncorrected, the model learns to suppress popular
items. τ swept {0.03, 0.05, 0.1} on val Recall@100. AdamW lr 1e-3, batch 1024, early stop on
val Recall@100, seed 42.

### §4.3 Hard-negative mining

After a 2-epoch in-batch-only warm-up: for each user, mine candidates ranked **20–200** by
the current model (skipping top-20 — too likely to be unobserved true positives), excluding
anything the user engaged anywhere in the **train window** (excluding val/test engagement
would be leakage), mixed 1:1 with in-batch negatives. Mixing ratio {1:2, 1:1, 2:1} is ablation
R3. False-negative risk and the rank-band mitigation are writeup material.

### §4.4 ANN: honesty first, then the scaling study (A8 — corrects v1)

**Serving uses `IndexFlatIP`.** Back-of-envelope: 10,728 items × 64 dims × 4 B = **2.7 MB**;
one query = a 10,728×64 GEMV ≈ 1.4 MFLOPs ≈ **well under 1 ms** on any laptop core. Exact
search is optimal at this catalog size, and claiming otherwise is résumé padding.

**IVF-PQ is built anyway — as a measured scaling study**, because the *tradeoff* is the
interview material:
- `nlist ∈ {64, 128, 256}` (rule of thumb nlist ≈ √N ≈ 104 — v1's {1024, 4096} was wrong for
  N=10.7k: with 4,096 lists on 10.7k items, cells average 2.6 vectors and recall/latency
  degenerate), `nprobe ∈ {4, 8, 16, 32}`, PQ `m ∈ {8, 16}` × nbits=8 (m must divide d=64 ✓).
- Committed artifact: Recall@500-vs-latency-vs-index-bytes curves with the Flat ceiling drawn in.
- **Crossover math in the writeup:** at 10M items × 64d fp32 = 2.56 GB raw vs PQ m=16 ≈ 160 MB
  (16× compression) + IVF pruning ⇒ PQ pays at ~10⁶–10⁷ items; below that, Flat wins. That
  sentence, with the curve, is worth more than a cargo-culted index.

### §4.5 Pre-registered retrieval ablations

| ID | Ablation | Metric |
|---|---|---|
| R1 | in-batch only vs + log-Q | Recall@100/500, head/tail stratified |
| R2 | + hard negatives (vs R1-best) | same |
| R3 | hard-neg mix ratio {1:2, 1:1, 2:1} | same |
| R4 | d ∈ {32, 64, 128} | Recall@500 vs index bytes |

Baselines (rule 1): popularity, most-recent. All rows in `retrieval_benchmark.md`.

---

## §5. Ranking layer — SeqRank

### §5.1 Encoder

Input events = last L=50 interactions; each token = `[item-id emb d=64 ∥ w̃-bucket emb d=8
(8 buckets) ∥ Δt-bucket emb d=8 (16 log-spaced buckets)]` → linear → d_model=128.
2-layer causal transformer, 4 heads, FFN 256, dropout 0.2, learned positions, final-token
state = **session embedding `u`** (this is the "session embeddings" deliverable). ~2.5M params
— small is a *feature*: it is what makes the §8 latency budget honest on CPU.

### §5.2 Candidate head (the serving trick) + tasks

`u` is computed **once per request**; 500 candidates are scored by a light head only:

```
x_c = [u ∥ e_c ∥ u⊙e_c ∥ u·e_c ∥ item feats (category, duration decile, age)
       ∥ online stats (imp_1h, engaged_rate_1h) ∥ retrieval score ∥ user-category affinity]
h   = MLP[x_c → 256 → 128]
p_engage = σ(w₁ᵀh)                      # BCE vs `engaged`
P(q_w ∈ bucket_k) = softmax(W₂h)_k      # 10 quantile buckets, CE vs `q_w`   (D2Q-style)
ŵq = Σ_k midpoint_k · P(bucket_k)       # expected watch quantile ∈ [0,1]
U   = α·p_engage + β·ŵq                 # fused utility; (α,β) swept on val NDCG@10
```

`e_c` is SeqRank's *own* item embedding (trained with the ranker), never the retrieval
tower's vector — the retrieval space enters only through the scalar retrieval-score feature.
Sharing the retrieval embedding would silently couple ranker quality to every retriever
redeploy (the training-side cousin of the §8.4 version-consistency bug).

Multi-task loss `L = λ₁·BCE + λ₂·CE`, λ swept {(1,0.5), (1,1), (1,2)}; per-task gradient
cosine logged every epoch — if persistently negative, that's a *measured* trigger to consider
PCGrad, which is otherwise rejected as overkill (decision + evidence in writeup).

Export: TorchScript, encoder and head as separate modules. Optimizer AdamW lr 1e-3, batch 512
users, early stop on val NDCG@10.

### §5.3 Baselines & feature governance

- **No-personalization** (global popularity order), **LightGBM** on the identical
  non-sequential feature set (mandatory comparator), optional **DeepFM** as second deep
  baseline. SeqRank must beat LightGBM on NDCG@10 *and* AUC to pass Phase 2.
- `config/features.yaml` is the governed catalog: every feature has `{definition, source:
  batch|online, rationale, leakage_note}`. A feature without a leakage note does not ship.
  (Example leakage trap documented there: `engaged_rate_1h` must be computed from events
  *strictly before* the scoring timestamp in offline training — join on `ts <`, never `ts ≤`.)

### §5.4 Pre-registered ranking ablations

| ID | Ablation | Question it answers |
|---|---|---|
| K1 | − sequence (mean-pool encoder) | is the transformer earning its latency? |
| K2 | − online features | what does streaming actually buy? |
| K3 | − quantile head (BCE only) | is multi-task lifting or hurting? |
| K4 | L ∈ {20, 50} | how much history matters? |
| K5 | raw-w̃ regression head vs quantile head | is D2Q-lite real or ceremony? |
| K6 | oracle vs funnel candidates | how much does retrieval quality bound ranking? |

---

## §6. Re-ranking: multi-objective + bandit

### §6.1 Multi-objective re-rank (top-50 → slate)

Greedy MMR-style selection:
`score(i | S) = w_e·U(i) + w_d·min_{j∈S}(1 − cos(e_i, e_j)) + w_f·exp(−age_i/λ_f)`
Sweep `(w_e, w_d, w_f)` on the simplex → **Pareto frontier** (x = mean slate `ŵq`,
y = intra-list diversity ILD; each point one weight vector). Committed as `pareto.png`.

### §6.2 Bandit: ε-greedy LinUCB over policy presets (A4)

- **Arms (K=4):** weight presets — pure-engagement, diverse, fresh, balanced.
  Policy-level arms (not per-item) keep the action space small enough that propensities are
  exact, OPE variance is tractable, and the reward attribution is clean. Per-item slate
  bandits explode the action space combinatorially — rejected with that sentence.
- **Context x ∈ R¹²:** session length, recent `w̃` mean + trend, hour sin/cos, category
  entropy of recent items, retrieval-score mean/std, cache-age of user features.
- **LinUCB:** per arm `θ̂_a = A_a⁻¹ b_a`; select `argmax_a θ̂_aᵀx + α√(xᵀA_a⁻¹x)`, α=1.0.
  Update on observed slate reward r: `A_a ← γA_a + xxᵀ`, `b_a ← γb_a + rx` with discount
  γ=0.999 for non-stationarity (sliding-window alternative noted; γ chosen for O(1) memory).
- **ε-greedy wrapper (ε=0.1):** propensity `p(a|x) = ε/K + (1−ε)·1[a = argmax]`, logged per
  slate into `recs.served.propensity`. Without this line the entire OPE phase is invalid —
  it is the single most load-bearing field in the schema.

### §6.3 Off-policy evaluation (exact estimators + diagnostics)

With logged `(x_i, a_i, r_i, p_i)` and target policy π_e, importance weight
`ω_i = π_e(a_i|x_i)/p_i`:

```
IPS    = (1/n) Σ ω_i r_i                      (unbiased, high variance)
SNIPS  = Σ ω_i r_i / Σ ω_i                    (biased, lower variance)
DR     = (1/n) Σ [ Ê_{a~π_e} q̂(x_i,a) + ω_i (r_i − q̂(x_i,a_i)) ]
```

`q̂` = direct-method reward model (per-arm expected slate reward, features = context ‖ arm;
gradient-boosted). DR is the headline (consistent if *either* propensities or q̂ are right).

**Mandatory diagnostics in `ope_table.md`:** effective sample size `ESS = (Σω)²/Σω²` and
ESS/n; weight histogram; overlap check (min logged propensity ≥ ε/K by construction — state
it); clipping sensitivity at ω_max ∈ {5, 10, 20} with the bias–variance direction explained;
user-level bootstrap CIs (1,000 resamples). A point estimate without ESS and CIs does not
ship — that is rule 1 applied to causal numbers.

**Validation loop (no live users, honestly):** run bandit vs static-balanced on
small-matrix oracle users under the §10.3 oracle-support constraint (candidate pool
restricted to the oracle item set), where true slate rewards are computable; OPE estimates from
the logged ε-greedy stream must bracket the oracle-measured lift — that agreement (or its
failure) is itself a committed result. Very few portfolio projects validate their OPE
estimator against ground truth; this one can, and that is A3 paying rent.

---

## §7. Streaming layer

Topics/schemas: `schemas/interaction_event.avsc`, `schemas/rec_served.avsc`,
`schemas/TOPICS.md` (keyed by `user_id` → per-user ordering; `source: replay|live` honesty
flag; JSON on wire, Avro files as contract; schema registry consciously cut).

**Replay producer:** test-window events in ts order at `--speed 60` (a logged day ≈ 24 wall
minutes); `--inject-shift category:X` oversamples a category for the Phase-5 drift-detection
proof; `--users` filter for demos.

**Consumer correctness (new in v2):** delivery is at-least-once ⇒ updates must be
idempotent. `LPUSH` is not. Dedupe gate: `SET event:{event_id} 1 NX EX 3600` — apply the
update only if the key was absent. Kafka exactly-once transactions rejected (complexity ≫
value at this scale); instead the **measured duplicate rate** is reported and the idempotency
unit test kills/restarts the consumer mid-stream and asserts feature-state equality.

**Redis schema:**

| Key | Type | Content | Bound |
|---|---|---|---|
| `u:{uid}:seq` | LIST | last 50 `item:ts:w̃` | LTRIM 50, 7d idle TTL |
| `u:{uid}:agg` | HASH | cnt_1h, w̃_sum_1h, likes_24h, last_ts, cat histogram | consumer-maintained |
| `i:{iid}:emb` | bytes | float32[64], space_id-stamped | reload on reindex |
| `i:{iid}:stats` | HASH | imp_1h, engaged_1h, age_days | rolling |
| `cache:rec:{uid}` | string | response JSON | TTL 30 s, keyed also by model version |
| `bandit:linucb` | HASH | A_a, b_a serialized | checkpoint every 60 s |
| `event:{eid}` | string | dedupe marker | TTL 1 h |

**Targets:** sustained ≥ 5,000 events/s single consumer on laptop; feature-read p99 < 1 ms
(one pipelined round trip per request); consumer lag exported to Prometheus. The live-update
demo: `/recommend` → replay 20 events for that user → `/recommend` → slate diff + the moved
features, side by side in the Streamlit page.

---

## §8. Serving layer

### §8.1 Latency budget (P95, local CPU; measured per stage via `stage_latencies_ms`)

| Stage | Budget | Mechanism |
|---|---|---|
| features | ≤ 5 ms | single Redis pipeline |
| user encode | ≤ 8 ms | TorchScript encoder ×1 |
| retrieve 500 | ≤ 2 ms | Flat index (A8) |
| rank 500→50 | ≤ 25 ms | head-only TorchScript batch |
| re-rank 50→10 | ≤ 5 ms | numpy MMR + LinUCB |
| orchestration | ≤ 10 ms | FastAPI asyncio |
| **total** | **≤ 55 ms P95 / ≤ 120 ms P99** | hard alert > 150 ms |

Each stage runs under `asyncio.wait_for` with its budget as deadline; deadline breach ⇒ that
stage's fallback, never a 500.

### §8.2 Failure-mode / degradation matrix (each row *demonstrated* in Phase 6 by killing the component)

| Failure | Detection | Degraded behavior | Signal |
|---|---|---|---|
| Redis down | pipeline error/timeout | batch features only; skip online stats | `fallback_total{stage=features}`; `policy.fallbacks` |
| Ranker artifact bad / deadline breach | load checksum / timeout | serve retrieval order | `fallback_total{stage=rank}` |
| Bandit state unavailable | key miss | static balanced weights | `fallback_total{stage=rerank}` |
| Index missing / space_id mismatch | startup + reload check | popularity top-500 | `fallback_total{stage=retrieve}` + refuse-to-load log |
| Kafka down | producer error | serve normally; buffer decision logs to disk, replay on recovery | `kafka_buffer_depth` |
| consumer lag spike | lag gauge | features go stale — alert, don't fail | `kafka_consumer_lag` |

### §8.3 Training–serving skew detection (new in v2)

1% of requests log the full feature vector snapshot into `recs.served`. A nightly job
recomputes those features offline for the same `(user, ts)` and reports per-feature
disagreement rate and distribution distance → `skew_report.md`, alert at > 1% disagreement
on any feature. Skew between offline feature joins and online reads is the classic silent
recsys killer; *measuring* it is a stronger claim than asserting consistency.

### §8.4 Version consistency & atomic reload

Retriever, index, and item-embedding cache share an **embedding `space_id`** (hash of
retriever weights + config). Serving refuses to combine artifacts with mismatched space_id
(fail-closed at startup; fall back per §8.2 on hot reload). Model swap: double-buffer load →
health-check the shadow copy → atomic pointer swap via `/admin/reload`; response cache keys
include model version so a swap self-invalidates.

---

## §9. Observability & the ops loop

### §9.1 Prometheus (exact names; histogram buckets [5,10,25,50,75,100,150,250,500] ms)

```
streamrank_request_duration_seconds{stage}   streamrank_requests_total{endpoint,status}
streamrank_cache_hits_total{cache} / _misses_total
streamrank_kafka_consumer_lag{topic}         streamrank_kafka_buffer_depth
streamrank_feature_read_seconds              streamrank_fallback_total{stage}
streamrank_drift_psi{feature}                streamrank_skew_disagreement_ratio{feature}
streamrank_model_version{component}          streamrank_bandit_arm_total{arm}
```

Grafana: one provisioned dashboard — traffic + per-stage latency percentiles, cache hit rate,
consumer lag, drift gauges, fallback counters, bandit arm distribution. Screenshot committed.

### §9.2 Drift detection

`PSI(p, q) = Σ_b (p_b − q_b) ln(p_b/q_b)`, 10 quantile bins, reference = train window,
daily windows; features: w̃, session length, item age, category mix, plus **embedding drift**
(KL on histograms of the top-8 PCA projections + centroid cosine shift). Thresholds: PSI > 0.2
warn, > 0.3 alert. Acceptance is two-sided: fires on the §7 injected shift **and stays silent
on a control window** (a detector that only ever alarms is as useless as one that never does).

### §9.3 The honest "agentic ops" (drift-gated retrain; Phase 7b)

alert → retrain job (same configs, new window) → eval on rolling holdout → **register only if
it beats the incumbent** → before/after table + timeline plot. Stretch (A6): minute-cadence
fine-tune of SeqRank's *head only* on the `recs.served ⋈ interactions.raw` join, with
NDCG-over-time vs frozen model. No LLM in the loop — the writeup says why that's the point.

---

## §10. Evaluation platform

### §10.1 Metrics module (built first, property-tested)

Reference implementations as in v1 (§8 code) plus property tests: NDCG(perfect ranking)=1;
Recall monotone in K; metrics invariant to irrelevant-item permutations; NDCG=0 when no
relevant items; MAP/MRR cross-checked on hand-computed 5-example fixtures. A bug here
corrupts every downstream number — hence rule 8's emphasis and CI placement.

### §10.2 Benchmark tables (the exact artifacts)

| Artifact | Rows | Columns |
|---|---|---|
| `retrieval_benchmark.md` | popularity, most-recent, R1…R4 | Recall@100, Recall@500, NDCG@100, **head/torso/tail Recall@500**, P95 ms, index bytes |
| `ranking_benchmark.md` | no-pers, LightGBM, (DeepFM), SeqRank, K1…K6 | AUC, NDCG@10, MRR, logloss, watch-weighted NDCG@10 — on **oracle and funnel** candidates |
| `ope_table.md` | static vs bandit | IPS, SNIPS, DR ± CI, ESS/n, clip sensitivity, **oracle-measured lift** (agreement check) |
| `ab_sim_report.md` | A vs B | paired Δ ± CI, MDE at n, per-stratum deltas |
| `latency_budget.md` | per stage × 3 load tiers | P50/P95/P99 (open-loop) |
| `skew_report.md`, `drift_report.md`, `load_test.md`, `pareto.png`, `cold_start_benchmark.md` (P7a) | — | — |

### §10.3 A/B simulator: paired design + power (new in v2)

**Oracle-support constraint:** simulation restricts users to the 1,411 small-matrix users
*and the candidate catalog to its 3,327 items* — the oracle can only price what it observed.
The ~0.4% missing (u,i) cells are excluded from a slate's reward mean (coverage reported per
run); silently imputing them as 0 would bias the measurement against exploratory policies,
which visit unobserved cells more often by construction.

Same oracle users under both policies on identical contexts ⇒ per-user paired difference
`Δ_u`, which cancels between-user variance — the tightest honest design available. CI: BCa
bootstrap over users (1,000 resamples). **Power analysis in the report header:**
`MDE = (z_{0.975} + z_{0.8})·σ̂_Δ/√n` with σ̂_Δ from a 200-user pilot, n=1,411. If the
expected lift < MDE, the fix is more sessions per user (more paired slates), not a bigger
claim. Reporting MDE alongside the estimate is what separates a measurement from a vibe.

### §10.4 Load testing (coordinated-omission-aware)

k6 **open-loop** (constant-arrival-rate) scenarios at 3 tiers (e.g. 50/150/300 RPS) — not
just closed-loop VUs, which hide tail latency behind back-pressure (coordinated omission).
Report both; p99 from open-loop is the headline. HPA scale-out under tier 3 captured for
Phase 6 evidence.

---

## §11. Reproducibility & experiment discipline

- Seeds fixed (python/numpy/torch); `torch.use_deterministic_algorithms(True)` with its
  dataloader-worker caveats documented; git SHA + config hash + data-manifest SHA logged to
  MLflow on every run; experiment naming `phase{N}/{component}/{ablation-id}`.
- **Every artifact table footer carries its reproduction command** (`make eval-ranking
  CONFIG_HASH=…`) — rule 9 made mechanical.
- Ablations are **pre-registered** (R1–R4, K1–K6): the matrix is committed before training
  starts, so "we ran 30 configs and reported the best" is structurally impossible.

## §12. PostgreSQL DDL (`db/001_init.sql`)

```sql
CREATE TABLE items (
  item_id TEXT PRIMARY KEY, duration_s REAL, category TEXT[],
  first_seen_ts BIGINT NOT NULL);
CREATE TABLE users (
  user_id TEXT PRIMARY KEY, first_seen_ts BIGINT NOT NULL, cohort TEXT);
CREATE TABLE interactions (
  event_id UUID PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users,
  item_id TEXT NOT NULL REFERENCES items, event_type TEXT NOT NULL,
  watch_ratio REAL, dwell_ms BIGINT, session_id TEXT NOT NULL,
  ts BIGINT NOT NULL, source TEXT NOT NULL CHECK (source IN ('log','replay','live')));
CREATE INDEX ON interactions (user_id, ts);
CREATE INDEX ON interactions (ts);
CREATE INDEX ON interactions (item_id, ts);
CREATE TABLE experiments (
  run_id TEXT PRIMARY KEY, model_name TEXT NOT NULL,
  params_json JSONB NOT NULL, metrics_json JSONB NOT NULL,
  baseline_name TEXT NOT NULL, baseline_metrics_json JSONB NOT NULL, -- rule 1, enforced by NOT NULL
  git_sha TEXT NOT NULL, config_hash TEXT NOT NULL, data_manifest_sha TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());
```

---

## §13. Scale analysis — what changes at TikTok scale (writeup §, interview gold)

| Component | This build (KuaiRec) | Production analog (10⁸ users, 10⁷ items, 10⁵ QPS) | What breaks in between |
|---|---|---|---|
| Candidate index | Flat, 2.7 MB, <1 ms | sharded IVF-PQ/ScaNN, replicated scatter-gather | RAM (2.7 MB→2.6 GB raw) then fan-out tails → §4.4 crossover math |
| Feature store | 1 Redis, 1 pipeline/req | cell-sharded store, hot-key replication, TTL tiers | single-node throughput; hot users/items |
| Ranker serving | in-process TorchScript | dedicated GPU fleet, dynamic batching, distillation to light pre-ranker | per-candidate cost × QPS; adds the pre-rank stage this build folds into retrieval |
| Event bus | 8 partitions, 1 group | 10³–10⁴ partitions, tiered storage, multi-DC mirroring | ordering vs parallelism; rebalance storms |
| Training | nightly batch + drift gate | continuous online training, parameter servers (Monolith) | label-join latency; embedding table churn |
| Bandit | 4 arms, exact propensities | interleaving + full A/B platform, policy layers | OPE variance at slate granularity |
| Eval | oracle matrix + replay | live A/B with guardrail metrics, holdout dials | no oracle exists at scale — which is exactly why the small-matrix design here is a luxury worth naming |

## §14. Explicit non-goals (consolidated; each gets one justified line in WRITEUP)

Spark/Ray (Kafka+Redis meets the measured throughput target), Flink (one consumer group ≠ a
stateful multi-operator topology), Feast (hand-rolled Redis schema is inspectable; Feast pays
when multiple teams consume), Triton (profile first; FastAPI+TorchScript meets budget), gRPC
(HTTP/JSON fine at this concurrency; contract documented in OpenAPI), schema registry, offline
RL (unvalidatable without live users; the OPE'd bandit is the defensible instrument),
LLM-in-the-ops-loop (the drift gate is measured; an LLM reading Grafana is theater),
multimodal towers (KuaiRec lacks raw content; cold-start P7a is the bounded semantic add).

## §15. Phase definitions of done (delta to spec §5/§9)

| Phase (wk) | DoD |
|---|---|
| **P0** (1) | `make up/data/test` green; τ + quantile-label EDA committed; leakage assert + failing-on-random-split test; metrics property tests; manifest; DDL applied |
| **P1** (2–3) | R1–R4 run; beats both baselines incl. Recall@500 + stratified; Flat vs IVF-PQ study with corrected nlist sweep + crossover note; P95 recorded |
| **P2** (4–5) | SeqRank beats LightGBM (NDCG@10, AUC) on oracle **and** funnel candidates; K1–K6 at least K1/K3/K6; contract-conformant `/recommend`; latency table vs §8.1; grad-conflict log; thin demo. **MVP gate — human confirms** |
| **P3** (6–7) | replay + idempotent consumer (kill/restart test, dupe rate); ≥5k ev/s + p99 <1 ms committed; live-update demo; `/feedback` round trip |
| **P4** (8–9) | Pareto plot; ε-LinUCB with logged propensities; OPE table with ESS/clip-sensitivity/CIs **+ oracle agreement check** |
| **P5** (10) | paired A/B report with MDE; drift fires on injected shift & silent on control; skew job + report; Grafana live |
| **P6** (11) | CI green; `kubectl apply -k` healthy on kind; every §8.2 row demonstrated; cache-hit + HPA evidence |
| **P7** (12) | ONE of: (a) text-encoder cold-start — hold out newest 10% of items entirely, Recall@500 vs popularity-prior baseline → `cold_start_benchmark.md`; (b) drift-gated retrain before/after (+A6 stretch fine-tune plot). Polish README/WRITEUP |

## §16. Risks & cut ladder

| Risk | Mitigation |
|---|---|
| KuaiRec access friction | MicroLens-100k fallback behind the same ingest interface |
| SeqRank misses CPU budget | 1 layer / d=96; head-only already amortizes encoder; ONNX only if measured |
| OPE ESS too small | ε→0.2 in sim, more replay traffic, report ESS honestly |
| Oracle users unrepresentative (1,411) | report stratified + big-matrix offline metrics alongside; state the limit |
| Week-5 slip | spec floor: P0–P2 ships as the complete project |

**Cut order** (never cut: baselines, split rigor, latency budget, writeup):
P7 → P6-K8s (keep compose+CI) → P4-bandit (keep multi-objective + Pareto) → P3-scope (minimal replay, one rolling feature).

## §17. Kickoff

Repo artifacts: `MASTER_SPEC.md` (process) · this plan (design) · `docker-compose.yml` ·
`Makefile` · `api/openapi.yaml` · `schemas/` · `k8s/` · `.github/workflows/ci.yml` ·
`monitoring/prometheus.yml`.

Open Claude Code here and say: *"Read `MASTER_SPEC.md` and `IMPLEMENTATION_PLAN.md` in full.
The plan governs design and overrides the spec where §1 says so. Propose a Phase 0 plan only
and wait for approval."* One phase at a time; STOP gates are load-bearing.
