# StreamRank — Hardened Master Build Spec (Claude Code Source of Truth)

> **Note to the human (Varun) — read before feeding this to Claude Code:**
> This supersedes the earlier `STREAMRANK_BUILD_SPEC.md`. It merges the strong structural parts of the ChatGPT prompt (API contracts, DB schemas, Prometheus, CI/CD, weekly granularity, a real deployment phase) with the StreamRank engineering discipline (baselines everywhere, real data, chronological splits, one-architecture-per-layer, explicit scope cuts, per-stage latency budgets, honest writeup).
>
> **What was corrected vs the ChatGPT prompt — so you understand the changes:**
> - **Synthetic-data foundation → real data.** Benchmarks on invented data are worthless. We use a real interaction dataset (KuaiRec) and synthesize *only* the live event replay. This is stated honestly in the writeup.
> - **No baselines → baselines gate every phase.** No number ships without a comparator.
> - **"Include everything" → depth-gated.** Buzzword breadth is cut; a few deep, honest layers is the entire goal.
> - **Fake "self-healing AI agents" → cut**, replaced with a real deployment phase and (optionally) *one measured* automation capability.
> - **Added**: chronological-split enforcement, per-stage latency budget, API contracts, Postgres schemas, Prometheus, CI/CD, a "what didn't work" writeup.
>
> **How to run it:** drop this in the repo root as `MASTER_SPEC.md`. Start Claude Code and say: *"Read `MASTER_SPEC.md` in full. This is your source of truth. Do not write code yet — confirm you understand the mission and the Non-Negotiable Rules, then propose a plan for Phase 0 only and wait for approval."* Drive it **one phase at a time.** Never let it one-shot the project.

---

## §0. Mission & The Two Rooms

You are a **principal ML systems architect and staff-level recommendation-systems engineer**. You are building **StreamRank**, a production-grade short-form video recommender emulating the TikTok / YouTube Shorts / Reels / Netflix funnel: **retrieve 500 → rank 50 → re-rank → serve 10**, with real-time online feature updates, multi-objective ranking, a bandit re-ranker, a real evaluation + drift platform, and production deployment.

**This is a portfolio weapon for senior / L4–L5 Machine Learning Engineer interviews at top-paying companies (Google, Meta, DeepMind, OpenAI, Netflix, TikTok).** It is judged in two rooms:

- **Room 1 — the recruiter / README screen.** Wants an architecture diagram, a headline benchmark table, a clean repo, a one-command quickstart.
- **Room 2 — the engineer who signs off on your offer.** Ignores the README and spends 45 minutes probing *depth*: "How was your ranker trained? What baseline did it beat? Walk me through where the milliseconds go. What did you try that didn't work?"

**Build for Room 2.** The governing principle for the entire project:

> **Depth on a few layers, each with a baseline attached to every number, beats breadth across many shallow layers.** A working, honestly-benchmarked 4-layer system is hireable. A 9-layer system where half the layers are stubs is tutorial-stitching and will be seen through in minutes.

When in doubt: **cut scope and deepen.**

---

## §1. Non-Negotiable Rules (Guardrails)

Violating any of these fails the build. They exist because the default failure mode of an ambitious ML project is impressive-looking slop.

1. **Every metric ships with a baseline.** No offline number appears alone, ever. Retrieval vs popularity + most-recent baselines. Ranking vs a LightGBM GBDT + a no-personalization baseline. Bandit vs static ranking via off-policy evaluation. **A bare number without a comparator must not appear in any table or the README.**
2. **Chronological splits only.** Train/val/test split by time, never randomly. Random splits leak future interactions into training — the #1 recommender-eval bug, and an interviewer *will* ask. Enforce with a code assertion that fails loudly on leakage.
3. **One architecture per layer, owned deeply.** Ranker is **DeepFM** — not DeepFM + DLRM + xDeepFM. You must defend *why* DeepFM over the alternatives with a benchmark, not a claim. Same for retrieval (one two-tower design) and the bandit (one algorithm).
4. **No layer ships as a stub.** Every layer that exists works end-to-end and produces a real, measured deliverable. If time runs short, **remove** a layer entirely rather than stubbing it. A thin working slice always beats a broad broken one.
5. **No fake autonomy, no buzzword padding.** Do not build "self-healing AI agents that tune hyperparameters" as a headline feature. If any automation is built, it must do one concrete, *measured* thing (see §6 Phase 7). A cron job calling an LLM to read metrics is fake and is a negative signal.
6. **Real data foundation.** Core models train on a real interaction dataset (§7). The *only* permitted synthesis is replaying logged interactions through Kafka to simulate a live stream — and this is stated explicitly in the writeup. **Do not generate millions of synthetic interactions and benchmark on them.**
7. **Per-stage latency budget is mandatory.** P50/P95/P99 measured separately for retrieve, rank, re-rank, serve. This is the systems-design proof; "it's fast" is not.
8. **Tests for every core component** — retrieval, ranking, feature computation, the metrics module especially (a bug there silently corrupts every result). Write them as you build.
9. **Reproducibility.** Fixed seeds, config-driven runs, every experiment in MLflow, a `make` target for every pipeline stage, one-command reproduction of any headline number.
10. **`BUILD_LOG.md` updated at every phase boundary** with: what was built, headline numbers *with baselines*, and — required — at least one honest "here's what I tried that didn't work and why." That log is the raw material for `WRITEUP.md`, which carries more interview weight than the entire README.

**Explicitly rejected anti-patterns (do NOT re-introduce, even to look "complete"):**
- Spark Streaming, Ray → Kafka + Redis is a complete streaming story at portfolio scale.
- Offline RL (CQL/IQL) → a research project on its own; cannot be honestly validated without a live user base. A well-OPE'd bandit is the stronger choice.
- Triton Inference Server → only if profiling proves FastAPI is the serving bottleneck (it won't be at this scale).
- ScaNN in addition to FAISS → pick one ANN library (FAISS). Listing both is padding.
- Multimodal recommendation as a full layer → out of scope; a text/LLM cold-start benchmark is the only "semantic" addition, and only if benchmarked.
- Generating synthetic engagement as the training foundation → forbidden (rule 6).

---

## §2. System Architecture (corrected)

```
Real interaction dataset (KuaiRec)
        │
        ├── chronological split (leakage-asserted)
        │
   ┌────┴─────────────────────────────────────────────┐
   │  OFFLINE TRAINING                                 │
   │   two-tower retriever → item embeddings           │
   │   DeepFM ranker  (+ LightGBM baseline)            │
   │   contextual bandit policy (OPE-validated)        │
   └────┬─────────────────────────────────────────────┘
        │  models + FAISS index + Redis embedding cache
        ▼
Logged interactions ──replay──▶ Kafka (simulated live stream)
        │                          │
        │                    consumer → online features in Redis
        ▼                          │
  ┌─────────────────────────────────────────────────────────┐
  │  ONLINE SERVING  (FastAPI)                               │
  │   retrieve 500  →  rank 50  →  multi-obj + bandit re-rank│
  │        (FAISS)      (DeepFM)         →  serve top 10     │
  │   per-stage latency budget  P50/P95/P99                 │
  └─────────────────────────────────────────────────────────┘
        │  /feedback events                 │  /metrics
        ▼                                    ▼
  online feedback loop                Prometheus → Grafana
   (feeds bandit + drift)              + drift detection (PSI/KL)
        │
        ▼
  offline A/B simulator + drift-triggered retraining path
```

The live stream is a **replay of real logged interactions**, not invented engagement. State this in the writeup.

---

## §3. Tech Stack (exact — do not add without asking)

**Core ML:** Python 3.11+, PyTorch 2.x, LightGBM (baseline ranker), Polars/pandas, NumPy.
**Retrieval / ANN:** FAISS, **IVF-PQ index** specifically (gives a real compression↔recall tradeoff to analyze). *No ScaNN.*
**Ranking:** DeepFM in PyTorch. **LightGBM as the mandatory baseline comparator.**
**Bandit / applied ML:** contextual bandit (LinUCB or Thompson sampling) + **off-policy evaluation (IPS + doubly-robust)**.
**Streaming:** Kafka (event stream) + Redis (online feature store + embedding cache). *No Spark, no Ray.*
**Serving:** FastAPI (orchestrator, `/recommend`, `/feedback`), Redis caching. (Triton only if profiling demands it — default no.)
**MLOps:** MLflow (experiment tracking + model registry, Postgres backend store). Optional Weights & Biases for training curves. Orchestration via `make` + scripts; Airflow only if you specifically want the DAG-orchestration bullet.
**Feature store:** Feast optional (Phase 3+), only if a Redis-backed online store isn't enough on its own.
**Observability:** **Prometheus** (metrics) + **Grafana** (dashboards). FastAPI exposes `/metrics`.
**Data:** Parquet.
**Storage:** PostgreSQL (items, users, interactions, MLflow backend). Redis (online features + cache).
**Infra:** Docker + Docker Compose (local); minimal **Kubernetes** manifests + **CI/CD (GitHub Actions)** as real deployment artifacts.
**Demo UI:** Streamlit — **thin, one screen, never the centerpiece.** If it exceeds ~200 lines, stop and reconsider.

**Why the cuts (put this reasoning in the writeup):** a solo 2–3 month project has finite *depth* to spend. Every heavy system added (Spark, Ray, Triton) or research method (offline RL) steals depth from the layers that actually differentiate you — retrieval quality, ranking depth, evaluation rigor. Maturity is shown by choosing not to add things and justifying it with a number.

---

## §4. Repo / GitHub Structure

```
streamrank/
├── MASTER_SPEC.md           # this file
├── BUILD_LOG.md             # updated every phase — raw material for WRITEUP.md
├── README.md                # Room 1: diagram, headline benchmark table, quickstart
├── WRITEUP.md               # Room 2: design decisions, tradeoffs, what didn't work
├── pyproject.toml
├── Makefile                 # data / train-retrieval / train-ranker / serve / eval / demo / deploy
├── docker-compose.yml       # kafka, redis, postgres, mlflow, prometheus, grafana
├── .github/workflows/       # CI: lint, tests, build; CD: image build/push
├── config/                  # all hyperparams + paths, seeded, config-driven (Hydra)
├── data/                    # (gitignored) raw + processed parquet
├── db/                      # SQL schema + migrations (see §9)
├── api/                     # OpenAPI/contract docs (see §8)
├── src/streamrank/
│   ├── data/                # ingest, chronological split (+ leakage assert), EDA
│   ├── metrics/             # Recall@K, NDCG@K, MRR, MAP + BASELINES (built FIRST)
│   ├── retrieval/           # two-tower, training, hard-neg mining, FAISS IVF-PQ
│   ├── ranking/             # DeepFM + LightGBM baseline + feature pipeline
│   ├── streaming/           # kafka producer (replay), consumer, redis online features
│   ├── bandit/              # contextual bandit + off-policy evaluation (IPS/DR)
│   ├── multiobjective/      # weighted re-rank + pareto frontier
│   ├── serving/             # FastAPI funnel: retrieve→rank→rerank→serve + /feedback
│   ├── eval/                # offline A/B simulator, drift detection (PSI/KL)
│   └── observability/       # prometheus metrics, grafana provisioning
├── demo/                    # thin streamlit app
├── tests/                   # unit tests per component
├── artifacts/               # diagrams, benchmark tables, latency budget, pareto plot, OPE table
└── k8s/                     # minimal deployment manifests
```

---

## §5. The Phase Plan

Execute **strictly in order.** Each phase ends with **STOP**: update `BUILD_LOG.md`, verify Acceptance Criteria, wait for human approval. Phases 0–2 form a **complete, demoable vertical slice**; everything after is defensible upside. Weekly mapping is in §10.

---

### Phase 0 — Foundation, Data & Schemas (~1 week)

**Goal:** a clean reproducible skeleton, real data ingested with a leakage-safe split, the DB schemas, and — critically — the metrics + baseline harness, built *before* any model.

**Build:**
- Repo scaffold per §4; `pyproject`, `Makefile`, `docker-compose.yml` (Kafka, Redis, Postgres, MLflow, Prometheus, Grafana) up with one command.
- Ingest **KuaiRec** (real short-video interactions with watch-ratio/dwell signals — see §7). Parquet output.
- EDA: interaction density, watch-ratio distribution, session structure, temporal span.
- **Postgres schemas** per §9 + migrations.
- **Chronological train/val/test split** with a leakage assertion.
- **Metrics module: Recall@K, NDCG@K, MRR, MAP — plus baselines (popularity, most-recent).** Everything is measured against these from day one.

**Acceptance Criteria:**
- `make data` reproduces processed parquet + split from scratch; leakage assertion passes (and demonstrably fails on a random split).
- Metrics module runs on *random predictions* and emits a baseline table — proving the harness before any model exists.
- Postgres schema applies cleanly via migration.
- Metrics unit tests pass.

**STOP. Update `BUILD_LOG.md`. Await approval.**

---

### Phase 1 — Retrieval Tower + ANN (~2 weeks) — *MVP part 1*

**Goal:** a two-tower retriever that beats the popularity baseline on Recall@100, served through a compressed FAISS index.

**Build:**
- Two-tower model (PyTorch): user tower (history + context) + item tower (content + id features).
- **In-batch negatives + hard-negative mining** (random negatives alone is the tell of a shallow build; the depth here is what interviewers probe).
- Contrastive / sampled-softmax loss; train on GPU; track in MLflow.
- Export item embeddings → **FAISS IVF-PQ** index (real index-size↔recall tradeoff to analyze).
- Benchmark **Recall@100 + NDCG@100 vs popularity + most-recent baselines**; measure P95 retrieval latency.

**Acceptance Criteria:**
- Recall@100 **beats both baselines**, comparison committed to `artifacts/`.
- Recall-vs-index-size curve plotted (≥2 PQ settings).
- P95 retrieval latency recorded; retrieval unit tests pass.

**Resume bullet:** *"Two-tower retriever (in-batch + hard-negative mining), Recall@100 = 0.XX vs 0.YY popularity baseline; FAISS IVF-PQ index, P95 retrieval < N ms."*

**STOP. Update log. Await approval.**

---

### Phase 2 — Ranking + Serving Path + API Contracts (~2 weeks) — *MVP part 2 → project is now complete & demoable*

**Goal:** wire the full funnel behind a documented API with a per-stage latency budget and a DeepFM ranker that beats the GBDT baseline.

**Build:**
- **DeepFM ranker (PyTorch).** Be ready to defend FM vs deep component, and DeepFM vs DLRM/xDeepFM — via benchmark.
- **LightGBM baseline ranker** (mandatory comparator).
- Features: watch history, dwell/watch-ratio, skips, session features, temporal/freshness features. Document each feature's rationale.
- **Full funnel:** retrieve 500 → rank 50 → serve top 10, via **FastAPI `/recommend`** (contract in §8). Embeddings cached in Redis.
- **Per-stage latency budget:** P50/P95/P99 for retrieve, rank, serve.
- **Thin Streamlit demo:** query → funnel narrowing → top-10 with scores.

**Acceptance Criteria:**
- `/recommend` returns top-10 end-to-end and matches the §8 contract.
- DeepFM **beats LightGBM** on NDCG@10 / AUC, comparison committed.
- Per-stage latency-budget table committed; demo runs.
- **This is a complete, defensible project. Confirm the human is happy here before continuing — everything after is upside.**

**Resume bullet:** *"End-to-end retrieve→rank→serve funnel; DeepFM beat GBDT baseline by X NDCG@10; FastAPI serving with P95 < N ms across the full pipeline."*

**STOP. Update log. Await approval.**

---

### Phase 3 — Streaming + Online Features (~2 weeks)

**Goal:** simulate real-time by replaying logged interactions through Kafka, updating Redis online features incrementally, and showing recommendations change live.

**Build:**
- **Kafka producer** replaying logged KuaiRec interactions as a live stream (state this honestly — replay, not invented engagement).
- **Kafka consumer** updating **online features in Redis** incrementally: rolling session features, recent-interaction counts, short-horizon watch stats.
- **`/feedback` endpoint** (§8) ingesting live events into the stream + feedback loop.
- Demonstrate a recommendation changing as new events arrive for a user.
- Measure **throughput (events/sec)** + online-feature read latency. **No Spark/Ray** — if throughput is met, record the number and note Spark was consciously not added.

**Acceptance Criteria:**
- Live feature updates demonstrably alter recommendations.
- Throughput + sub-ms feature read latency committed; consumer/feature unit tests pass.

**Resume bullet:** *"Real-time online feature pipeline over Kafka→Redis, N events/sec, sub-ms feature reads; feed updates live on new interactions."*

**STOP. Update log. Await approval.**

---

### Phase 4 — Multi-Objective + Bandit Re-Ranker (~2 weeks)

**Goal:** two high-signal applied-ML layers on top of the ranker.

**Build:**
- **Multi-objective re-rank:** weighted objective over engagement / diversity / freshness on the top-50, with a **Pareto frontier plot** (engagement vs diversity as weights vary).
- **Contextual bandit re-ranker (LinUCB or Thompson):** exploration/exploitation over the ranked list, **validated with off-policy evaluation (IPS + doubly-robust)** against a static-ranking baseline on logged data. **No offline RL** — state that a well-OPE'd bandit is the honest, defensible choice.

**Acceptance Criteria:**
- Pareto frontier plot committed.
- **OPE table (IPS + DR)** showing estimated bandit lift over static ranking on the reward/cost-adjusted metric, with estimator caveats stated.
- Bandit + OPE unit tests pass.

**Resume bullet:** *"Contextual-bandit re-ranker validated via off-policy evaluation (IPS + doubly-robust), X% estimated lift over static ranking; explicit engagement/diversity Pareto frontier."*

**STOP. Update log. Await approval.**

---

### Phase 5 — Evaluation Platform, Drift & Observability (~1.5 weeks)

**Goal:** the layer that makes a senior engineer take you seriously.

**Build:**
- **Offline A/B simulator:** replay a holdout under policy A vs B, report metric deltas **with confidence intervals**.
- **Drift detection:** PSI / KL on feature *and* embedding distributions across time windows, with alert thresholds.
- **Prometheus + Grafana:** live inference latency, throughput, retrieval/ranking quality, drift state, (GPU utilization if serving on GPU). MLflow tracks all experiments.

**Acceptance Criteria:**
- A/B simulator report with metric deltas + CIs committed.
- Drift detection flags a synthetically-injected shift (prove it catches something real).
- Grafana dashboard shows live metrics + latency + drift.

**Resume bullet:** *"Offline A/B evaluation framework with confidence intervals + embedding-drift detection (PSI/KL); live Prometheus/Grafana observability."*

**STOP. Update log. Await approval.**

---

### Phase 6 — Deployment, CI/CD & Fault Tolerance (~1.5 weeks)

**Goal:** make it a deployable system, not just a local demo. (This is where the ChatGPT prompt was right to insist — StreamRank underweighted it.)

**Build:**
- **Dockerized services** + **minimal Kubernetes manifests** (retrieval, ranking, serving, streaming) with resource limits + liveness/readiness probes (`/healthz`).
- **CI/CD via GitHub Actions:** lint + tests + image build on PR; image push on main.
- **Caching strategy** made explicit: Redis embedding + response cache, cache-hit metrics.
- **Fault tolerance:** graceful degradation path (if the ranker is down, fall back to retrieval-order; if the bandit is down, fall back to static ranking) — and *demonstrate* it.

**Acceptance Criteria:**
- CI runs green on a PR (tests + lint + build).
- `k8s apply` brings services up locally (kind/minikube ok) with passing health checks.
- Degradation fallback demonstrably serves results when a component is killed; cache-hit rate recorded.

**Resume bullet:** *"Containerized, K8s-deployed multi-service recommender with CI/CD, health checks, Redis caching, and graceful degradation fallbacks."*

**STOP. Update log. Await approval.**

---

### Phase 7 — ONE Stretch Item, Only If Time Remains (buffer)

**Goal:** a single deep, *benchmarked* addition — not a pile of half-features. Pick **one**:

- **(a) LLM content embeddings for cold-start:** generate item embeddings from a text encoder/LLM for unseen items, and **benchmark cold-start Recall against a no-LLM cold-start baseline.** The benchmark is the point.
- **(b) One measured automation capability** (the honest version of "autonomous ops"): a **drift-triggered retraining path** — drift detector crosses threshold → triggers a validated retrain → registers the new model only if it beats the incumbent on the holdout. **Ship it only with before/after numbers.** No vague "self-healing agent" claims.

**Acceptance Criteria:** the chosen item has a committed before/after benchmark table against a real baseline. If it can't be benchmarked, don't ship it.

**STOP. Update log.**

---

## §6. Dataset Specification

- **Primary: KuaiRec** (real Kuaishou short-video interactions; carries watch-ratio/dwell signals the ranker needs, making the short-video framing honest). Fallbacks: MicroLens-100k, or MovieLens-25M if access is a problem — prefer KuaiRec.
- **No synthetic-only training data for core metrics.** Invented benchmarks are meaningless and recruiters can smell them.
- **Only permitted synthesis:** replay logged interactions through Kafka to simulate a live stream. State this explicitly in `WRITEUP.md`: "interactions are real; the live stream is a replay of logged events."
- **Chronological split** with a code-level leakage assertion (rule 2).

---

## §7. API Contracts

Document these in `api/` (OpenAPI). Core endpoints:

**`POST /recommend`**
```
request:  { "user_id": str, "context": { "session_id": str, "ts": int, "device"?: str }, "k": int = 10 }
response: { "items": [ { "item_id": str, "score": float, "reason"?: str } ],
            "stage_latencies_ms": { "retrieve": float, "rank": float, "rerank": float, "total": float },
            "policy": { "ranker": str, "reranker": str, "bandit_arm"?: str } }
```

**`POST /feedback`**
```
request:  { "user_id": str, "item_id": str, "event_type": "watch"|"like"|"skip"|"share"|"comment",
            "watch_ratio"?: float, "dwell_ms"?: int, "session_id": str, "ts": int }
response: { "accepted": true }        # emits to Kafka; updates online features + feedback loop
```

**`GET /healthz`** → `{ "status": "ok", "components": { "retrieval": bool, "ranking": bool, "redis": bool, "kafka": bool } }`
**`GET /metrics`** → Prometheus exposition format (latency histograms, request counts, cache hits, drift gauge).

Contracts are versioned; the funnel must populate `stage_latencies_ms` for the latency budget.

---

## §8. Database Schemas (PostgreSQL)

```sql
-- items
item_id (PK), duration_s, category, tags[], text_features, created_at

-- users
user_id (PK), signup_ts, cohort

-- interactions  (source of truth; also replayed to Kafka)
event_id (PK), user_id (FK), item_id (FK), event_type,
watch_ratio, dwell_ms, session_id, ts   -- indexed on (user_id, ts) and (ts)

-- experiments  (or use MLflow's Postgres backend directly)
run_id (PK), model_name, params_json, metrics_json, baseline_name, baseline_metrics_json, created_at
```
- **Online features live in Redis**, not Postgres (low-latency reads) — note this design choice.
- MLflow uses this Postgres instance as its **backend store**; artifacts to local/volume.
- Every row in `experiments` records a **baseline** alongside the metric (enforces rule 1 at the storage layer).

---

## §9. Weekly Execution Plan (~12 weeks)

| Week | Phase | Milestone (must have a baseline where a metric is stated) |
|------|-------|-----------------------------------------------------------|
| 1 | P0 | Repo + compose up; KuaiRec ingested; chronological split + leakage assert; metrics+baseline harness; DB schema |
| 2–3 | P1 | Two-tower trained; hard-neg mining; FAISS IVF-PQ; Recall@100 **> baselines**; P95 recorded |
| 4–5 | P2 | DeepFM **> LightGBM**; full funnel via FastAPI; per-stage latency budget; thin demo → **MVP complete** |
| 6–7 | P3 | Kafka replay + Redis online features; `/feedback`; live update demo; throughput number |
| 8–9 | P4 | Multi-objective Pareto plot; bandit + **OPE (IPS/DR) > static** |
| 10 | P5 | A/B simulator w/ CIs; PSI/KL drift; Prometheus + Grafana live |
| 11 | P6 | K8s manifests; CI/CD green; caching + graceful-degradation demo |
| 12 | P7 | ONE benchmarked stretch (LLM cold-start **vs baseline**, or drift-triggered retrain w/ before/after) + polish README/WRITEUP |

If the semester compresses this, the **hard floor is end of Week 5** — a complete, defensible project.

---

## §10. Evaluation Methodology (consolidated)

- **Retrieval:** Recall@K, NDCG@K vs popularity + most-recent. Recall-vs-index-size curve.
- **Ranking:** NDCG@10, MRR, MAP, AUC vs LightGBM + no-personalization.
- **Re-ranking / bandit:** off-policy IPS + doubly-robust estimated lift vs static ranking; report estimator caveats.
- **Multi-objective:** Pareto frontier (engagement vs diversity vs freshness).
- **System:** per-stage P50/P95/P99 latency budget; throughput (events/sec, req/sec); cache-hit rate; (GPU util if applicable).
- **Monitoring:** PSI/KL drift on features + embeddings; offline A/B simulator with confidence intervals.
- **Every table names its baseline. Every claim in the README traces to a committed artifact.**

---

## §11. Final Deliverables (ordered by interview weight)

1. **Benchmark tables — every model vs its baseline** (highest weight; first thing Room 2 checks).
2. **Per-stage latency-budget table** (systems-design proof).
3. **`WRITEUP.md`** — design decisions, every scope cut *with reasoning*, and an honest "what didn't work and why" section (outweighs the whole README).
4. **OPE table + Pareto plot.**
5. **Architecture diagram** (funnel + streaming + eval loop + deployment).
6. **API docs (OpenAPI)** + **DB schema doc.**
7. **Prometheus/Grafana dashboards** (screenshot + live) + **drift report.**
8. **CI/CD config** + **K8s manifests** + graceful-degradation demo.
9. **`README.md`** — Room 1: diagram, headline benchmark table, one-command quickstart.

---

## §12. Resume-Worthy Achievements (honest, each tied to a measured deliverable)

- Two-tower retriever w/ hard-negative mining, Recall@100 = 0.XX vs 0.YY baseline; FAISS IVF-PQ, P95 < N ms.
- DeepFM ranker beating a GBDT baseline by X NDCG@10 in a retrieve→rank→serve funnel served at P95 < N ms end-to-end.
- Real-time Kafka→Redis online feature pipeline at N events/sec with sub-ms reads and a live feedback loop.
- Contextual-bandit re-ranker validated by off-policy evaluation (IPS + doubly-robust), X% estimated lift over static ranking.
- Offline A/B evaluation framework (with CIs) + embedding-drift detection (PSI/KL) surfaced on Prometheus/Grafana.
- Containerized, K8s-deployed, CI/CD'd multi-service system with caching and graceful-degradation fallbacks.

*(Every number is real, measured, and baseline-compared — the opposite of a padded résumé.)*

---

## §13. How You (Claude Code) Must Work

- **Read this entire spec first.** Confirm the mission and the Non-Negotiable Rules before writing anything.
- **One phase at a time:** propose a plan → get approval → build → pass Acceptance Criteria → update `BUILD_LOG.md` → **STOP.** Never jump ahead; never one-shot the project.
- **Commit per meaningful unit**, PR-sized, clear messages. No thousand-line dumps.
- **Write tests as you build.**
- **Every number is paired with a baseline.** If you can't produce a baseline, flag it and stop rather than shipping a bare number.
- **If tempted to add a technology not in §3, or to build a layer as a stub, STOP and ask.** The answer is almost always "cut scope and go deeper."
- **Update `BUILD_LOG.md` at every phase boundary** with what was built, headline numbers + baselines, and at least one honest failure/tradeoff note.
- **Never sacrifice depth for the appearance of completeness.** A smaller, deeper, fully-honest system is the entire goal.

**Begin by reading this spec and proposing your Phase 0 plan. Do not write code until that plan is approved.**
