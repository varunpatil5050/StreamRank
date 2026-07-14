# StreamRank

A production-grade short-form video recommender — the TikTok/Shorts funnel
(**retrieve 500 → rank 50 → re-rank → serve 10**) built end-to-end on 12.5M real
interactions: sequential transformer ranking, real-time Kafka→Redis online features, a
contextual bandit with off-policy evaluation **validated against ground truth**, drift
detection, K8s deployment, and a drift-triggered retraining gate.

**Every number in this repo ships with a baseline. Every claim traces to a committed
artifact. The failures are documented next to the wins** ([WRITEUP.md](WRITEUP.md) —
start there if you're evaluating this project).

## System

```mermaid
flowchart TB
  subgraph OFF["Offline (MLflow-tracked)"]
    KR["KuaiRec 12.5M interactions<br/>chronological split + leakage assert"]
    KR --> TT["two-tower retriever<br/>log-Q sampled softmax"]
    KR --> SR["SeqRank: causal transformer<br/>+ mixed negatives"]
    TT --> IDX["exact index (2.7 MB numpy)"]
  end
  subgraph STR["Streaming"]
    REP["replay producer<br/>(real logs, stated)"] --> K[("Kafka")]
    K --> CON["idempotent consumer<br/>14.3k ev/s"] --> RED[("Redis<br/>online features")]
  end
  subgraph SRV["Serving — P95 3.1 ms end-to-end"]
    RQ["POST /recommend"] --> F1["retrieve 500"] --> F2["rank 50"]
    F2 --> F3["ε-LinUCB × multi-objective<br/>re-rank (propensity logged)"] --> F4["top 10"]
  end
  IDX --> F1
  RED --> F2
  F4 --> K2[("recs.served<br/>decision log")]
  FB["POST /feedback"] --> K
  subgraph EVAL["Eval & ops"]
    ORC["fully-observed reward oracle"] --> OPE["OPE: IPS/SNIPS/DR<br/>audited vs truth"]
    DRF["drift PSI/KL"] --> GATE["retrain gate:<br/>register only if wins"]
    PRM["Prometheus → Grafana"]
  end
```

## Headline results (each vs its baseline — see `artifacts/` for full tables)

| Layer | Result | Baseline it beats |
|---|---|---|
| Retrieval | Recall@100 **0.0989**, Recall@500 0.2978 | +72% over 7-day windowed popularity (0.0576) — the *strong* baseline; all-time popularity is worse than random here |
| Ranking (oracle) | AUC **0.8406**, NDCG@10 0.7147 | +14 AUC pts over LightGBM (0.6989) on identical features |
| Ranking (funnel) | NDCG@10 **+27%** over retrieval order | after fixing stage-wise sample-selection bias with mixed negatives — the naive ranker made the funnel *worse* |
| Serving latency | **P95 3.1 ms** end-to-end (budget: 60 ms) | measured per-stage; k6 open-loop: 10,003 reqs, 0 failures, p95 9.2 ms at 300 RPS |
| Streaming | **14,317 ev/s** sustained, feature reads P99 0.23 ms | targets: 5,000 ev/s, 1 ms — idempotency kill/restart-tested |
| OPE | DR within **0.35% of ground truth**, 95% CIs cover | audited against KuaiRec's ~fully-observed matrix — the validation production systems can't run |
| Retrain gate | challenger **+10.6 AUC pts** → auto-registered | vs the incumbent, one-shot eval on untouched test |

## Five findings worth your interview hour

1. **Catalog churn dominates**: all-time popularity ranks *below random* on the test
   window; freshness features are load-bearing, and the Phase 7 retrain gate closes the
   loop — retraining on a fresher window alone bought +10.6 AUC points.
2. **Stage-consistency bias, measured then fixed**: a ranker trained only on logged
   impressions is excellent on-exposure (+14 AUC over GBDT) yet *degrades* the real
   funnel below no-ranking. 25% random mixed negatives restore recall parity and add
   +27% funnel NDCG. Two models, two specialists; the funnel-calibrated one serves.
3. **The OPE is audited, not asserted**: IPS/SNIPS/DR estimates are checked against a
   fully-observed reward oracle. DR lands within 0.35% of truth; IPS is shown unreliable
   (ESS 4.4%) — the diagnostics themselves tell you which estimator to trust.
4. **The bandit result is honest**: the contextual bandit *ties* the best static arm. A
   non-linear learnability probe proves the 5.8% contextual headroom is absent from the
   context features (below-chance best-arm classification) — so a neural bandit was
   proven futile *before* being built.
5. **Hard negatives — the textbook must-have — bought nothing** on this dense dataset
   (tie, at 3× training cost): mined "hard negatives" are mostly unobserved positives.
   Benchmarked, then cut.

## Quickstart

```bash
docker compose up -d              # kafka, redis, postgres, mlflow, prometheus, grafana
make download && make data        # KuaiRec -> parquet -> leakage-asserted split (~10 min)
make test                         # 63 tests

# training pipeline (laptop MPS/CPU; ~2h total, every stage MLflow-tracked)
make train-retrieval && make index
make ranking-features && make train-baseline && make train-ranker

# serve + live demo
make serve                        # FastAPI funnel on :8000 (P95 ~3 ms)
make consumer & make replay       # live event stream -> online features
make demo                         # streamlit: slates, explanations, live updates

# evaluation platform
make eval-retrieval eval-ranking  # benchmark tables (vs baselines, always)
make ope ab-sim drift latency     # OPE w/ oracle audit, paired A/B, drift, budget
make retrain-gate                 # drift alert -> retrain -> gated registration

# deployment
make image && make kind-up && make load-test
```

## Repo map

```
src/streamrank/
├── data/          ingest, chronological split (leakage-asserted), labels (D2Q-style q_w)
├── metrics/       Recall/NDCG/MRR/MAP + baselines — built & property-tested FIRST
├── retrieval/     two-tower (log-Q corrected), ANN study (Flat vs IVF-PQ crossover)
├── ranking/       SeqRank causal transformer, LightGBM baseline, mixed negatives
├── multiobjective/ greedy MMR re-rank (engagement/diversity/freshness), Pareto
├── bandit/        ε-greedy LinUCB, reward oracle, OPE + diagnostics, learnability probe
├── streaming/     Kafka replay + idempotent consumer (deterministic event ids)
├── serving/       FastAPI funnel, fallback ladder, decision logging, degradation demo
├── eval/          benchmarks, A/B simulator (BCa + MDE), drift (PSI/KL), latency
├── ops/           drift-triggered retrain gate + model registry
└── observability/ Grafana provisioning + live-metrics snapshot
```

Key documents: **[WRITEUP.md](WRITEUP.md)** (design decisions, what didn't work — the
document that matters) · [BUILD_LOG.md](BUILD_LOG.md) (phase-by-phase log with honest
notes) · [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) (the technical design) ·
[artifacts/](artifacts/) (every benchmark table and figure referenced above).

## Honest limitations

Single-machine scale (7k users / 10.7k items — the [ANN study](artifacts/retrieval_ann_study.md)
and [WRITEUP §scale](WRITEUP.md) cover what changes at 10⁸ users); the "live" stream is a
replay of real logged interactions (stated everywhere it matters); position bias is named
but not modeled (KuaiRec logs no positions); the bandit's context features demonstrably
cannot capture the per-user headroom (measured, with the fix identified).
