# StreamRank — Design Decisions, Trade-offs, and What Didn't Work

This is the Room 2 document: not what the system does, but *why it's built this way*,
what was deliberately cut, and what failed along the way. Every claim here has a committed
artifact or a test behind it; where a decision was a judgment call, the rejected
alternative is named. Raw chronology lives in [BUILD_LOG.md](BUILD_LOG.md).

The governing principle, applied throughout: **depth on a few layers, each number with a
baseline, beats breadth across many shallow ones.** When a "must-have" component failed
its benchmark, it was cut and the benchmark kept.

---

## 1. Data & labels — the decisions everything else stands on

**Chronological split, enforced in code.** Train/val/test split at global time boundaries
(80/10/10), never randomly — random splits leak future interactions into training, the #1
recommender-eval bug. The leakage assertion runs at the top of every training entrypoint
and in CI, and a pytest proves it *fires* on a random split. Boundaries are pinned in
config so every experiment shares one split.

**What does the model predict? (The spec never said.)** KuaiRec's signal is
`watch_ratio = play_duration / video_duration`. Decisions:
- `engaged := watch_ratio ≥ 1.0` (τ chosen from the EDA distribution — 34.2% positive
  rate; sensitivity at τ ∈ {0.7, 1.0, 2.0} committed, because a label threshold without
  its sensitivity analysis is a hidden hyperparameter).
- **Duration-debiased watch quantile `q_w`**: the EDA measured a 12× duration confound
  (median watch_ratio 1.84 in the shortest duration decile vs 0.15 in the longest). A
  model regressing raw watch_ratio learns "recommend short videos." `q_w` = the empirical
  CDF of clipped watch_ratio *within the item's duration decile*, fit on train only —
  the core idea of Kuaishou's D2Q, at portfolio scale.

**The dataset's superpower, used deliberately.** KuaiRec's small matrix (1,411 users ×
3,327 items) is ~99.6% observed — the true reward of *any slate* over that support is
computable. It serves as the **reward oracle** for the bandit simulation, the A/B
simulator, and — most importantly — for auditing the off-policy estimators against ground
truth (§4). Missing cells are excluded from slate rewards, never imputed as zero: zero
imputation systematically penalizes exploratory policies, which visit unobserved cells
more often by construction.

**Bias register.** Exposure bias (logs come from a live recommender): mitigated by the
oracle-based evaluations and popularity-stratified metrics; not fully removable offline.
Duration confound: handled by `q_w`. In-batch sampling bias: log-Q correction (§2).
Position bias: KuaiRec logs no positions — *named as a limitation rather than modeled
with invented data*.

---

## 2. Retrieval — two-tower, and what the ablations actually said

One architecture, owned deeply: a two-tower model (item: id + category + duration-decile
embeddings → MLP → L2-norm; user: mean-pooled history + hour → MLP → L2-norm). Pooling —
not attention — in the user tower is deliberate: the sequence-depth budget is spent in the
ranker where per-candidate scoring exploits it; retrieval needs a cheap, cacheable vector.

**Log-Q correction was the whole game** (`artifacts/retrieval_benchmark.md`). In-batch
negatives arrive ∝ popularity; uncorrected, the model learns to suppress popular items.
The ablation: without correction, val Recall@100 peaked at epoch 0 and *decayed* (0.111);
with it, training climbed to a stable plateau (0.190) — **+70% on test and the
instability gone**. This single subtracted `log q̂(j)` term is the highest-leverage line
of ML code in the project.

**Hard negatives failed their benchmark and were cut.** Mining rank-band 20–200 negatives
(skipping top-20 as likely unobserved positives) produced a statistical tie with plain
log-Q — at 3× the training cost. Why: KuaiRec is ~16% dense, so top-ranked non-engaged
items are disproportionately *future or unobserved positives*, and "hard negatives" are
frequently false negatives. The textbook must-have, benchmarked and removed; both rows
stay in the committed table.

**The baseline had to be made harder before the win was real.** All-time popularity
scores *below random* on the test window (0.0048 vs 0.0082 Recall@100) — extreme catalog
churn makes cumulative popularity anti-signal. Reporting a win over it would have been
hollow, so a 7-day **windowed** popularity baseline was added (0.0576 — 12× stronger).
The two-tower beats *that* by +72%. Stratified metrics tell the honest story of where:
windowed popularity actually wins on head items (R@500 0.357 vs 0.318); the learned model
earns its keep on the tail (0.146 vs 0.005) — long-tail generalization is what retrieval
is *for* in a churning catalog.

**The serving index is a numpy matmul, and that's the point**
(`artifacts/retrieval_ann_study.md`). At 10.7k items × 64d, the entire corpus is 2.7 MB
and one exact query is ~0.2 ms — an ANN library adds nothing but a dependency. IVF-PQ was
built anyway *as a measured scaling study*: 24 configurations show the best PQ setting
trades 15% recall to save 0.13 ms. The crossover math (PQ pays at ~10⁶–10⁷ items) is the
interview answer; cargo-culting FAISS into the serving path would have been the opposite
of engineering. (It also dodged a real crash — §7.)

---

## 3. Ranking — SeqRank, the funnel bias, and the fix

**Why a sequential transformer and not DeepFM/DLRM:** order *is* the signal in short-form
feeds — "three cooking videos in the last minute" and "three cooking videos last week"
are different states that any bag-of-features model collapses. SeqRank: 2-layer causal
transformer over the last 50 events (token = item ∥ watch-bucket ∥ time-gap-bucket
embeddings), 1.07M parameters. Small is a feature: it's what makes CPU serving honest.

**The serving trick that makes the funnel cheap**: the encoder runs *once* per request
to produce the session embedding; 500 candidates are scored by a light head only. Rank
stage: P95 1.3 ms on CPU.

**Trained on all 10M logged impressions — no negative sampling at this layer.** KuaiRec
logs true exposure, so engaged=0 rows are real negative impressions. Two heads: BCE on
`engaged` + CE on the `q_w` quantile bucket. The per-epoch gradient-cosine probe between
the two losses read +0.16 to +0.46 — mildly aligned, never conflicting — which is the
*measured* justification for skipping PCGrad rather than a claim.

**Ablations** (`artifacts/ranking_benchmark.md`, oracle candidates, 6,848 users):
LightGBM on the identical non-sequential feature set — so the comparison isolates
sequence modeling — reaches AUC 0.6989. SeqRank: **0.8406** (+14 pts), NDCG@10 0.7147 vs
0.5794. K1 (mean-pool encoder): the transformer is worth +2.2 NDCG points over pooling —
it earns its latency, though pooling is respectable. K3 (BCE-only): a wash for *ordering*
— the quantile head's value is calibrated watch prediction (used by the re-ranker and
ops), not rank order, and the α/β fusion sweep confirming β=0 said the same thing.

**The most important result in the project: the funnel table.** The impressions-trained
ranker — excellent on-exposure — *degraded the deployed funnel below no-ranking*
(Recall@10 0.0049 vs retrieval order's 0.0126). Diagnosis: retrieval candidates live
outside the exposure distribution the ranker was fit on; its scores there are
uncalibrated. This is textbook stage-wise sample-selection bias, and it's invisible in
oracle-candidate evaluation — which is exactly why the benchmark evaluates *both*
regimes. The fix: re-item 25% of each training batch to random catalog items labeled
negative ("the user was shown a random item" counterfactual). Result: recall parity with
retrieval order restored (0.0127) and **+27% funnel NDCG@10** (0.0832 vs 0.0654). Honest
cost, stated: the mixed model drops to 0.62 AUC on-exposure. The two checkpoints are
*stage specialists*; the funnel-calibrated one serves. Follow-up identified but not done:
retrieval-sampled (not uniform) negatives should recover part of the on-exposure gap.

---

## 4. Re-ranking, the bandit, and OPE — the causal layer

**Multi-objective slate construction**: greedy MMR over the ranker's top-50 —
`w_e·U + w_d·diversity + w_f·freshness` — swept into a Pareto frontier priced by the
oracle (`artifacts/pareto.png`): true engagement spans 1.547–1.607 as diversity spans
0.39–0.55. The four bandit arms are named points on that frontier.

**Why policy-level arms (4 weight presets) and not per-item slate bandits**: exact
propensities, tractable OPE variance, clean reward attribution. Per-item slate actions
explode combinatorially and make honest OPE impossible at this scale.

**Why ε-greedy LinUCB**: pure LinUCB's argmax is deterministic — logged propensities
degenerate and IPS/DR become undefined. The ε-wrapper (`p = ε/K + (1−ε)·1[greedy]`)
logged with every decision — including into the live `recs.served` stream — is the single
most load-bearing field in the system: without it, no off-policy evaluation, offline or
online.

**The OPE is audited against ground truth** (`artifacts/ope_table.md`) — the thing
production systems can never do, and the reason this dataset was chosen. DR lands within
**0.35% of the oracle truth** and the bootstrap CIs cover it; IPS, on the same logs, is
shown to be untrustworthy (ESS 4.4%, wild clipping sensitivity) while SNIPS/DR are
stable. The diagnostics (ESS, weight histogram, overlap check, clip sensitivity,
cluster-bootstrap CIs) aren't decoration — they are what flagged both a methodology bug
(below) and the correct estimator to believe.

**The honest headline: the bandit ties the best static arm** (−0.10% true vs balanced;
+0.70% over a random arm). A 5.8% contextual ceiling exists (65% of users have a
non-engagement best arm), so the follow-up question was: is the signal weak-but-linear,
or absent? The **learnability probe** (`artifacts/bandit_learnability.md`) answers it: a
gradient-boosted per-arm reward model — strictly more expressive than any neural bandit
needs to be here — *also* loses to the best fixed arm and classifies the per-user best
arm **below chance** (0.243 vs 0.25). The headroom is not reachable from the 12 aggregate
context features; which arm wins depends on slate-level item structure the context
abstracts away. A neural bandit was therefore proven futile *before being built* — the
reason-with-a-number discipline applied to scope itself. The fix, if pursued: context
features carrying candidate-set structure (per-arm slate composition, predicted-reward
distributions), not policy capacity.

**Two evaluations, one answer.** The forward A/B simulator (paired per-user design, BCa
bootstrap, `artifacts/ab_sim_report.md`) independently reproduces the OPE's bandit-vs-
static contrast (−0.10%) by a different route entirely — direct oracle rollout vs
importance-weighted logs. It also reports **MDE ±0.52% at 80% power**, which converts the
null into a precise statement: *no detectable difference at n=1,411*, not *no difference*.

---

## 5. Streaming & serving — where the milliseconds actually were

**Streaming** (`artifacts/streaming_throughput.md`): Kafka replay of real logged events
(`source=replay` on every message — the stream is honest about being a replay) into an
idempotent consumer maintaining Redis online features. Deterministic event ids
(uuid5 of user:item:ts:source) make at-least-once redelivery converge by construction;
the kill/restart test redelivers for real and asserts state equivalence. **14,317 ev/s
sustained** (target 5k), feature reads P99 0.23 ms.

**Serving**: FastAPI funnel with per-stage deadlines and a fallback ladder that was
*demonstrated, not claimed* (`artifacts/degradation_demo.md`): six fault injections
(redis, bandit, ranker, index, cold user, healthy control), each serving a full slate
with the correct flagged fallback. The demo caught a real gap — redis-down originally
degraded *silently*. End-to-end **P95 3.1 ms** against a 60 ms budget; k6 open-loop
(constant arrival rate — closed-loop VU tests hide tails behind back-pressure) at
50/150/300 RPS: 10,003 requests, zero failures, p95 9.2 ms.

**Training–serving skew discipline**: online features feed the *sequence* the model was
trained to consume. The head's batch scalars (item popularity, engagement rate) are NOT
swapped for online variants at serve time — the model learned batch semantics, and
silently substituting distributions is the classic skew bug. Online item stats are
maintained for monitoring and for a future retrain that includes them *from the start*.
Same discipline for the bandit context: one `build_context` function shared by simulator
and serving.

---

## 6. Eval platform, deployment, and the ops loop

**Drift detection**: PSI over reference-quantile bins + KL on embedding projections, with
**two-sided acceptance** — it must fire on an injected category shift (PSI 0.278, alert)
*and* stay silent on control windows (< 0.03). A detector that only ever alarms is as
useless as one that never does. Gauges flow to Prometheus/Grafana (8-panel provisioned
dashboard; the committed figure renders the same live series — no browser was available
to screenshot Grafana, so the figure is honest rather than pretty).

**Deployment**: multi-stage Docker image (CPU torch, models baked, 2.11 GB), kind
deployment of 7 kustomize resources with passing probes, HPA, and CI that builds the
dependency stage (models are gitignored; the runtime bake is a CD concern — stated, not
fudged). A real incident during the kind deploy: API pods started before Redis and cached
the dead connection — the fallback ladder turned an outage into a flagged soft-degrade;
the production fix (readiness gate / connect-retry) is named.

**The retrain gate** (`artifacts/retrain_gate.md`) is the honest version of "autonomous
ops" — no LLM reading dashboards, just measurement: drift alert → fixed-budget retrain on
the fresher train+val window (no early stop: val is inside the window and test must stay
untouched; fusion weights inherited, because sweeping on your own training data is
self-selection) → **one-shot** gate evaluation on test under the exact committed
benchmark protocol → register only on strict wins on *both* NDCG@10 and AUC (a tie keeps
the incumbent — churn without measured gain is free regression risk). Result: challenger
**+10.6 AUC points** (0.6209 → 0.7272), registered, serving pointer updated. This closes
the project's first finding as its last: in a catalog this churned, *model freshness
beats architecture work*, now as a measured before/after.

---

## 7. What didn't work — the forensics file

The most useful section. Grouped by the lesson, not the chronology.

### ML findings (benchmarks that said no)
- **All-time popularity < random** (catalog churn) → forced the stronger windowed
  baseline; honesty about baselines changed the headline claim.
- **Hard negatives: tie at 3× cost** on dense data (false-negative contamination). Cut.
- **The impressions-only ranker broke the funnel it was built for** (§3). The fix cost
  one flag; *finding* it required evaluating the funnel, not just the oracle set.
- **The linear bandit tied; the non-linear probe proved the ceiling unreachable** from
  these features (§4). The expensive extension was killed by a cheap experiment.

### Performance forensics (the milliseconds were never where expected)
- **`nn.TransformerEncoderLayer` with causal+padding masks hits an MPS slow path.**
  Observation: with right-padding, causal attention, and last-valid-token readout, the
  padding mask is *mathematically unnecessary* (no valid position can attend to a later
  pad). A lean SDPA block with `is_causal=True` — equivalence pinned by a unit test —
  cut steps 225→136 ms. `torch.compile` on MPS made it *slower* (202 ms). Measured, kept.
- **`np.load` on `.npz` is lazy**: every per-step key access re-decompressed the entire
  10M-row array — 500 of 700 ms/step was silent decompression, invisible because the
  synthetic benchmark never touched the file. `dict(npz.items())`: host cost → 6.5 ms.
- **Any per-step `.cpu()` readback stalls MPS's deferred pipeline** — batches are now
  assembled host-side in numpy and shipped one direction.
- **The Redis consumer missed its target 30×**: 2 round trips *per event*. Batching
  dedupe gates + applies across each consumed batch (2 RTTs per 500 events): 0.5k →
  14.3k ev/s. Third layer of the project where the budget was round-trips, not compute —
  that's the theme.
- **The system underflowed its own Prometheus histogram** (buckets sized for the 60 ms
  budget; the funnel runs ~3 ms) — and changing buckets mid-flight corrupts
  `histogram_quantile` over the rate window (mixed `le` schemas; fresh TSDB required).
  Bucket schemas are effectively immutable for a live series.

### Distributed-systems lessons (small scale, real physics)
- **"Exit after exactly N applied events" deadlocks an at-least-once consumer**: post-
  restart redelivery consumes the quota as dupes, and the consumer polls an empty stream
  forever. Fix: end-of-stream idle-exit + a fresh topic per bench run. The general form —
  exact-count completion conditions are wrong for at-least-once streams — bites real
  pipelines.
- **faiss + torch in one process = two bundled OpenMP runtimes = segfault** (the
  `KMP_DUPLICATE_LIB_OK` workaround crashes exactly as documented). Root fix, not a
  band-aid: serving needs no ANN library at this scale (§2) — faiss lives in the offline
  study, its own process. One OpenMP runtime per process, always.
- **Pods started before Redis and cached the dead connection** — soft-degraded (flagged)
  rather than an outage, thanks to the fallback ladder; readiness gating is the real fix.
- **28.8% of test-window rows are same-second repeat exposures** that collapse under
  deterministic event ids — desired semantics for online features, trade-off documented.

### Methodology bugs (caught by the project's own diagnostics)
- **γ=0.999 forgetting in a stationary offline simulation** silently discarded ~29k of
  30k rounds. The ESS diagnostic caught it (5.9% → 30.7% after separating sim γ=1.0 from
  serving γ<1), and |DR−truth| tightened 0.020 → 0.0055. Forgetting is a live-serving
  tool, not an evaluation default.
- **The first ingest nearly shrank the reward oracle**: a timestamp filter valid for
  training data dropped 182k oracle rows where ts is irrelevant. A filter justified for
  one consumer can quietly damage another.
- **A demo bug the system caught**: feedback events with a malformed 1975 timestamp were
  correctly rejected by the history merge as older-than-batch instead of polluting the
  sequence head.

---

## 8. What was consciously not built (and why that's the point)

Spark/Flink/Ray (Kafka+Redis beats the throughput target 2.9× alone); Triton (TorchScript
on CPU is 20× under budget — profile first); ScaNN next to FAISS (one ANN library, and
even that one only offline); offline RL / CQL / IQL (unvalidatable without live users —
the OPE'd bandit is the defensible instrument); an LLM in the ops loop (the drift gate is
a measured comparison; an LLM reading Grafana is theater); schema registry, Feast, gRPC,
Kafka exactly-once (each: complexity ≫ value at this scale, each with the load actually
measured); a neural bandit (proven futile by the learnability probe *before* being
built); DeepFM as the flagship (2017 bag-of-features vs the sequence signal — demoted to
an optional baseline); Hydra (one flat YAML until there are sweeps). Every cut has a
number or a measured reason attached, and that is deliberate: the maturity claim of this
project is not the components it has, but the discipline about the ones it doesn't.

## 9. What I'd do next, in order

1. **Retrieval-sampled negatives for the ranker** — recover on-exposure AUC without
   giving back the funnel win (§3's identified follow-up).
2. **Slate-structure bandit context** — the measured path to the 5.8% ceiling (§4).
3. **Online head features via retrain** — the skew-safe way to use the Redis item stats.
4. **Readiness gating + connect-retry in K8s** — from the deploy incident.
5. **Training–serving skew job** (plan §8.3) — snapshot 1% of request features, recompute
   offline, alert on disagreement; designed, not yet built.

## 10. Reproduction

Every table names its source; every artifact has a one-command reproduction
(`make <target>`, footer of each artifact file). The full pipeline from raw download to
registered retrain is ~13 make targets, listed in [README.md](README.md); the per-phase
acceptance criteria and their evidence are in [BUILD_LOG.md](BUILD_LOG.md).
