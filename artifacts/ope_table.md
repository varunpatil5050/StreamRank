# Phase 4 — off-policy evaluation (with oracle agreement)

ε-greedy LinUCB (ε=0.1, sim γ=1.0 — stationary offline eval; serving uses γ=0.999) over 4 re-rank policy arms; 30,000 logged rounds over 1411 oracle users (support-constrained, mean slate coverage 99.3%). OPE on the held-out second half; q̂ (per-arm ridge) fit on the first half. Rewards are oracle EXPECTED slate rewards (no impression noise) — log randomness comes from user sampling + ε.

| policy | IPS | SNIPS | DR [95% CI] | **oracle truth** | |DR−truth| | ESS/n |
|---|---|---|---|---|---|---|
| learned (final greedy) | 1.5989 | 1.5993 | **1.6001** [1.5813, 1.6198] | 1.5947 | 0.0055 | 30.66% |
| static `balanced` | 1.6014 | 1.6161 | **1.6161** [1.5877, 1.6449] | 1.5963 | 0.0198 | 4.44% |

**DR lift over static: -0.99% (true -0.10%); over uniform-random arm: +0.70% (true).**

Oracle reference points (hindsight, unavailable to the bandit or OPE):

| reference | true mean reward | note |
|---|---|---|
| uniform-random arm | 1.5836 | no-learning floor |
| learned bandit | 1.5947 | beats random, ties best static |
| static `balanced` | 1.5963 | the deployed default |
| best fixed arm (`engagement`) | 1.6031 | hindsight single best |
| contextual ceiling | 1.6965 | per-user oracle-best arm |

Reading: the bandit learns real signal (+0.70% over random) but a LINEAR policy over 12 aggregate context features does not capture the 5.8% contextual headroom — which arm wins per user depends on slate-level item structure the context vector abstracts away. Honest result: bandit ≈ best static arm; the capturable win would need a non-linear policy (future work), not more data.

Clip sensitivity (IPS, learned): clip@5=1.5235 · clip@10=1.5343 · clip@20=1.5558 — clipping trades variance for downward bias; ESS above says how much mass the weights concentrate.

Arm pulls: engagement=9,086, diverse=7,067, fresh=2,241, balanced=11,606

Pareto frontier: `artifacts/pareto.png` — 18 weight settings, oracle reward spanning [1.5471, 1.6065] as ILD spans [0.390, 0.554]; the 4 bandit arms are labeled points on it.

**Agreement check**: every estimator is audited against the fully-observed small-matrix truth — the validation production systems cannot run (no oracle exists at scale), which is exactly why this dataset was chosen (plan A3).

_Reproduce: `make ope`_
