# Bandit learnability probe — is the contextual headroom reachable?

Per-arm GBDT reward regression on 70% of oracle users, policy = argmax predicted reward, evaluated on the 424 held-out users (true oracle rewards). A flexible non-linear model is the strong test: if IT can't beat the best fixed arm, no bandit can, because the signal isn't in the features.

| policy | true reward | vs best-fixed |
|---|---|---|
| random arm | 1.5859 | -1.09% |
| **best fixed arm** (`engagement`) | 1.6034 | baseline |
| **non-linear (GBDT) policy** | 1.5857 | **-1.10%** |
| oracle ceiling (per-user best) | 1.6998 | +6.02% |

Best-arm classification accuracy: majority-class 0.325, GBDT 0.243 (chance 0.25).

**Verdict:** the non-linear model captures -18% of the 6.0% contextual headroom and classifies the best arm BELOW chance — the per-user best-arm signal is **not present** in the 12 aggregate context features. The bandit ties the best static arm because of a feature-information limit, not model capacity: a neural bandit would tie too. Capturing the headroom needs slate-structure-aware context features (candidate reward distribution, per-arm slate composition), not a bigger policy — a deliberate scope boundary (spec: one architecture, owned deeply).

_Reproduce: `make learnability`_
