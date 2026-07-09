# Phase 1 — retrieval benchmark

Eligible test users: **6866** · candidates: 9072 train items minus user's train∪val items · relevant = engaged test items · history window: train∪val · chronological split (leakage-asserted). Strata by train count: head=top 10% of items, torso=next 40%, tail=bottom 50%. ms/query = exact scoring P95 (see ANN study for IVF-PQ).

| model | Recall@100 | Recall@500 | NDCG@100 | MRR@100 | R@500 head | R@500 torso | R@500 tail | ms/query |
|---|---|---|---|---|---|---|---|---|
| random | 0.0083 | 0.0421 | 0.0071 | 0.0220 | 0.0320 | 0.0576 | 0.0626 | nan |
| popularity (all-time) | 0.0049 | 0.0275 | 0.0046 | 0.0144 | 0.4210 | 0.0276 | 0.0000 | nan |
| popularity (7d window) | 0.0576 | 0.2460 | 0.0533 | 0.1195 | 0.3567 | 0.6047 | 0.0054 | nan |
| most-recent | 0.0436 | 0.2157 | 0.0412 | 0.0994 | 0.2688 | 0.4519 | 0.1073 | nan |
| two-tower [r1a] | 0.0583 | 0.2295 | 0.0486 | 0.0921 | 0.0728 | 0.4893 | 0.1834 | 0.2588 |
| two-tower [r1b] | 0.0989 | 0.2978 | 0.0877 | 0.1707 | 0.3180 | 0.6751 | 0.1459 | 0.0425 |
| two-tower [r2] | 0.0983 | 0.2975 | 0.0878 | 0.1758 | 0.3193 | 0.6733 | 0.1470 | 0.2539 |

_Reproduce: `make eval-retrieval`_
