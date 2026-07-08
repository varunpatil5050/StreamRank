# Phase 0 — baseline table (metrics harness proof)

Eligible test users: **6866** · candidates: 9072 train items minus user's train items · relevant = engaged (watch_ratio ≥ 1.0) in test window · chronological split (leakage-asserted).

| model | Recall@100 | Recall@500 | NDCG@100 | MRR@100 | MAP@100 |
|---|---|---|---|---|---|
| random | 0.0082 | 0.0416 | 0.0071 | 0.0219 | 0.0005 |
| most-recent | 0.0381 | 0.1934 | 0.0357 | 0.0914 | 0.0042 |
| popularity | 0.0048 | 0.0269 | 0.0045 | 0.0140 | 0.0003 |

Every future retrieval/ranking number reports against these rows (MASTER_SPEC rule 1).

_Reproduce: `make data && make baseline-table`_
