# Phase 2 — ranking benchmark (oracle candidates)

Rank each eligible test user's logged impressions (real exposure set). Eligible users: **6848** (>= 5 impressions, >=1 engaged & >=1 not). NDCG@10 uses engaged gains; wNDCG@10 uses clipped watch-ratio gains (rewards the duration-debiased watch head); AUC pooled over all impressions. Baselines per rule 1.

| model | AUC | NDCG@10 | wNDCG@10 | MRR@10 |
|---|---|---|---|---|
| no-personalization (popularity) | 0.4475 | 0.2506 | 0.2856 | 0.3569 |
| LightGBM (baseline) | 0.6989 | 0.5794 | 0.5365 | 0.8212 |
| SeqRank (transformer) | 0.8406 | 0.7147 | 0.6271 | 0.8453 |
|   K1: mean-pool encoder | 0.8316 | 0.6924 | 0.6187 | 0.8289 |
|   K3: BCE-only | 0.8346 | 0.7159 | 0.6391 | 0.8511 |
| SeqRank + mixed negatives | 0.6209 | 0.5938 | 0.5075 | 0.7821 |

_Reproduce: `make eval-ranking`_

## Funnel candidates (K6 — retrieve 500 → rank)

Candidates = two-tower R1b top-500 per user (train∪val seen excluded), relevant = engaged test items, 6866 users. Bounded above by retrieval Recall@500 = 0.2978 — this table shows what ranking adds ON TOP of retrieval.

| model | Recall@10 | Recall@50 | NDCG@10 |
|---|---|---|---|
| retrieval order (no ranker) | 0.0126 | 0.0539 | 0.0654 |
| LightGBM re-rank | 0.0046 | 0.0284 | 0.0272 |
| SeqRank re-rank (impressions-only) | 0.0049 | 0.0295 | 0.0315 |
| SeqRank re-rank (+mixed negatives) | 0.0127 | 0.0537 | 0.0832 |
