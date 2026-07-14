# Phase 7 — drift-triggered retrain with validation gate

Trigger: category-shift PSI **0.278** ≥ alert 0.2 (control window
0.0184 — quiet; detector validity proven two-sided in Phase 5). Retrain =
same architecture/config on the FRESHER train+val window, fixed 2-pass budget
(no early-stop: val is inside the window, and touching test would leak the gate).
Gate = one-shot eval on the untouched test window, oracle-candidates protocol identical
to `ranking_benchmark.md`. Challenger registers only if it beats the incumbent on BOTH
NDCG@10 and AUC.

| metric | incumbent `main_mixneg` | challenger `retrain_20260714` | Δ |
|---|---|---|---|
| AUC | 0.6209 | 0.7272 | +0.1063 |
| NDCG@10 | 0.5938 | 0.6561 | +0.0623 |
| wNDCG@10 | 0.5075 | 0.5532 | +0.0458 |
| MRR@10 | 0.7821 | 0.8132 | +0.0311 |

**REGISTERED** — challenger beats the incumbent on both gate metrics; the serving pointer (`models/ranking/SERVING`) now names it.

Registry: `models/ranking/registry.json` (append-only decision log). No LLM in the loop —
the gate is a measured comparison (MASTER_SPEC rule 5).

_Reproduce: `make retrain-gate`_
