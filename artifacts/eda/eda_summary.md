# Phase 0 EDA summary

- Interactions: **12,530,806** · users: 7,176 · items: 10,728 · density: 0.1628
- Temporal span: 2020-06-23 → 2020-09-09 (chronological split boundaries live in
  `data/processed/split_boundaries.json`)
- watch_ratio: mean 0.945, median 0.723, p99 4.793 (long tail ⇒ clip at 3.0)

## τ sensitivity (label: engaged := watch_ratio ≥ τ)

| tau | positive rate | positives |
|---|---|---|
| 0.7 | 0.5147 | 6,449,572 |
| 1.0 | 0.3382 | 4,238,228 |
| 2.0 | 0.0747 | 936,568 |

Decision: see `config/data.yaml` `labels.tau`. The chosen τ and this table ship together —
a label threshold without its sensitivity analysis is a hidden hyperparameter.

## Duration confound (justifies q_w quantile labels — plan §3.3)

See `watch_ratio_vs_duration.png` + `duration_decile_stats.csv`: shorter items get
systematically higher watch ratios, so raw watch_ratio as a target teaches
"recommend short videos". q_w normalizes within duration deciles.

## Session structure

- Derived sessions (30-min inactivity gap; KuaiRec has no session ids; sample of 1000 users)
- sessions/user: median 119, p90 193
- events/session: median 4, p90 32

