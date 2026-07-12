# Phase 5 — offline A/B simulator (paired, oracle-priced)

Policy **A = `bandit`** vs **B = `balanced`**, both run on the same 1411 oracle users on identical contexts; reward = true oracle slate watch-ratio. Paired design (per-user Δ cancels between-user variance). BCa bootstrap over users (1000 resamples).

| quantity | value |
|---|---|
| mean reward A | 1.5947 |
| mean reward B | 1.5963 |
| **paired Δ (A−B)** | **-0.0017** |
| 95% BCa CI | [-0.0084, +0.0041] |
| relative lift | -0.10% |
| two-sided p (paired t) | 0.579 |
| significant at 0.05 | no |
| per-user Δ std | 0.1122 |
| **MDE @ 80% power** | **±0.0084** (0.52%) |
| users where A≠B | 761 / 1411 |

**Reading the power line**: with n=1411 users the smallest true effect this design could reliably detect is ±0.0084 reward (0.52%). If |Δ| < MDE and the CI covers 0, the honest conclusion is *no detectable difference at this sample size* — not *no difference*. Reporting MDE alongside the estimate is what separates a measurement from a vibe.

Consistency check: this forward A/B and the Phase 4 OPE (`ope_table.md`) estimate the same bandit-vs-static contrast by independent routes (direct oracle rollout vs importance-weighted logs); they agree in sign and rough magnitude.

_Reproduce: `make ab-sim`_
