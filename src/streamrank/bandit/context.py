"""Bandit context vector (plan §6.2): ONE definition shared by the simulator and the
serving path — the same skew discipline as features.yaml (§8.3). 12 dims:

[bias, log_n_events, eng_rate, mean_w, recent_w_mean(10), w_trend(last10-prev10),
 log_seq_len, hour_sin, hour_cos, cat_entropy(last 20), retr_score_mean(top50),
 retr_score_std(top50)]
"""

from __future__ import annotations

import numpy as np

CONTEXT_DIM = 12


def build_context(
    hist_w: np.ndarray,          # (L,) clipped watch ratios, chronological
    hist_cats: np.ndarray,       # (L,) category ids of history items
    n_events: int,               # user's total event count (batch agg)
    eng_rate: float,
    mean_w: float,
    now_ts: int,
    retr_scores: np.ndarray,     # (C,) retrieval scores of the candidate set
) -> np.ndarray:
    last10 = hist_w[-10:] if len(hist_w) else np.zeros(1)
    prev10 = hist_w[-20:-10] if len(hist_w) > 10 else last10
    tail = hist_cats[-20:] if len(hist_cats) else np.zeros(1, dtype=np.int64)
    _, counts = np.unique(tail, return_counts=True)
    p = counts / counts.sum()
    entropy = float(-(p * np.log(p + 1e-12)).sum())
    hour = (now_ts % 86_400) / 3_600.0
    x = np.array([
        1.0,
        np.log1p(n_events),
        eng_rate,
        mean_w,
        float(last10.mean()),
        float(last10.mean() - prev10.mean()),
        np.log1p(len(hist_w)),
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        entropy,
        float(retr_scores.mean()) if len(retr_scores) else 0.0,
        float(retr_scores.std()) if len(retr_scores) else 0.0,
    ], dtype=np.float64)
    assert len(x) == CONTEXT_DIM
    return x
