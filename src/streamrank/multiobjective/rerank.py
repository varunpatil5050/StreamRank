"""Multi-objective slate construction (plan §6.1): greedy MMR-style selection over the
ranker's top-50.

score(i | S) = w_e * U(i) + w_d * min_{j in S}(1 - cos(e_i, e_j)) + w_f * exp(-age_i / λ)

U comes from SeqRank, e from the retrieval item space (diversity is about catalog
geometry, not ranker internals), age in days. ILD (intra-list diversity) = mean pairwise
cosine distance of the slate — the y-axis of the Pareto frontier.
"""

from __future__ import annotations

import numpy as np


def greedy_rerank(
    utility: np.ndarray,          # (N,) ranker utility, higher better
    emb: np.ndarray,              # (N, d) L2-normalized item embeddings
    age_days: np.ndarray,         # (N,)
    w_e: float, w_d: float, w_f: float,
    k: int = 10,
    halflife_days: float = 7.0,
) -> np.ndarray:
    """Return indices (into the candidate arrays) of the selected slate, in order."""
    n = len(utility)
    k = min(k, n)
    fresh = np.exp(-age_days * np.log(2.0) / halflife_days)
    base = w_e * utility + w_f * fresh
    selected: list[int] = []
    # max cosine similarity of each candidate to the selected set (incremental)
    max_sim = np.full(n, -1.0)
    taken = np.zeros(n, dtype=bool)
    for _ in range(k):
        if selected:
            div = 1.0 - np.maximum(max_sim, 0.0)
        else:
            div = np.ones(n)  # first pick: diversity term is neutral (max entropy)
        score = base + w_d * div
        score[taken] = -np.inf
        pick = int(np.argmax(score))
        selected.append(pick)
        taken[pick] = True
        max_sim = np.maximum(max_sim, emb @ emb[pick])
    return np.array(selected, dtype=np.int64)


def ild(emb_slate: np.ndarray) -> float:
    """Intra-list diversity: mean pairwise (1 - cosine) over the slate."""
    if len(emb_slate) < 2:
        return 0.0
    sims = emb_slate @ emb_slate.T
    iu = np.triu_indices(len(emb_slate), k=1)
    return float((1.0 - sims[iu]).mean())
