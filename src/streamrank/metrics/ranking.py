"""Ranking metrics. Built and property-tested before any model exists (MASTER_SPEC P0):
a bug here silently corrupts every downstream number.

Conventions (documented once, applied everywhere):
- `ranked`: per-user arrays/sequences of item ids, best first.
- `relevant`: per-user sets of relevant item ids (binary metrics).
- `gains`: per-user dict {item_id: gain >= 0} (graded NDCG).
- Users with no relevant items (or all-zero gains) are EXCLUDED from the mean —
  they are undefined for these metrics, and counting them as 0 would let eval-set
  composition silently move every number.
- Recall@K = |top-K hits| / |relevant| (uncapped denominator — the standard form;
  perfect ranking gives min(K, |rel|)/|rel|, monotone in K).
"""

import math
from collections.abc import Mapping, Sequence, Set


def _mean(vals: list[float]) -> float:
    if not vals:
        raise ValueError("No users with relevant items — metric undefined on this input.")
    return sum(vals) / len(vals)


def recall_at_k(ranked: Sequence[Sequence[int]], relevant: Sequence[Set[int]], k: int) -> float:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    vals = []
    for r, rel in zip(ranked, relevant, strict=True):
        if not rel:
            continue
        hits = sum(1 for i in r[:k] if i in rel)
        vals.append(hits / len(rel))
    return _mean(vals)


def _dcg(items: Sequence[int], gains: Mapping[int, float], k: int) -> float:
    return sum(gains.get(i, 0.0) / math.log2(p + 2) for p, i in enumerate(items[:k]))


def ndcg_at_k(
    ranked: Sequence[Sequence[int]], gains: Sequence[Mapping[int, float]], k: int
) -> float:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    vals = []
    for r, g in zip(ranked, gains, strict=True):
        pos = {i: v for i, v in g.items() if v > 0}
        if not pos:
            continue
        ideal = sorted(pos, key=pos.__getitem__, reverse=True)
        idcg = _dcg(ideal, pos, k)
        vals.append(_dcg(r, pos, k) / idcg)
    return _mean(vals)


def ndcg_binary_at_k(
    ranked: Sequence[Sequence[int]], relevant: Sequence[Set[int]], k: int
) -> float:
    return ndcg_at_k(ranked, [{i: 1.0 for i in rel} for rel in relevant], k)


def mrr_at_k(ranked: Sequence[Sequence[int]], relevant: Sequence[Set[int]], k: int) -> float:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    vals = []
    for r, rel in zip(ranked, relevant, strict=True):
        if not rel:
            continue
        rr = 0.0
        for p, i in enumerate(r[:k]):
            if i in rel:
                rr = 1.0 / (p + 1)
                break
        vals.append(rr)
    return _mean(vals)


def map_at_k(ranked: Sequence[Sequence[int]], relevant: Sequence[Set[int]], k: int) -> float:
    """AP@K per user = mean of precision@hit-positions, normalized by min(|rel|, k)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    vals = []
    for r, rel in zip(ranked, relevant, strict=True):
        if not rel:
            continue
        hits, ap = 0, 0.0
        for p, i in enumerate(r[:k]):
            if i in rel:
                hits += 1
                ap += hits / (p + 1)
        vals.append(ap / min(len(rel), k))
    return _mean(vals)
