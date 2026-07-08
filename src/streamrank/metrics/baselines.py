"""Baseline rankers (MASTER_SPEC rule 1: no number ships without a comparator).

All baselines produce a global item ordering; per-user rankings are that ordering with
the user's train-window items removed (standard offline protocol: we don't re-recommend
what the user already consumed in training data — documented choice, revisit for shorts
re-watch behavior in the writeup).
"""

import numpy as np
import polars as pl


def popularity_ranking(train: pl.DataFrame) -> np.ndarray:
    """Items by train interaction count, descending. Ties broken by item_id for determinism."""
    counts = (
        train.group_by("item_id")
        .len()
        .sort(["len", "item_id"], descending=[True, False])
    )
    return counts["item_id"].to_numpy()


def recency_ranking(train: pl.DataFrame) -> np.ndarray:
    """Items by most recent train interaction, descending ("most-recent" baseline)."""
    latest = (
        train.group_by("item_id")
        .agg(pl.col("ts").max().alias("last_ts"))
        .sort(["last_ts", "item_id"], descending=[True, False])
    )
    return latest["item_id"].to_numpy()


def random_ranking(item_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return rng.permutation(item_ids)


def exclude_seen(global_ranking: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Global ordering minus the user's seen items, order-preserving."""
    if seen.size == 0:
        return global_ranking
    return global_ranking[~np.isin(global_ranking, seen)]
