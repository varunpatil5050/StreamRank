"""Shared non-sequential featurizer for the LightGBM baseline (plan §5.3).

Fairness rule: LightGBM gets the *same information* SeqRank's head sees, minus the sequence
encoder — i.e. item/user/context features but no ordered history. That isolates exactly what
the transformer's sequence modeling buys (ablation K1 tests it the other direction). Every
feature here also appears in `config/features.yaml` with a leakage note.

Leakage discipline: user aggregates (eng_rate_u, mean_w_u, n_train) are computed on TRAIN
only; item aggregates likewise. Recency features use the impression ts vs the item's
first_seen — strictly-past, no peeking.
"""

import numpy as np
import polars as pl

SECONDS_PER_DAY = 86_400.0

FEATURE_COLS = [
    "log_pop", "eng_rate_i", "mean_w_i", "log_age_days",  # item
    "eng_rate_u", "mean_w_u", "log_n_train",              # user
    "cat_affinity", "hour_sin", "hour_cos", "dur_decile", "cat_id",  # context/content
]
CATEGORICAL = ["dur_decile", "cat_id"]


def featurize(
    imps: pl.DataFrame,
    item_table: pl.DataFrame,
    user_table: pl.DataFrame,
    aff: np.ndarray,
) -> pl.DataFrame:
    """imps needs columns: user_id, item_id, ts. Returns imps + FEATURE_COLS."""
    df = imps.join(
        item_table.select("item_id", "cat_id", "dur_decile", "log_pop",
                           "eng_rate_i", "mean_w_i", "first_seen_ts"),
        on="item_id", how="left",
    ).join(
        user_table.select("user_id", "eng_rate_u", "mean_w_u", "n_train"),
        on="user_id", how="left",
    )
    # cold item/user fills (unseen in train)
    df = df.with_columns(
        pl.col("cat_id").fill_null(0), pl.col("dur_decile").fill_null(0),
        pl.col("log_pop").fill_null(0.0), pl.col("eng_rate_i").fill_null(0.0),
        pl.col("mean_w_i").fill_null(0.0),
        pl.col("first_seen_ts").fill_null(pl.col("ts")),
        pl.col("eng_rate_u").fill_null(0.0), pl.col("mean_w_u").fill_null(0.0),
        pl.col("n_train").fill_null(0),
    )
    hour = (pl.col("ts") % 86400) / 3600.0
    df = df.with_columns(
        ((pl.col("ts") - pl.col("first_seen_ts")).clip(lower_bound=0) / SECONDS_PER_DAY)
        .log1p().alias("log_age_days"),
        pl.col("n_train").add(1).log().alias("log_n_train"),
        (hour * (2 * np.pi / 24)).sin().alias("hour_sin"),
        (hour * (2 * np.pi / 24)).cos().alias("hour_cos"),
    )
    cat_aff = aff[df["user_id"].to_numpy(), df["cat_id"].to_numpy()]
    df = df.with_columns(pl.Series("cat_affinity", cat_aff))
    return df


def to_matrix(df: pl.DataFrame) -> np.ndarray:
    return df.select(FEATURE_COLS).to_numpy().astype(np.float32)
