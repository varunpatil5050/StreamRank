"""Split + label tests. The headline case (spec P0 acceptance): the leakage
assertion FIRES on a random split and passes on a chronological one."""

import numpy as np
import polars as pl
import pytest

from streamrank.data.split import (
    LeakageError,
    add_labels,
    apply_qw,
    assert_no_temporal_leakage,
    assign_deciles,
    chronological_split,
    fit_duration_deciles,
    fit_qw_cdfs,
)


def make_df(n: int = 3_000, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame(
        {
            "user_id": rng.integers(0, 50, n),
            "item_id": rng.integers(0, 200, n),
            "play_duration": rng.uniform(0, 60, n),
            "video_duration": rng.uniform(5, 60, n),
            "ts": np.sort(rng.integers(1_600_000_000, 1_605_000_000, n)),
            "watch_ratio": rng.exponential(0.8, n),
        }
    )


def test_chronological_split_passes_assertion():
    train, val, test, bounds = chronological_split(make_df(), 0.8, 0.1)
    assert_no_temporal_leakage(train, val, test)
    total = train.height + val.height + test.height
    assert total == 3_000
    assert 0.75 < train.height / total < 0.85
    assert bounds["train_end_ts"] <= bounds["val_end_ts"]


def test_random_split_fires_leakage_error():
    df = make_df()
    rng = np.random.default_rng(1)
    idx = rng.permutation(df.height)
    train = df[idx[:2400].tolist()]
    val = df[idx[2400:2700].tolist()]
    test = df[idx[2700:].tolist()]
    with pytest.raises(LeakageError):
        assert_no_temporal_leakage(train, val, test)


def test_empty_split_fires():
    df = make_df()
    with pytest.raises(LeakageError):
        assert_no_temporal_leakage(df, df.head(0), df)


def test_pinned_boundaries_respected():
    df = make_df()
    _, _, _, b = chronological_split(df, 0.8, 0.1)
    train2, val2, test2, b2 = chronological_split(df, 0.5, 0.2, boundaries=b)
    assert b2 == b  # pinned boundaries override fractions
    assert_no_temporal_leakage(train2, val2, test2)


def test_labels_engaged_and_clip():
    df = add_labels(make_df(), tau=1.0, clip=3.0)
    assert df.filter(pl.col("engaged"))["watch_ratio"].min() >= 1.0
    assert df["w_clip"].max() <= 3.0
    assert df["w_clip"].min() >= 0.0


def _label_pipeline(df):
    df = add_labels(df, 1.0, 3.0)
    train, val, test, _ = chronological_split(df, 0.8, 0.1)
    deciles, edges = fit_duration_deciles(train)
    train = assign_deciles(train, deciles, edges)
    test = assign_deciles(test, deciles, edges)
    cdfs = fit_qw_cdfs(train)
    return apply_qw(train, cdfs), apply_qw(test, cdfs)


def test_qw_in_unit_interval_and_monotone_within_decile():
    train, test = _label_pipeline(make_df())
    for part in (train, test):
        assert part["q_w"].min() >= 0.0
        assert part["q_w"].max() <= 1.0
    # within one decile, higher w_clip => q_w at least as high
    one = train.filter(pl.col("dur_decile") == 3).sort("w_clip")
    q = one["q_w"].to_numpy()
    assert (np.diff(q) >= -1e-12).all()


def test_qw_covers_items_unseen_in_train():
    # items only in test still get a decile (fallback via own duration) and a q_w
    _, test = _label_pipeline(make_df())
    assert test["dur_decile"].null_count() == 0
    assert test["q_w"].null_count() == 0
