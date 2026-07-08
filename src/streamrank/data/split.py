"""Chronological split + leakage assertion + label engineering (plan §3.2–§3.3).

Split is by GLOBAL TIME BOUNDARIES (never per-user row percent, never random —
MASTER_SPEC rule 2). Labels:
- engaged      := watch_ratio >= tau                       (tau from config, EDA-justified)
- w_clip       := clip(watch_ratio, 0, clip)
- dur_decile   := item's duration decile (edges fit on TRAIN item durations only)
- q_w          := empirical CDF of w_clip WITHIN the item's duration decile, CDF fit on
                  TRAIN rows only (duration-debiased watch quantile, D2Q-style — plan §3.3)
"""

import argparse
import json
import sys

import numpy as np
import polars as pl

from streamrank.config import load_config, processed_dir


class LeakageError(RuntimeError):
    pass


def assert_no_temporal_leakage(train: pl.DataFrame, val: pl.DataFrame, test: pl.DataFrame) -> None:
    if train.is_empty() or val.is_empty() or test.is_empty():
        raise LeakageError("Degenerate split: one or more splits is empty.")
    t_max, v_min = train["ts"].max(), val["ts"].min()
    v_max, s_min = val["ts"].max(), test["ts"].min()
    if not (t_max <= v_min and v_max <= s_min):
        raise LeakageError(
            f"Temporal leakage: train_max={t_max}, val_min={v_min}, "
            f"val_max={v_max}, test_min={s_min}"
        )


def chronological_split(
    df: pl.DataFrame,
    train_frac: float,
    val_frac: float,
    boundaries: dict | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    df = df.sort("ts")
    if boundaries:
        t_end, v_end = int(boundaries["train_end_ts"]), int(boundaries["val_end_ts"])
    else:
        n = df.height
        t_end = int(df["ts"][max(int(n * train_frac) - 1, 0)])
        v_end = int(df["ts"][max(int(n * (train_frac + val_frac)) - 1, 0)])
    train = df.filter(pl.col("ts") <= t_end)
    val = df.filter((pl.col("ts") > t_end) & (pl.col("ts") <= v_end))
    test = df.filter(pl.col("ts") > v_end)
    return train, val, test, {"train_end_ts": t_end, "val_end_ts": v_end}


def fit_duration_deciles(
    train: pl.DataFrame, n_deciles: int = 10
) -> tuple[pl.DataFrame, np.ndarray]:
    """Decile edges over UNIQUE train items (rows would let popular items skew edges)."""
    item_dur = train.group_by("item_id").agg(pl.col("video_duration").median().alias("dur"))
    durs = item_dur["dur"].to_numpy()
    edges = np.quantile(durs, np.linspace(0, 1, n_deciles + 1)[1:-1])
    item_dur = item_dur.with_columns(
        pl.Series("dur_decile", np.digitize(item_dur["dur"].to_numpy(), edges)).cast(pl.Int8)
    )
    return item_dur.select("item_id", "dur_decile"), edges


def assign_deciles(df: pl.DataFrame, item_deciles: pl.DataFrame, edges: np.ndarray) -> pl.DataFrame:
    """Items unseen in train get a decile from their own duration via the train-fit edges."""
    out = df.join(item_deciles, on="item_id", how="left")
    missing = out["dur_decile"].is_null()
    if missing.any():
        fallback = np.digitize(out["video_duration"].to_numpy(), edges).astype(np.int8)
        out = out.with_columns(
            pl.when(pl.col("dur_decile").is_null())
            .then(pl.Series(fallback))
            .otherwise(pl.col("dur_decile"))
            .cast(pl.Int8)
            .alias("dur_decile")
        )
    return out


def fit_qw_cdfs(train: pl.DataFrame) -> dict[int, np.ndarray]:
    """Per-decile sorted arrays of train w_clip — the empirical CDFs."""
    cdfs: dict[int, np.ndarray] = {}
    for (dec,), grp in train.group_by("dur_decile"):
        cdfs[int(dec)] = np.sort(grp["w_clip"].to_numpy())
    cdfs[-1] = np.sort(train["w_clip"].to_numpy())  # global fallback for empty deciles
    return cdfs


def apply_qw(df: pl.DataFrame, cdfs: dict[int, np.ndarray]) -> pl.DataFrame:
    dec = df["dur_decile"].to_numpy()
    w = df["w_clip"].to_numpy()
    q = np.empty(len(w), dtype=np.float64)
    for d in np.unique(dec):
        arr = cdfs.get(int(d))
        if arr is None or arr.size == 0:
            arr = cdfs[-1]
        m = dec == d
        q[m] = np.searchsorted(arr, w[m], side="right") / arr.size
    return df.with_columns(pl.Series("q_w", q))


def add_labels(df: pl.DataFrame, tau: float, clip: float) -> pl.DataFrame:
    return df.with_columns(
        (pl.col("watch_ratio") >= tau).alias("engaged"),
        pl.col("watch_ratio").clip(0.0, clip).alias("w_clip"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/data.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = processed_dir(cfg)

    df = pl.read_parquet(out / "interactions.parquet")
    scfg, lcfg = cfg["split"], cfg["labels"]

    train, val, test, bounds = chronological_split(
        df, scfg["train_frac"], scfg["val_frac"], scfg.get("boundaries")
    )
    assert_no_temporal_leakage(train, val, test)  # fails loudly, by design

    train = add_labels(train, lcfg["tau"], lcfg["watch_ratio_clip"])
    val = add_labels(val, lcfg["tau"], lcfg["watch_ratio_clip"])
    test = add_labels(test, lcfg["tau"], lcfg["watch_ratio_clip"])

    item_deciles, edges = fit_duration_deciles(train, lcfg["duration_deciles"])
    train = assign_deciles(train, item_deciles, edges)
    val = assign_deciles(val, item_deciles, edges)
    test = assign_deciles(test, item_deciles, edges)

    cdfs = fit_qw_cdfs(train)  # TRAIN-fit only; applied everywhere (no leakage)
    train, val, test = apply_qw(train, cdfs), apply_qw(val, cdfs), apply_qw(test, cdfs)

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.write_parquet(out / f"{name}.parquet")

    summary = {
        "boundaries": bounds,
        "rows": {"train": train.height, "val": val.height, "test": test.height},
        "users": {n: p["user_id"].n_unique() for n, p in
                  [("train", train), ("val", val), ("test", test)]},
        "items": {n: p["item_id"].n_unique() for n, p in
                  [("train", train), ("val", val), ("test", test)]},
        "engaged_rate_train": float(train["engaged"].mean()),
        "tau": lcfg["tau"],
    }
    (out / "split_boundaries.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Split OK — pin `boundaries` in config/data.yaml to freeze it.", file=sys.stderr)


if __name__ == "__main__":
    main()
