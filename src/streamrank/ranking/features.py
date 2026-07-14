"""Ranking features (plan §5). Unlike retrieval (engaged-only), the ranker consumes ALL
impressions: KuaiRec logs true exposure, so engaged=0 rows are real negative impressions —
no negative sampling, no sampling bias to correct at this layer.

Outputs (data/processed/ranking/):
- sequences.npz — per-user flat arrays over all interactions, three views:
  train (training examples), trainval (funnel eval / serving state), full (oracle eval;
  history is always STRICTLY before the impression ts, enforced by searchsorted side).
  Each view: users, offsets, items i32, wb i8 (watch bucket), ts i64.
- examples.npz — one training example per train impression with >=1 prior event:
  (user, item, hist_start, hist_end, ts, engaged, qw_bucket).
- item_table.parquet — cat_id, dur_decile, counts, eng_rate, first_seen_ts, log_pop.
- user_table.parquet — n_train, eng_rate_u, mean_w_u (LightGBM parity features).
- cat_affinity.npy — row-normalized (user x category) train histogram.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from streamrank.config import load_config, processed_dir


def w_bucket(w_clip: np.ndarray, edges: list[float]) -> np.ndarray:
    return np.digitize(w_clip, np.asarray(edges)).astype(np.int8)


def dt_bucket(dt_seconds: np.ndarray, edges: list[float]) -> np.ndarray:
    return np.digitize(np.maximum(dt_seconds, 0), np.asarray(edges)).astype(np.int8)


def build_flat(df: pl.DataFrame, w_edges: list[float]):
    df = df.sort(["user_id", "ts"])
    users = df["user_id"].to_numpy()
    uniq, starts = np.unique(users, return_index=True)
    offsets = np.append(starts, len(users)).astype(np.int64)
    return {
        "users": uniq.astype(np.int32),
        "offsets": offsets,
        "items": df["item_id"].to_numpy().astype(np.int32),
        "wb": w_bucket(df["w_clip"].to_numpy(), w_edges),
        "ts": df["ts"].to_numpy().astype(np.int64),
    }


def build_examples(flat: dict, df_sorted: pl.DataFrame, qw_buckets: int):
    """Example k = flat row k with >=1 prior event for its user. df_sorted must be the
    exact frame build_flat consumed (same order) so labels align by row index."""
    n = len(flat["items"])
    starts_per_row = np.empty(n, dtype=np.int64)
    for k in range(len(flat["users"])):
        starts_per_row[flat["offsets"][k] : flat["offsets"][k + 1]] = flat["offsets"][k]
    keep = np.arange(n) > starts_per_row  # has at least one prior event
    idx = np.nonzero(keep)[0]
    qw = df_sorted["q_w"].to_numpy()
    return {
        "user": df_sorted["user_id"].to_numpy().astype(np.int32)[idx],
        "item": flat["items"][idx],
        "hist_start": starts_per_row[idx],
        "hist_end": idx.astype(np.int64),
        "ts": flat["ts"][idx],
        "engaged": df_sorted["engaged"].to_numpy().astype(np.int8)[idx],
        "qw_bucket": np.minimum((qw * qw_buckets).astype(np.int8), qw_buckets - 1)[idx],
    }


def build_tables(train: pl.DataFrame, everything: pl.DataFrame, retrieval_items: pl.DataFrame):
    item = (
        train.group_by("item_id")
        .agg(
            pl.len().alias("train_count"),
            pl.col("engaged").mean().alias("eng_rate_i"),
            pl.col("w_clip").mean().alias("mean_w_i"),
        )
    )
    first_seen = everything.group_by("item_id").agg(pl.col("ts").min().alias("first_seen_ts"))
    item_table = (
        retrieval_items.select("item_id", "cat_id", "dur_decile")
        .join(item, on="item_id", how="left")
        .join(first_seen, on="item_id", how="left")
        .with_columns(
            pl.col("train_count").fill_null(0),
            pl.col("eng_rate_i").fill_null(0.0),
            pl.col("mean_w_i").fill_null(0.0),
            (pl.col("train_count").fill_null(0) + 1).log().alias("log_pop"),
        )
        .sort("item_id")
    )
    user_table = (
        train.group_by("user_id")
        .agg(
            pl.len().alias("n_train"),
            pl.col("engaged").mean().alias("eng_rate_u"),
            pl.col("w_clip").mean().alias("mean_w_u"),
        )
        .sort("user_id")
    )
    return item_table, user_table


def build_affinity(train: pl.DataFrame, item_table: pl.DataFrame, n_users: int, n_cats: int):
    j = train.select("user_id", "item_id").join(
        item_table.select("item_id", "cat_id"), on="item_id"
    )
    aff = np.zeros((n_users, n_cats), dtype=np.float32)
    counts = j.group_by(["user_id", "cat_id"]).len()
    aff[counts["user_id"].to_numpy(), counts["cat_id"].to_numpy()] = counts["len"].to_numpy()
    row = aff.sum(axis=1, keepdims=True)
    np.divide(aff, row, out=aff, where=row > 0)
    return aff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/ranking.yaml")
    ap.add_argument("--data-config", default="config/data.yaml")
    args = ap.parse_args()
    rcfg = load_config(args.config)
    dcfg = load_config(args.data_config)
    proc = processed_dir(dcfg)
    out = Path(rcfg["paths"]["features_dir"])
    out.mkdir(parents=True, exist_ok=True)

    train = pl.read_parquet(proc / "train.parquet")
    val = pl.read_parquet(proc / "val.parquet")
    test = pl.read_parquet(proc / "test.parquet")
    retrieval_items = pl.read_parquet(proc / "retrieval" / "item_features.parquet")
    w_edges = rcfg["buckets"]["w_edges"]

    views = {}
    for name, df in [
        ("train", train),
        ("trainval", pl.concat([train, val])),
        ("full", pl.concat([train, val, test])),
    ]:
        flat = build_flat(df, w_edges)
        for k, v in flat.items():
            views[f"{name}_{k}"] = v

    train_sorted = train.sort(["user_id", "ts"])
    train_flat = {k.removeprefix("train_"): views[k]
                  for k in ["train_users", "train_offsets", "train_items", "train_wb", "train_ts"]}
    ex = build_examples(train_flat, train_sorted, rcfg["model"]["qw_buckets"])

    # trainval examples for scheduled/drift-triggered retrains (Phase 7): same construction
    # over the fresher window; q_w labels remain TRAIN-fit CDFs (no refit — label semantics
    # stay comparable between incumbent and challenger)
    tv_sorted = pl.concat([train, val]).sort(["user_id", "ts"])
    tv_flat = {k.removeprefix("trainval_"): views[k]
               for k in ["trainval_users", "trainval_offsets", "trainval_items",
                         "trainval_wb", "trainval_ts"]}
    ex_tv = build_examples(tv_flat, tv_sorted, rcfg["model"]["qw_buckets"])

    item_table, user_table = build_tables(
        train, pl.concat([train, val, test]), retrieval_items
    )
    n_users = int(pl.concat([train, val, test])["user_id"].max()) + 1
    n_cats = int(item_table["cat_id"].max()) + 1
    aff = build_affinity(train, item_table, n_users, n_cats)

    np.savez_compressed(out / "sequences.npz", **views)
    np.savez_compressed(out / "examples.npz", **ex)
    np.savez_compressed(out / "examples_trainval.npz", **ex_tv)
    item_table.write_parquet(out / "item_table.parquet")
    user_table.write_parquet(out / "user_table.parquet")
    np.save(out / "cat_affinity.npy", aff)

    meta = {
        "n_examples": int(len(ex["item"])),
        "n_examples_trainval": int(len(ex_tv["item"])),
        "pos_rate": float(ex["engaged"].mean()),
        "n_items_space": int(item_table["item_id"].max()) + 1,
        "n_users_space": n_users,
        "n_cats": n_cats,
        "w_edges": w_edges,
        "dt_edges": rcfg["buckets"]["dt_edges"],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
