"""Build retrieval training features from the split parquet (plan §4.1).

Outputs (data/processed/retrieval/):
- item_features.parquet: item_id, cat_id (0 = unknown), dur_decile (train-fit edges),
  train_count (interactions), engaged_count — covers ALL items seen anywhere.
- sequences.npz: per-user ENGAGED item sequences as flat arrays + offsets, two views:
  train-window only (training + val eval) and train+val (test eval — val is legitimately
  in the past relative to test).
- examples.npz: one training example per engaged train interaction with >= 1 prior
  engaged item: (user, pos_item, hist_start, hist_end, hour). hist_* index the train
  flat array; history is capped to the last `max_history` events at load time.
"""

import argparse
import json

import numpy as np
import polars as pl

from streamrank.config import load_config, processed_dir
from streamrank.data.split import fit_duration_deciles


def parse_primary_category(feat: str | None) -> int:
    """KuaiRec `feat` is a stringified list like "[8, 9]"; primary = first entry.
    Unknown/unparseable -> -1 (mapped to cat_id 0 downstream)."""
    if not feat:
        return -1
    s = feat.strip().lstrip("[").rstrip("]").strip()
    if not s:
        return -1
    head = s.split(",")[0].strip()
    return int(head) if head.lstrip("-").isdigit() else -1


def build_item_features(
    train: pl.DataFrame, everything: pl.DataFrame, cats: pl.DataFrame, n_deciles: int
) -> pl.DataFrame:
    item_deciles, edges = fit_duration_deciles(train, n_deciles)
    all_items = everything.group_by("item_id").agg(
        pl.col("video_duration").median().alias("dur")
    )
    all_items = all_items.join(item_deciles, on="item_id", how="left")
    fallback = np.digitize(all_items["dur"].to_numpy(), edges).astype(np.int8)
    all_items = all_items.with_columns(
        pl.when(pl.col("dur_decile").is_null())
        .then(pl.Series(fallback))
        .otherwise(pl.col("dur_decile"))
        .cast(pl.Int8)
        .alias("dur_decile")
    )
    cats = cats.rename({"video_id": "item_id"}).with_columns(
        (
            pl.col("feat")
            .cast(pl.Utf8)
            .map_elements(parse_primary_category, return_dtype=pl.Int64)
            + 1
        ).alias("cat_id")  # shift: unknown(-1) -> 0
    )
    counts = train.group_by("item_id").agg(
        pl.len().alias("train_count"),
        pl.col("engaged").sum().alias("engaged_count"),
    )
    out = (
        all_items.join(cats.select("item_id", "cat_id"), on="item_id", how="left")
        .join(counts, on="item_id", how="left")
        .with_columns(
            pl.col("cat_id").fill_null(0),
            pl.col("train_count").fill_null(0),
            pl.col("engaged_count").fill_null(0),
        )
        .select("item_id", "cat_id", "dur_decile", "train_count", "engaged_count")
        .sort("item_id")
    )
    return out


def build_sequences(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Engaged-only, time-sorted flat arrays: (users, offsets, flat_items, flat_ts).
    User u's sequence = flat[offsets[k]:offsets[k+1]] where users[k] == u."""
    eng = df.filter(pl.col("engaged")).sort(["user_id", "ts"])
    users = eng["user_id"].to_numpy()
    items = eng["item_id"].to_numpy().astype(np.int32)
    ts = eng["ts"].to_numpy().astype(np.int64)
    uniq, starts = np.unique(users, return_index=True)
    offsets = np.append(starts, len(users))
    return uniq.astype(np.int32), offsets.astype(np.int64), items, ts


def build_examples(
    uniq: np.ndarray, offsets: np.ndarray, flat_items: np.ndarray, flat_ts: np.ndarray
) -> dict[str, np.ndarray]:
    """One example per engaged event with >= 1 prior engaged event (history prefix)."""
    ex_user, ex_pos, ex_start, ex_end, ex_hour = [], [], [], [], []
    for k, u in enumerate(uniq):
        s, e = offsets[k], offsets[k + 1]
        n = e - s
        if n < 2:
            continue
        idx = np.arange(s + 1, e)
        ex_user.append(np.full(n - 1, u, dtype=np.int32))
        ex_pos.append(flat_items[idx])
        ex_start.append(np.full(n - 1, s, dtype=np.int64))
        ex_end.append(idx)
        ex_hour.append(((flat_ts[idx] % 86400) // 3600).astype(np.int8))
    return {
        "user": np.concatenate(ex_user),
        "pos": np.concatenate(ex_pos),
        "hist_start": np.concatenate(ex_start),
        "hist_end": np.concatenate(ex_end).astype(np.int64),
        "hour": np.concatenate(ex_hour),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/data.yaml")
    ap.add_argument("--retrieval-config", default="config/retrieval.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    proc = processed_dir(cfg)
    out = proc / "retrieval"
    out.mkdir(parents=True, exist_ok=True)

    train = pl.read_parquet(proc / "train.parquet")
    val = pl.read_parquet(proc / "val.parquet")
    test = pl.read_parquet(proc / "test.parquet")
    cats = pl.read_parquet(proc / "item_categories.parquet")

    items = build_item_features(
        train, pl.concat([train, val, test]), cats, cfg["labels"]["duration_deciles"]
    )
    items.write_parquet(out / "item_features.parquet")

    tr_u, tr_off, tr_items, tr_ts = build_sequences(train)
    tv_u, tv_off, tv_items, tv_ts = build_sequences(pl.concat([train, val]))
    ex = build_examples(tr_u, tr_off, tr_items, tr_ts)

    np.savez_compressed(
        out / "sequences.npz",
        train_users=tr_u, train_offsets=tr_off, train_items=tr_items, train_ts=tr_ts,
        trainval_users=tv_u, trainval_offsets=tv_off, trainval_items=tv_items, trainval_ts=tv_ts,
    )
    np.savez_compressed(out / "examples.npz", **ex)

    n_items_space = int(items["item_id"].max()) + 1
    n_cats = int(items["cat_id"].max()) + 1
    meta = {
        "n_examples": int(len(ex["pos"])),
        "n_train_seq_users": int(len(tr_u)),
        "n_items_space": n_items_space,   # dense id space size for embedding tables
        "n_cats": n_cats,
        "n_items_with_rows": items.height,
        "id_space_dense": bool(items.height / n_items_space > 0.8),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    assert meta["id_space_dense"], "Item id space unexpectedly sparse — add a remap step."


if __name__ == "__main__":
    main()
