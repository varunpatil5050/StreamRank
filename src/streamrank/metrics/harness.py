"""Phase 0 acceptance harness: run the metrics module over RANDOM predictions and the
two mandatory baselines (popularity, most-recent) on the test split, and emit the
baseline table. Proves the harness works before any model exists (MASTER_SPEC P0).

Protocol (documented, applied identically to every future model):
- Eligible users: >= `min_train_interactions` in train AND >= 1 engaged item in test.
- Relevant items: test-window items with engaged=1 (watch_ratio >= tau).
- Candidates: all train-window items, minus the user's own train-window items.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl

from streamrank.config import load_config, processed_dir
from streamrank.metrics import map_at_k, mrr_at_k, ndcg_binary_at_k, recall_at_k
from streamrank.metrics.baselines import (
    exclude_seen,
    popularity_ranking,
    random_ranking,
    recency_ranking,
)


def build_eval_sets(
    train: pl.DataFrame, test: pl.DataFrame, min_train: int
) -> tuple[list[int], dict[int, np.ndarray], dict[int, set[int]]]:
    train_counts = train.group_by("user_id").len()
    ok_users = set(train_counts.filter(pl.col("len") >= min_train)["user_id"].to_list())
    seen = {
        u: np.array(items, dtype=np.int64)
        for u, items in train.group_by("user_id")
        .agg(pl.col("item_id").unique())
        .iter_rows()
    }
    relevant: dict[int, set[int]] = {}
    for u, items in (
        test.filter(pl.col("engaged"))
        .group_by("user_id")
        .agg(pl.col("item_id").unique())
        .iter_rows()
    ):
        if u in ok_users:
            relevant[u] = set(items)
    users = sorted(relevant)
    return users, seen, relevant


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/data.yaml")
    ap.add_argument("--out", default="artifacts/phase0_baseline_table.md")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = processed_dir(cfg)

    train = pl.read_parquet(out_dir / "train.parquet")
    test = pl.read_parquet(out_dir / "test.parquet")
    users, seen, relevant = build_eval_sets(train, test, cfg["split"]["min_train_interactions"])

    all_items = train["item_id"].unique().to_numpy()
    rng = np.random.default_rng(cfg["seed"])
    globals_: dict[str, np.ndarray | None] = {
        "random": None,  # per-user permutation
        "most-recent": recency_ranking(train),
        "popularity": popularity_ranking(train),
    }

    ks = cfg["eval"]["k_values"]
    k_max = max(ks)
    rows = []
    for name, ranking in globals_.items():
        t0 = time.perf_counter()
        ranked, rel_list = [], []
        for u in users:
            base = random_ranking(all_items, rng) if ranking is None else ranking
            ranked.append(exclude_seen(base, seen.get(u, np.empty(0, dtype=np.int64)))[:k_max])
            rel_list.append(relevant[u])
        row = {"model": name}
        for k in ks:
            if k >= 100:
                row[f"Recall@{k}"] = recall_at_k(ranked, rel_list, k)
        row["NDCG@100"] = ndcg_binary_at_k(ranked, rel_list, 100)
        row["MRR@100"] = mrr_at_k(ranked, rel_list, 100)
        row["MAP@100"] = map_at_k(ranked, rel_list, 100)
        row["_wall_s"] = time.perf_counter() - t0
        rows.append(row)

    cols = [c for c in rows[0] if not c.startswith("_")]
    lines = [
        "# Phase 0 — baseline table (metrics harness proof)",
        "",
        f"Eligible test users: **{len(users)}** · candidates: {len(all_items)} train items "
        f"minus user's train items · relevant = engaged (watch_ratio ≥ {cfg['labels']['tau']}) "
        "in test window · chronological split (leakage-asserted).",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
    ]
    for r in rows:
        lines.append(
            "| " + " | ".join(
                r["model"] if c == "model" else f"{r[c]:.4f}" for c in cols
            ) + " |"
        )
    lines += [
        "",
        "Every future retrieval/ranking number reports against these rows (MASTER_SPEC rule 1).",
        "",
        "_Reproduce: `make data && make baseline-table`_",
    ]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
