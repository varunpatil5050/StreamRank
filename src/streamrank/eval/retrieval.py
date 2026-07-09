"""Phase 1 retrieval benchmark (plan §10.2) -> artifacts/retrieval_benchmark.md.

Protocol v1 (test-window; documented once, identical for every row):
- Eligible users: >= min_train_interactions in train AND >= 1 engaged test item AND
  present in the train+val engaged-sequence store (models need history).
- History / exclusion window: train ∪ val (both chronologically precede test).
- Candidates: train-window items minus the user's seen items.
- Relevant: engaged (watch_ratio >= tau) test items.
- Stratified Recall@500 by train interaction count: head = top 10% of items,
  torso = next 40%, tail = bottom 50% (exposure-bias lens, plan §3.4).
- Latency column: per-query exact scoring wall time over the candidate set (the
  serving-relevant flat cost; the ANN study covers approximate variants).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from streamrank.config import load_config, processed_dir
from streamrank.metrics import mrr_at_k, ndcg_binary_at_k, recall_at_k
from streamrank.metrics.baselines import (
    exclude_seen,
    popularity_ranking,
    random_ranking,
    recency_ranking,
    windowed_popularity_ranking,
)
from streamrank.retrieval.model import TwoTower
from streamrank.retrieval.train import (
    device,
    encode_users_from_sequences,
    item_feature_tensors,
    load_features,
)


def strata_from_counts(items: pl.DataFrame) -> dict[str, set[int]]:
    ranked = items.sort("train_count", descending=True)
    ids = ranked["item_id"].to_list()
    n = len(ids)
    return {
        "head": set(ids[: n // 10]),
        "torso": set(ids[n // 10 : n // 2]),
        "tail": set(ids[n // 2 :]),
    }


def stratified_recall(ranked, relevant, strata, k) -> dict[str, float]:
    out = {}
    for name, sset in strata.items():
        r, rel = [], []
        for rk, rl in zip(ranked, relevant, strict=True):
            sub = rl & sset
            if sub:
                r.append(rk)
                rel.append(sub)
        out[name] = recall_at_k(r, rel, k) if rel else float("nan")
    return out


def model_rankings(run_dir: Path, users, seqs, items, k_max, dev):
    meta = json.loads((run_dir / "meta.json").read_text())
    n_items = meta["n_items"]
    model = TwoTower(
        n_items=n_items,
        n_cats=int(items["cat_id"].max()) + 1,
        d=meta["d"],
    ).to(dev)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=dev))
    model.eval()
    cat, dec = item_feature_tensors(items, n_items, dev)
    u_emb = encode_users_from_sequences(
        model, seqs["trainval_users"], seqs["trainval_offsets"],
        seqs["trainval_items"], seqs["trainval_ts"],
        users, 50, dev,
    )
    from streamrank.retrieval.train import encode_all_items

    i_emb = encode_all_items(model, n_items, cat, dec, dev)
    return u_emb.cpu().numpy(), i_emb.cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--k", nargs="+", type=int, default=[100, 500])
    ap.add_argument("--runs", nargs="*", default=None,
                    help="model run dirs (default: all under models/retrieval)")
    ap.add_argument("--out", default="artifacts/retrieval_benchmark.md")
    args = ap.parse_args()

    dcfg = load_config("config/data.yaml")
    rcfg = load_config("config/retrieval.yaml")
    proc = processed_dir(dcfg)
    fdir = Path(rcfg["paths"]["features_dir"])
    seqs, _, items, _ = load_features(fdir)
    dev = device()

    train = pl.read_parquet(proc / "train.parquet")
    val = pl.read_parquet(proc / "val.parquet")
    test = pl.read_parquet(proc / f"{args.split}.parquet")
    hist_df = pl.concat([train, val])

    counts = train.group_by("user_id").len()
    ok = set(counts.filter(pl.col("len") >= dcfg["split"]["min_train_interactions"])
             ["user_id"].to_list())
    seq_users = set(int(u) for u in seqs["trainval_users"])
    relevant_map = {
        int(u): set(map(int, its))
        for u, its in test.filter(pl.col("engaged"))
        .group_by("user_id").agg(pl.col("item_id").unique()).iter_rows()
        if int(u) in ok and int(u) in seq_users
    }
    users = np.array(sorted(relevant_map))
    seen_map = {
        int(u): np.asarray(its, dtype=np.int64)
        for u, its in hist_df.filter(pl.col("user_id").is_in(users.tolist()))
        .group_by("user_id").agg(pl.col("item_id").unique()).iter_rows()
    }
    seen = [seen_map.get(int(u), np.empty(0, dtype=np.int64)) for u in users]
    relevant = [relevant_map[int(u)] for u in users]
    cand = np.sort(train["item_id"].unique().to_numpy().astype(np.int64))
    k_max = max(args.k)
    strata = strata_from_counts(items.filter(pl.col("item_id").is_in(cand.tolist())))

    rows = []

    def add_row(name: str, ranked: list[np.ndarray], per_query_ms: float | None = None):
        row = {"model": name}
        for k in args.k:
            row[f"Recall@{k}"] = recall_at_k(ranked, relevant, k)
        row["NDCG@100"] = ndcg_binary_at_k(ranked, relevant, 100)
        row["MRR@100"] = mrr_at_k(ranked, relevant, 100)
        for s, v in stratified_recall(ranked, relevant, strata, 500).items():
            row[f"R@500 {s}"] = v
        row["ms/query"] = per_query_ms if per_query_ms is not None else float("nan")
        rows.append(row)
        print(f"done: {name}")

    rng = np.random.default_rng(dcfg["seed"])
    baselines = {
        "random": None,
        "popularity (all-time)": popularity_ranking(train),
        "popularity (7d window)": windowed_popularity_ranking(train, 7),
        "most-recent": recency_ranking(train),
    }
    for name, ranking in baselines.items():
        ranked = [
            exclude_seen(random_ranking(cand, rng) if ranking is None else ranking, s)[:k_max]
            for s in seen
        ]
        add_row(name, ranked)

    run_dirs = ([Path(r) for r in args.runs] if args.runs
                else sorted(Path(rcfg["paths"]["models_dir"]).glob("*")))
    cand_pos = {int(c): j for j, c in enumerate(cand)}
    for run_dir in run_dirs:
        if not (run_dir / "model.pt").exists():
            continue
        u_emb, i_emb = model_rankings(run_dir, users, seqs, items, k_max, dev)
        i_cand = i_emb[cand]
        ranked, lat = [], []
        for i in range(len(users)):
            t0 = time.perf_counter()
            scores = i_cand @ u_emb[i]
            lat.append((time.perf_counter() - t0) * 1000)
            idx = [cand_pos[x] for x in seen[i] if int(x) in cand_pos]
            if idx:
                scores[idx] = -np.inf
            top = cand[np.argpartition(-scores, k_max)[:k_max]]
            ranked.append(top[np.argsort(-scores[[cand_pos[t] for t in top]])])
        add_row(f"two-tower [{run_dir.name}]", ranked,
                per_query_ms=float(np.percentile(lat, 95)))

    cols = list(rows[0].keys())
    lines = [
        "# Phase 1 — retrieval benchmark",
        "",
        f"Eligible test users: **{len(users)}** · candidates: {len(cand)} train items minus "
        "user's train∪val items · relevant = engaged test items · history window: train∪val · "
        "chronological split (leakage-asserted). Strata by train count: head=top 10% of items, "
        "torso=next 40%, tail=bottom 50%. ms/query = exact scoring P95 (noisy per-query "
        "timing around a sub-ms numpy op; the ANN study is the authoritative latency artifact).",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
    ]
    for r in rows:
        lines.append("| " + " | ".join(
            r["model"] if c == "model" else f"{r[c]:.4f}" for c in cols) + " |")
    lines += ["", "_Reproduce: `make eval-retrieval`_"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
