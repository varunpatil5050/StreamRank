"""Phase 2 ranking benchmark (plan §5.4, §10.2) -> artifacts/ranking_benchmark.md.

Two candidate regimes (the K6 ablation — how much does retrieval bound ranking?):

- ORACLE candidates: rank each user's logged test impressions (real exposure set, known
  labels). Isolates ranking quality. Metrics: AUC, NDCG@10 (engaged gains),
  watch-weighted NDCG@10 (w_clip gains), MRR@10.
- FUNNEL candidates: retrieve top-500 (two-tower R1b) then rank. Measures the compounded
  retrieve->rank system; bounded by retrieval recall. Metrics: Recall@10, NDCG@10 vs the
  no-ranker retrieval-order baseline.

Models: no-personalization (popularity), LightGBM (mandatory baseline), SeqRank main,
+ ablation rows K1 (mean encoder), K3 (BCE-only). Rule 1: every model against baselines.
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import torch

from streamrank.config import load_config, processed_dir
from streamrank.metrics import mrr_at_k, ndcg_at_k, ndcg_binary_at_k, recall_at_k
from streamrank.ranking.model import SeqRank
from streamrank.ranking.tabular import featurize, to_matrix
from streamrank.ranking.train_seqrank import (
    ItemSide,
    auc,
    device,
    score_impressions,
)


def load_seqrank(run_dir: Path, cfg: dict, dev):
    meta = json.loads((run_dir / "meta.json").read_text())
    model = SeqRank(meta["n_items"], meta["n_cats"], cfg, mode=meta["encoder"]).to(dev)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=dev))
    model.eval()
    return model, meta


def eligible_oracle_users(test: pl.DataFrame, min_imps: int, cap: int, seed: int):
    g = test.group_by("user_id").agg(pl.len().alias("n"), pl.col("engaged").sum().alias("p"))
    ok = g.filter((pl.col("n") >= min_imps) & (pl.col("p") >= 1) & (pl.col("p") < pl.col("n")))
    users = ok["user_id"].to_numpy()
    sub = (
        test.filter(pl.col("user_id").is_in(users.tolist()))
        .sort(["user_id", "ts"], descending=[False, True])
        .group_by("user_id", maintain_order=True).head(cap)
    )
    return sub


def imps_dict(sub: pl.DataFrame) -> dict:
    return {
        "user": sub["user_id"].to_numpy().astype(np.int32),
        "item": sub["item_id"].to_numpy().astype(np.int32),
        "ts": sub["ts"].to_numpy().astype(np.int64),
        "engaged": sub["engaged"].to_numpy().astype(np.int8),
        "w_clip": sub["w_clip"].to_numpy().astype(np.float32),
    }


def per_user_metrics(sub: pl.DataFrame, scores: np.ndarray) -> dict:
    """AUC (pooled), NDCG@10 (engaged), watch-weighted NDCG@10 (w_clip), MRR@10."""
    df = sub.with_columns(pl.Series("score", scores))
    ranked, eng_gains, w_gains, rel = [], [], [], []
    for (_,), g in df.group_by(["user_id"]):
        srt = g.sort("score", descending=True)
        items = srt["item_id"].to_list()
        ranked.append(items)
        eng = srt["engaged"].to_list()
        w = srt["w_clip"].to_list()
        eng_gains.append({it: float(e) for it, e in zip(items, eng, strict=True) if e > 0})
        w_gains.append({it: float(wv) for it, wv in zip(items, w, strict=True) if wv > 0})
        rel.append({it for it, e in zip(items, eng, strict=True) if e > 0})
    return {
        "AUC": auc(scores, sub["engaged"].to_numpy().astype(np.int64)),
        "NDCG@10": ndcg_at_k(ranked, eng_gains, 10),
        "wNDCG@10": ndcg_at_k(ranked, w_gains, 10),
        "MRR@10": mrr_at_k(ranked, rel, 10),
    }


def score_lgbm(run_dir: Path, sub: pl.DataFrame, item_table, user_table, aff) -> np.ndarray:
    booster = lgb.Booster(model_file=str(run_dir / "model.txt"))
    feats = featurize(sub.select("user_id", "item_id", "ts"), item_table, user_table, aff)
    return booster.predict(to_matrix(feats))


def score_popularity(sub: pl.DataFrame, item_table) -> np.ndarray:
    m = item_table.select("item_id", "log_pop")
    return sub.join(m, on="item_id", how="left")["log_pop"].fill_null(0.0).to_numpy()


def oracle_section(cfg, dcfg, dev, models_dir, seqs, item_table, user_table, aff):
    proc = processed_dir(dcfg)
    test = pl.read_parquet(proc / "test.parquet")
    sub = eligible_oracle_users(test, cfg["eval"]["min_impressions"],
                                cfg["eval"]["cap_per_user"], cfg["seed"])
    n_users = sub["user_id"].n_unique()
    imps = imps_dict(sub)
    item_side = ItemSide(item_table, cfg_n_items(item_table), dev)

    rows = [{"model": "no-personalization (popularity)",
             **per_user_metrics(sub, score_popularity(sub, item_table))}]
    if (models_dir / "lgbm").exists():
        rows.append({"model": "LightGBM (baseline)",
                     **per_user_metrics(sub, score_lgbm(models_dir / "lgbm", sub,
                                                        item_table, user_table, aff))})
    labels = {"main": "SeqRank (transformer)", "k1_mean": "  K1: mean-pool encoder",
              "k3_bce_only": "  K3: BCE-only",
              "main_mixneg": "SeqRank + mixed negatives"}
    for run, label in labels.items():
        rd = models_dir / run
        if not (rd / "model.pt").exists():
            continue
        model, meta = load_seqrank(rd, cfg, dev)
        alpha, beta = meta.get("alpha_beta", [1.0, 0.0])
        el, ql = score_impressions(model, seqs, "full", imps, item_side, aff, cfg, dev)
        p = 1 / (1 + np.exp(-el))
        qw_mid = (np.arange(cfg["model"]["qw_buckets"]) + 0.5) / cfg["model"]["qw_buckets"]
        sm = np.exp(ql - ql.max(1, keepdims=True))
        ew = (sm / sm.sum(1, keepdims=True)) @ qw_mid
        rows.append({"model": label, **per_user_metrics(sub, alpha * p + beta * ew)})
    return rows, n_users


def cfg_n_items(item_table: pl.DataFrame) -> int:
    return int(item_table["item_id"].max()) + 1


def write_table(rows, n_users, out, min_imps):
    cols = ["model", "AUC", "NDCG@10", "wNDCG@10", "MRR@10"]
    lines = [
        "# Phase 2 — ranking benchmark (oracle candidates)",
        "",
        f"Rank each eligible test user's logged impressions (real exposure set). "
        f"Eligible users: **{n_users}** (>= {min_imps} impressions, >=1 engaged & >=1 not). "
        "NDCG@10 uses engaged gains; wNDCG@10 uses clipped watch-ratio gains (rewards the "
        "duration-debiased watch head); AUC pooled over all impressions. Baselines per rule 1.",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
    ]
    for r in rows:
        lines.append("| " + " | ".join(
            r["model"] if c == "model" else f"{r[c]:.4f}" for c in cols) + " |")
    lines += ["", "_Reproduce: `make eval-ranking`_"]
    Path(out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def funnel_candidates(dcfg, dev):
    """Per eligible test user: R1b top-500 (excluding train∪val seen) + engaged test items.
    Reuses the Phase 1 retrieval-benchmark protocol so the two artifacts agree."""
    from streamrank.retrieval.train import (
        encode_all_items,
        encode_users_from_sequences,
        item_feature_tensors,
    )
    from streamrank.retrieval.train import load_features as load_retr_features

    retr_cfg = load_config("config/retrieval.yaml")
    proc = processed_dir(dcfg)
    rfdir = Path(retr_cfg["paths"]["features_dir"])
    rseqs, _, ritems, rmeta = load_retr_features(rfdir)

    train = pl.read_parquet(proc / "train.parquet")
    val = pl.read_parquet(proc / "val.parquet")
    test = pl.read_parquet(proc / "test.parquet")
    counts = train.group_by("user_id").len()
    ok = set(counts.filter(pl.col("len") >= 5)["user_id"].to_list())
    seq_users = set(int(u) for u in rseqs["trainval_users"])
    relevant = {
        int(u): set(map(int, its))
        for u, its in test.filter(pl.col("engaged"))
        .group_by("user_id").agg(pl.col("item_id").unique()).iter_rows()
        if int(u) in ok and int(u) in seq_users
    }
    users = np.array(sorted(relevant))
    seen_map = {
        int(u): np.asarray(its, dtype=np.int64)
        for u, its in pl.concat([train, val]).filter(pl.col("user_id").is_in(users.tolist()))
        .group_by("user_id").agg(pl.col("item_id").unique()).iter_rows()
    }

    from streamrank.retrieval.model import TwoTower

    run_dir = Path(retr_cfg["paths"]["models_dir"]) / "serving"
    meta = json.loads((run_dir / "meta.json").read_text())
    model = TwoTower(n_items=meta["n_items"], n_cats=int(ritems["cat_id"].max()) + 1,
                     d=meta["d"]).to(dev)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=dev))
    model.eval()
    cat, dec = item_feature_tensors(ritems, meta["n_items"], dev)
    u_emb = encode_users_from_sequences(
        model, rseqs["trainval_users"], rseqs["trainval_offsets"],
        rseqs["trainval_items"], rseqs["trainval_ts"], users, 50, dev,
    ).cpu().numpy()
    i_emb = encode_all_items(model, meta["n_items"], cat, dec, dev).cpu().numpy()
    cand_pool = np.sort(train["item_id"].unique().to_numpy().astype(np.int64))
    i_cand = i_emb[cand_pool]
    cands = {}
    for i, u in enumerate(users):
        scores = i_cand @ u_emb[i]
        seen = seen_map.get(int(u), np.empty(0, dtype=np.int64))
        mask = np.isin(cand_pool, seen)
        scores[mask] = -np.inf
        top = np.argpartition(-scores, 500)[:500]
        cands[int(u)] = cand_pool[top[np.argsort(-scores[top])]]
    return users, cands, relevant


def funnel_section(cfg, dcfg, dev, models_dir, seqs, item_table, user_table, aff):
    users, cands, relevant = funnel_candidates(dcfg, dev)
    item_side = ItemSide(item_table, cfg_n_items(item_table), dev)
    # score every (user, candidate) pair at a fixed "now" = start of the test window
    now_ts = int(load_config("config/data.yaml")["split"]["boundaries"]["val_end_ts"]) + 1
    flat_users = np.concatenate([np.full(500, u, dtype=np.int32) for u in users])
    flat_items = np.concatenate([cands[int(u)] for u in users]).astype(np.int32)
    flat = {"user": flat_users, "item": flat_items,
            "ts": np.full(len(flat_users), now_ts, dtype=np.int64)}

    def metrics_from_scores(scores: np.ndarray) -> dict:
        ranked = []
        rel = []
        off = 0
        for u in users:
            s = scores[off : off + 500]
            c = cands[int(u)]
            ranked.append(c[np.argsort(-s)])
            rel.append(relevant[int(u)])
            off += 500
        return {
            "Recall@10": recall_at_k(ranked, rel, 10),
            "Recall@50": recall_at_k(ranked, rel, 50),
            "NDCG@10": ndcg_binary_at_k(ranked, rel, 10),
        }

    rows = []
    # retrieval order = "no ranker" baseline: score by position (descending)
    retrieval_order = np.concatenate([np.arange(500, 0, -1) for _ in users]).astype(float)
    rows.append({"model": "retrieval order (no ranker)",
                 **metrics_from_scores(retrieval_order)})
    if (models_dir / "lgbm").exists():
        sub = pl.DataFrame({"user_id": flat["user"].astype(np.int64),
                            "item_id": flat["item"].astype(np.int64),
                            "ts": flat["ts"]})
        rows.append({"model": "LightGBM re-rank",
                     **metrics_from_scores(score_lgbm(models_dir / "lgbm", sub,
                                                      item_table, user_table, aff))})
    for run, label in [("main", "SeqRank re-rank (impressions-only)"),
                       ("main_mixneg", "SeqRank re-rank (+mixed negatives)")]:
        rd = models_dir / run
        if not (rd / "model.pt").exists():
            continue
        model, meta = load_seqrank(rd, cfg, dev)
        alpha, beta = meta.get("alpha_beta", [1.0, 0.0])
        el, ql = score_impressions(model, seqs, "trainval", flat, item_side, aff, cfg, dev)
        p = 1 / (1 + np.exp(-el))
        qw_mid = (np.arange(cfg["model"]["qw_buckets"]) + 0.5) / cfg["model"]["qw_buckets"]
        sm = np.exp(ql - ql.max(1, keepdims=True))
        ew = (sm / sm.sum(1, keepdims=True)) @ qw_mid
        rows.append({"model": label,
                     **metrics_from_scores(alpha * p + beta * ew)})
    return rows, len(users)


def write_funnel_table(rows, n_users, out_path):
    cols = ["model", "Recall@10", "Recall@50", "NDCG@10"]
    lines = [
        "",
        "## Funnel candidates (K6 — retrieve 500 → rank)",
        "",
        f"Candidates = two-tower R1b top-500 per user (train∪val seen excluded), "
        f"relevant = engaged test items, {n_users} users. Bounded above by retrieval "
        "Recall@500 = 0.2978 — this table shows what ranking adds ON TOP of retrieval.",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
    ]
    for r in rows:
        lines.append("| " + " | ".join(
            r["model"] if c == "model" else f"{r[c]:.4f}" for c in cols) + " |")
    with open(out_path, "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/ranking.yaml")
    ap.add_argument("--data-config", default="config/data.yaml")
    ap.add_argument("--candidates", nargs="+", default=["oracle"],
                    choices=["oracle", "funnel"])
    ap.add_argument("--out", default="artifacts/ranking_benchmark.md")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dcfg = load_config(args.data_config)
    dev = device()
    fdir = Path(cfg["paths"]["features_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])
    seqs = dict(np.load(fdir / "sequences.npz").items())  # materialize: npz access is lazy
    item_table = pl.read_parquet(fdir / "item_table.parquet")
    user_table = pl.read_parquet(fdir / "user_table.parquet")
    aff = np.load(fdir / "cat_affinity.npy")

    if "oracle" in args.candidates:
        rows, n_users = oracle_section(cfg, dcfg, dev, models_dir, seqs,
                                       item_table, user_table, aff)
        write_table(rows, n_users, args.out, cfg["eval"]["min_impressions"])
    if "funnel" in args.candidates:
        rows, n_users = funnel_section(cfg, dcfg, dev, models_dir, seqs,
                                       item_table, user_table, aff)
        write_funnel_table(rows, n_users, args.out)


if __name__ == "__main__":
    main()
