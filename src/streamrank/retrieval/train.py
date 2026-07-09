"""Two-tower training with ablation flags (plan §4.2–§4.5).

Variants (pre-registered, R-matrix):
  r1a: in-batch negatives only          --logq 0 --hard-negs 0
  r1b: + log-Q correction               --logq 1 --hard-negs 0
  r2:  + hard negatives (from r1-best)  --logq 1 --hard-negs 4
  r3*: hard-neg count sweep             --hard-negs {2,8}
  r4*: dim sweep                        --dim {32,128}

Early stop on val Recall@100 (user-level protocol matching the Phase 0 harness).
Every run logs to MLflow (params, per-epoch val recall, final artifacts).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from streamrank.config import load_config
from streamrank.retrieval.model import TwoTower, in_batch_loss


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_features(fdir: Path):
    seqs = np.load(fdir / "sequences.npz")
    ex = np.load(fdir / "examples.npz")
    items = pl.read_parquet(fdir / "item_features.parquet")
    meta = json.loads((fdir / "meta.json").read_text())
    return seqs, ex, items, meta


def item_feature_tensors(items: pl.DataFrame, n_items: int, dev: torch.device):
    """Dense per-id lookup tensors (unknown ids -> cat 0 / decile 0)."""
    cat = torch.zeros(n_items, dtype=torch.long)
    dec = torch.zeros(n_items, dtype=torch.long)
    ids = torch.from_numpy(items["item_id"].to_numpy().astype(np.int64))
    cat[ids] = torch.from_numpy(items["cat_id"].to_numpy().astype(np.int64))
    dec[ids] = torch.from_numpy(items["dur_decile"].to_numpy().astype(np.int64))
    return cat.to(dev), dec.to(dev)


def batch_history(
    flat_items: np.ndarray, starts: np.ndarray, ends: np.ndarray, max_h: int, pad: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build (B, max_h) left-aligned padded histories with a single vectorized gather.

    Was a Python per-example loop (~3.4M iters/epoch — the profiled training bottleneck).
    Now: positions [0,max_h) broadcast against per-row lengths give a validity mask; invalid
    positions are clamped to index 0 before the gather, then overwritten with pad. Semantics
    are identical to the loop (history in chronological order, oldest at column 0)."""
    starts = np.maximum(starts, ends - max_h)
    lens = (ends - starts).astype(np.int64)
    pos = np.arange(max_h)[None, :]                 # (1, max_h)
    valid = pos < lens[:, None]                     # (B, max_h)
    src = np.where(valid, starts[:, None] + pos, 0)  # clamp invalid to 0 (avoid OOB)
    out = np.where(valid, flat_items[src], pad).astype(np.int64)
    return out, lens


def precompute_histories(
    flat_items: np.ndarray, hist_start: np.ndarray, hist_end: np.ndarray,
    max_h: int, pad: int, chunk: int = 200_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Materialize ALL examples' padded histories once (int32) so each training step is a
    contiguous fancy-index instead of a re-gather. Profiling showed per-step gather was 63%
    of step time; this trades ~350 MB RAM for it. Chunked to bound peak memory."""
    n = len(hist_start)
    H = np.empty((n, max_h), dtype=np.int32)
    L = np.empty(n, dtype=np.int64)
    for b0 in range(0, n, chunk):
        b1 = min(b0 + chunk, n)
        h, ln = batch_history(flat_items, hist_start[b0:b1], hist_end[b0:b1], max_h, pad)
        H[b0:b1] = h.astype(np.int32)
        L[b0:b1] = ln
    return H, L


@torch.no_grad()
def encode_users_from_sequences(
    model: TwoTower, seq_users, seq_offsets, seq_items, seq_ts,
    user_ids: np.ndarray, max_h: int, dev: torch.device, batch: int = 2048,
) -> torch.Tensor:
    """User embeddings from each user's LAST max_h engaged events; hour = last event's."""
    pos = {int(u): k for k, u in enumerate(seq_users)}
    starts, ends, hours = [], [], []
    for u in user_ids:
        k = pos[int(u)]
        s, e = seq_offsets[k], seq_offsets[k + 1]
        starts.append(max(s, e - max_h))
        ends.append(e)
        hours.append((seq_ts[e - 1] % 86400) // 3600)
    starts, ends = np.array(starts), np.array(ends)
    hours = np.array(hours, dtype=np.int64)
    out = []
    for i in range(0, len(user_ids), batch):
        h, ln = batch_history(seq_items, starts[i : i + batch], ends[i : i + batch],
                              max_h, model.pad_idx)
        out.append(
            model.user_forward(
                torch.from_numpy(h).to(dev),
                torch.from_numpy(ln).to(dev),
                torch.from_numpy(hours[i : i + batch]).to(dev),
            )
        )
    return torch.cat(out)


@torch.no_grad()
def encode_all_items(model: TwoTower, n_items: int, cat, dec, dev, batch: int = 4096):
    out = []
    for i in range(0, n_items, batch):
        ids = torch.arange(i, min(i + batch, n_items), device=dev)
        out.append(model.item_forward(ids, cat[ids], dec[ids]))
    return torch.cat(out)


@torch.no_grad()
def recall_at_k_fast(
    user_emb: torch.Tensor, item_emb: torch.Tensor, cand_ids: torch.Tensor,
    seen: list[np.ndarray], relevant: list[set[int]], k: int,
) -> float:
    """User-level Recall@K over candidate items, excluding per-user seen items."""
    scores = user_emb @ item_emb.T          # (U, C)
    id_pos = {int(c): j for j, c in enumerate(cand_ids.cpu().numpy())}
    vals = []
    for i in range(scores.shape[0]):
        s = scores[i].clone()
        idx = [id_pos[x] for x in seen[i] if int(x) in id_pos]
        if idx:
            s[idx] = float("-inf")
        top = cand_ids[s.topk(k).indices].cpu().numpy()
        rel = relevant[i]
        vals.append(len(rel.intersection(top)) / len(rel))
    return float(np.mean(vals))


def build_val_eval(proc: Path, seqs, max_h: int, sample: int, seed: int):
    """Fixed val-eval pack: sampled users w/ train history, train-seen, val-engaged."""
    train = pl.read_parquet(proc / "train.parquet")
    val = pl.read_parquet(proc / "val.parquet")
    tr_users = set(seqs["train_users"].tolist())
    val_rel = {
        int(u): set(map(int, its))
        for u, its in val.filter(pl.col("engaged"))
        .group_by("user_id").agg(pl.col("item_id").unique()).iter_rows()
        if int(u) in tr_users
    }
    rng = np.random.default_rng(seed)
    users = np.array(sorted(val_rel))
    if len(users) > sample:
        users = rng.choice(users, size=sample, replace=False)
        users.sort()
    seen_map = {
        int(u): np.asarray(its, dtype=np.int64)
        for u, its in train.filter(pl.col("user_id").is_in(users.tolist()))
        .group_by("user_id").agg(pl.col("item_id").unique()).iter_rows()
    }
    cand = np.sort(train["item_id"].unique().to_numpy().astype(np.int64))
    return {
        "users": users,
        "seen": [seen_map.get(int(u), np.empty(0, dtype=np.int64)) for u in users],
        "relevant": [val_rel[int(u)] for u in users],
        "cand": cand,
    }


@torch.no_grad()
def mine_hard_negatives(
    model, seqs, ex_users, cat, dec, n_items, max_h, band, dev,
    train_engaged_by_user: dict[int, np.ndarray],
) -> dict[int, np.ndarray]:
    """Per-user pool: rank band [lo, hi) of current model scores, minus train engagements
    (plan §4.3 — skip top-20: too likely unobserved true positives)."""
    lo, hi = band
    users = np.unique(ex_users)
    u_emb = encode_users_from_sequences(
        model, seqs["train_users"], seqs["train_offsets"], seqs["train_items"],
        seqs["train_ts"], users, max_h, dev,
    )
    i_emb = encode_all_items(model, n_items, cat, dec, dev)
    pools: dict[int, np.ndarray] = {}
    for i in range(0, len(users), 1024):
        chunk = users[i : i + 1024]
        top = (u_emb[i : i + 1024] @ i_emb.T).topk(hi, dim=1).indices.cpu().numpy()
        for j, u in enumerate(chunk):
            pool = top[j, lo:hi]
            eng = train_engaged_by_user.get(int(u))
            if eng is not None and eng.size:
                pool = pool[~np.isin(pool, eng)]
            pools[int(u)] = pool.astype(np.int64)
    return pools


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/retrieval.yaml")
    ap.add_argument("--data-config", default="config/data.yaml")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--logq", type=int, default=None)
    ap.add_argument("--hard-negs", type=int, default=None)
    ap.add_argument("--dim", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke-test cap (0 = off)")
    args = ap.parse_args()

    rcfg = load_config(args.config)
    dcfg = load_config(args.data_config)
    if args.logq is not None:
        rcfg["loss"]["logq_correction"] = bool(args.logq)
    if args.hard_negs is not None:
        rcfg["hard_negatives"]["enabled"] = args.hard_negs > 0
        rcfg["hard_negatives"]["per_example"] = args.hard_negs
    if args.dim is not None:
        rcfg["model"]["d"] = args.dim

    torch.manual_seed(rcfg["seed"])
    np.random.seed(rcfg["seed"])
    dev = device()
    proc = Path(dcfg["paths"]["processed_dir"])
    fdir = Path(rcfg["paths"]["features_dir"])
    seqs, ex, items, meta = load_features(fdir)
    n_items = meta["n_items_space"]
    cat, dec = item_feature_tensors(items, n_items, dev)

    model = TwoTower(
        n_items=n_items, n_cats=meta["n_cats"],
        d=rcfg["model"]["d"], d_cat=rcfg["model"]["d_cat"],
        d_decile=rcfg["model"]["d_decile"], d_hour=rcfg["model"]["d_hour"],
        hidden=rcfg["model"]["hidden"],
    ).to(dev)
    opt = torch.optim.AdamW(
        model.parameters(), lr=rcfg["train"]["lr"], weight_decay=rcfg["train"]["weight_decay"]
    )

    # log-Q from engaged-positive frequency (the in-batch sampling law)
    freq = np.bincount(ex["pos"], minlength=n_items).astype(np.float64)
    q = freq / freq.sum()
    log_q_all = torch.from_numpy(
        np.log(np.maximum(q, rcfg["loss"]["logq_floor"]))
    ).float().to(dev)

    max_h = rcfg["train"]["max_history"]
    bs = rcfg["train"]["batch_size"]
    tau = rcfg["loss"]["temperature"]
    use_logq = rcfg["loss"]["logq_correction"]
    hn_cfg = rcfg["hard_negatives"]
    val_pack = build_val_eval(proc, seqs, max_h, rcfg["train"]["val_sample_users"], rcfg["seed"])
    cand_t = torch.from_numpy(val_pack["cand"]).to(dev)

    train_engaged_by_user = None
    if hn_cfg["enabled"]:
        train_df = pl.read_parquet(proc / "train.parquet").filter(pl.col("engaged"))
        train_engaged_by_user = {
            int(u): np.asarray(its, dtype=np.int64)
            for u, its in train_df.group_by("user_id").agg(pl.col("item_id").unique()).iter_rows()
        }

    from streamrank.tracking import tracking_run

    tracker_cm = tracking_run(
        rcfg["mlflow"]["tracking_uri"], rcfg["mlflow"]["experiment"], args.run_name
    )
    mlflow, mlflow_ok = tracker_cm.__enter__()
    mlflow.log_params(
        {"variant": args.run_name, "d": rcfg["model"]["d"], "temperature": tau,
         "logq": use_logq, "hard_negs": hn_cfg["per_example"] if hn_cfg["enabled"] else 0,
         "batch_size": bs, "lr": rcfg["train"]["lr"], "seed": rcfg["seed"],
         "n_examples": meta["n_examples"]}
    )

    n_ex = len(ex["pos"])
    # Precompute all padded histories once (profiled: per-step gather was 63% of step time).
    full_hist, full_len = precompute_histories(
        seqs["train_items"], ex["hist_start"], ex["hist_end"], max_h, model.pad_idx
    )
    ex_pos_i64 = ex["pos"].astype(np.int64)
    ex_hour_i64 = ex["hour"].astype(np.int64)
    order_rng = np.random.default_rng(rcfg["seed"])
    best_recall, best_state, bad_epochs = -1.0, None, 0
    hard_pools: dict[int, np.ndarray] | None = None
    history = []

    for epoch in range(rcfg["train"]["max_epochs"]):
        model.train()
        order = order_rng.permutation(n_ex)
        t0, steps = time.time(), 0
        loss_accum = torch.zeros((), device=dev)  # accumulate on-device; sync once/epoch
        for b0 in range(0, n_ex, bs):
            idx = order[b0 : b0 + bs]
            if len(idx) < 2:
                continue
            hist = full_hist[idx].astype(np.int64)
            lens = full_len[idx]
            pos = torch.from_numpy(ex_pos_i64[idx]).to(dev)
            u = model.user_forward(
                torch.from_numpy(hist).to(dev),
                torch.from_numpy(lens).to(dev),
                torch.from_numpy(ex_hour_i64[idx]).to(dev),
            )
            i_emb = model.item_forward(pos, cat[pos], dec[pos])
            hard_emb = None
            if hard_pools is not None:
                hn = hn_cfg["per_example"]
                negs = np.stack([
                    order_rng.choice(
                        hard_pools.get(int(uu), val_pack["cand"]), size=hn, replace=True
                    )
                    for uu in ex["user"][idx]
                ])
                negs_t = torch.from_numpy(negs).to(dev)
                hard_emb = model.item_forward(
                    negs_t.reshape(-1), cat[negs_t.reshape(-1)], dec[negs_t.reshape(-1)]
                ).reshape(len(idx), hn, -1)
            loss = in_batch_loss(
                u, i_emb, pos, tau,
                log_q=log_q_all[pos] if use_logq else None,
                hard_emb=hard_emb,
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_accum += loss.detach()
            steps += 1
            if args.max_steps and steps >= args.max_steps:
                break
        total_loss = float(loss_accum)  # single GPU->CPU sync per epoch, not per step

        model.eval()
        u_emb = encode_users_from_sequences(
            model, seqs["train_users"], seqs["train_offsets"], seqs["train_items"],
            seqs["train_ts"], val_pack["users"], max_h, dev,
        )
        i_emb_all = encode_all_items(model, n_items, cat, dec, dev)
        r100 = recall_at_k_fast(
            u_emb, i_emb_all[cand_t], cand_t, val_pack["seen"], val_pack["relevant"], 100
        )
        history.append({"epoch": epoch, "loss": total_loss / max(steps, 1),
                        "val_recall100": r100, "secs": time.time() - t0})
        print(json.dumps(history[-1]))
        mlflow.log_metrics({"train_loss": history[-1]["loss"], "val_recall100": r100},
                           step=epoch)

        if r100 > best_recall:
            best_recall, bad_epochs = r100, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= rcfg["train"]["patience"]:
                print(f"early stop at epoch {epoch}")
                break

        if hn_cfg["enabled"] and epoch + 1 >= hn_cfg["warmup_epochs"]:
            model.eval()
            hard_pools = mine_hard_negatives(
                model, seqs, ex["user"], cat, dec, n_items, max_h,
                hn_cfg["rank_band"], dev, train_engaged_by_user,
            )

        if args.max_steps:
            break

    model.load_state_dict(best_state)
    model.eval()
    run_dir = Path(rcfg["paths"]["models_dir"]) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "model.pt")
    item_embs = encode_all_items(model, n_items, cat, dec, dev).cpu().numpy()
    np.save(run_dir / "item_embeddings.npy", item_embs)
    (run_dir / "meta.json").write_text(json.dumps({
        "run": args.run_name, "d": rcfg["model"]["d"], "temperature": tau,
        "logq": use_logq, "hard_negs": hn_cfg["per_example"] if hn_cfg["enabled"] else 0,
        "best_val_recall100": best_recall, "epochs": history, "n_items": n_items,
        "mlflow_server": mlflow_ok,
    }, indent=2))
    mlflow.log_metric("best_val_recall100", best_recall)
    tracker_cm.__exit__(None, None, None)
    print(f"DONE {args.run_name}: best val Recall@100 = {best_recall:.4f} -> {run_dir}")


if __name__ == "__main__":
    main()
