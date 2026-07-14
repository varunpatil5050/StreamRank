"""SeqRank training (plan §5). Variants:
  main: transformer encoder, both heads
  k1:   --encoder mean          (is the transformer earning its latency?)
  k3:   --lambda-ce 0           (is multi-task lifting or hurting?)

Per-epoch: val NDCG@10 + AUC on sampled eligible users; BCE-vs-CE gradient cosine probe
(the measured PCGrad trigger — plan §5.2). After training: (α,β) sweep on val NDCG@10,
TorchScript export (encoder + head separately — the ×1/×500 serving split).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from streamrank.config import load_config, processed_dir
from streamrank.metrics import ndcg_at_k
from streamrank.ranking.model import N_SCALARS, SeqRank

SECONDS_PER_DAY = 86_400.0


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_all(fdir: Path):
    # np.load on .npz is LAZY: each key access re-decompresses the whole array from the
    # zip. Accessed per training step, that was 500 ms/step of silent decompression
    # (profiled: 70% of step time). dict() materializes every array exactly once.
    seqs = dict(np.load(fdir / "sequences.npz").items())
    ex = dict(np.load(fdir / "examples.npz").items())
    item_table = pl.read_parquet(fdir / "item_table.parquet")
    user_table = pl.read_parquet(fdir / "user_table.parquet")
    aff = np.load(fdir / "cat_affinity.npy")
    meta = json.loads((fdir / "meta.json").read_text())
    return seqs, ex, item_table, user_table, aff, meta


class ItemSide:
    """Dense per-item lookup arrays for head features.

    Everything stays in NUMPY on the host: with MPS's deferred execution, any per-step
    device->host read (e.g. `cat[items].cpu().numpy()` to index the affinity matrix)
    forces a full pipeline flush and serializes training — measured as the difference
    between a 7-minute and a 30+-minute pass. Batches are assembled host-side and shipped
    to the device once per step, one direction only."""

    def __init__(self, item_table: pl.DataFrame, n_items: int, dev: torch.device):
        def dense(col, dtype=np.float32, default=0):
            arr = np.full(n_items, default, dtype=dtype)
            arr[item_table["item_id"].to_numpy()] = item_table[col].to_numpy().astype(dtype)
            return arr

        self.cat_np = dense("cat_id", np.int64)
        self.decile_np = dense("dur_decile", np.int64)
        self.log_pop_np = dense("log_pop")
        self.eng_rate_np = dense("eng_rate_i")
        # int64, not float64: MPS has no float64, and epoch ts in float32 loses ~128s of
        # precision at 1.6e9. Subtract in int64 (exact), then cast the small day-count.
        self.first_seen_np = dense("first_seen_ts", np.int64)
        self.dev = dev

    def batch(self, items_np: np.ndarray, ts_np: np.ndarray, users_np: np.ndarray,
              aff: np.ndarray):
        """Host-side assembly: (cats, deciles, scalars) as device tensors, no readbacks."""
        cats = self.cat_np[items_np]
        age_days = np.maximum(ts_np - self.first_seen_np[items_np], 0) / SECONDS_PER_DAY
        scal = np.stack([
            self.log_pop_np[items_np],
            self.eng_rate_np[items_np],
            np.log1p(age_days).astype(np.float32),
            aff[users_np, cats].astype(np.float32),
        ], axis=1).astype(np.float32)
        return (torch.from_numpy(cats).to(self.dev),
                torch.from_numpy(self.decile_np[items_np]).to(self.dev),
                torch.from_numpy(scal).to(self.dev))


def gather_history(view: dict, prefix: str, starts, ends, ex_ts, max_h, pad, dt_edges):
    """Vectorized (B, max_h) gather of items/watch-buckets/Δt-buckets, right-padded."""
    items_f = view[f"{prefix}_items"]
    wb_f = view[f"{prefix}_wb"]
    ts_f = view[f"{prefix}_ts"]
    starts = np.maximum(starts, ends - max_h)
    lens = (ends - starts).astype(np.int64)
    pos = np.arange(max_h)[None, :]
    valid = pos < lens[:, None]
    src = np.where(valid, starts[:, None] + pos, 0)
    items = np.where(valid, items_f[src], pad).astype(np.int64)
    wb = np.where(valid, wb_f[src], 0).astype(np.int64)
    dt = np.where(valid, ex_ts[:, None] - ts_f[src], 0)
    dtb = np.digitize(np.maximum(dt, 0), dt_edges).astype(np.int64)
    dtb = np.where(valid, dtb, 0)
    return items, wb, dtb, lens


def ends_for_impressions(view, prefix, users, ts):
    """History end pointer per impression: first flat index with ts >= impression ts,
    within the user's slice (strictly-past history, self-excluded)."""
    upos = {int(u): k for k, u in enumerate(view[f"{prefix}_users"])}
    offsets = view[f"{prefix}_offsets"]
    ts_f = view[f"{prefix}_ts"]
    starts = np.empty(len(users), dtype=np.int64)
    ends = np.empty(len(users), dtype=np.int64)
    for i, (u, t) in enumerate(zip(users, ts, strict=True)):
        k = upos[int(u)]
        s, e = offsets[k], offsets[k + 1]
        starts[i] = s
        ends[i] = s + np.searchsorted(ts_f[s:e], t, side="left")
    return starts, ends


@torch.no_grad()
def score_impressions(model, view, prefix, imps: dict, item_side, aff, cfg, dev, bs=2048):
    """Forward a set of impressions; returns engage_logits, qw_logits (numpy)."""
    dt_edges = np.asarray(cfg["buckets"]["dt_edges"])
    max_h = cfg["model"]["max_len"]
    starts, ends = ends_for_impressions(view, prefix, imps["user"], imps["ts"])
    out_e, out_q = [], []
    for b0 in range(0, len(imps["user"]), bs):
        sl = slice(b0, b0 + bs)
        it, wb, dtb, lens = gather_history(
            view, prefix, starts[sl], ends[sl], imps["ts"][sl], max_h,
            model.encoder.pad_idx, dt_edges,
        )
        u = model.encoder(
            torch.from_numpy(it).to(dev), torch.from_numpy(wb).to(dev),
            torch.from_numpy(dtb).to(dev), torch.from_numpy(lens).to(dev),
        )
        items_np = imps["item"][sl].astype(np.int64)
        cats_t, dec_t, scal = item_side.batch(items_np, imps["ts"][sl],
                                              imps["user"][sl], aff)
        items_t = torch.from_numpy(items_np).to(dev)
        el, ql = model.head(u, items_t, cats_t, dec_t, scal)
        out_e.append(el.cpu().numpy())
        out_q.append(ql.cpu().numpy())
    return np.concatenate(out_e), np.concatenate(out_q)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC via ranks (average ties)."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def sample_eval_impressions(df: pl.DataFrame, n_users: int, cap: int, min_imps: int, seed: int):
    """Eligible users (>= min_imps impressions, >=1 pos, >=1 neg), capped most-recent."""
    g = df.group_by("user_id").agg(
        pl.len().alias("n"), pl.col("engaged").sum().alias("p")
    )
    ok = g.filter((pl.col("n") >= min_imps) & (pl.col("p") >= 1) & (pl.col("p") < pl.col("n")))
    users = ok["user_id"].to_numpy()
    rng = np.random.default_rng(seed)
    if len(users) > n_users:
        users = rng.choice(users, size=n_users, replace=False)
    sub = (
        df.filter(pl.col("user_id").is_in(users.tolist()))
        .sort(["user_id", "ts"], descending=[False, True])
        .group_by("user_id", maintain_order=True).head(cap)
    )
    return {
        "user": sub["user_id"].to_numpy().astype(np.int32),
        "item": sub["item_id"].to_numpy().astype(np.int32),
        "ts": sub["ts"].to_numpy().astype(np.int64),
        "engaged": sub["engaged"].to_numpy().astype(np.int8),
        "w_clip": sub["w_clip"].to_numpy().astype(np.float32),
    }


def ndcg_by_user(imps: dict, scores: np.ndarray, k: int = 10, gains_key: str = "engaged"):
    df = pl.DataFrame({
        "user": imps["user"], "item": imps["item"],
        "score": scores, "gain": imps[gains_key].astype(np.float32),
    })
    ranked, gains = [], []
    for (_,), grp in df.group_by(["user"]):
        srt = grp.sort("score", descending=True)
        ranked.append(srt["item"].to_list())
        gains.append({i: g for i, g in
                      zip(grp["item"].to_list(), grp["gain"].to_list(), strict=True)
                      if g > 0})
    return ndcg_at_k(ranked, gains, k)


def grad_cosine_probe(model, make_batch, idx_list, dev) -> float:
    """Cosine between BCE and CE gradients on shared params (encoder + trunk)."""
    shared = [p for p in model.encoder.parameters() if p.requires_grad]
    shared += [p for p in model.head.mlp.parameters() if p.requires_grad]
    cosines = []
    for idx in idx_list:
        el, ql, engaged, qwb = make_batch(idx)
        bce, ce = model.losses(el, ql, engaged, qwb)
        g1 = torch.autograd.grad(bce, shared, retain_graph=True, allow_unused=True)
        g2 = torch.autograd.grad(ce, shared, allow_unused=True)
        v1 = torch.cat([g.flatten() for g in g1 if g is not None])
        v2 = torch.cat([g.flatten() for g in g2 if g is not None])
        cosines.append(float(F_cos(v1, v2)))
    return float(np.mean(cosines))


def F_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a @ b) / (a.norm() * b.norm() + 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/ranking.yaml")
    ap.add_argument("--data-config", default="config/data.yaml")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--encoder", choices=["transformer", "mean"], default="transformer")
    ap.add_argument("--lambda-ce", type=float, default=None)
    ap.add_argument("--window", choices=["train", "trainval"], default="train",
                    help="training window. `trainval` = the fresher window for scheduled/"
                         "drift-triggered retrains (Phase 7); histories and examples both "
                         "come from the selected window's flat arrays")
    ap.add_argument("--fixed-epochs", type=int, default=0,
                    help="train exactly N passes with NO early-stop/val eval. Required for "
                         "--window trainval, where val is inside the training data: early-"
                         "stopping on it would be self-selection, and touching test would "
                         "leak the retrain gate. Use the incumbent's converged budget.")
    ap.add_argument("--mixed-negatives", type=float, default=0.0,
                    help="fraction of each batch re-itemed to a RANDOM catalog item with "
                         "label 0. Rankers trained only on logged impressions are "
                         "uncalibrated off the exposure distribution and degrade the "
                         "retrieve->rank funnel (measured: K6). Mixed negatives are the "
                         "standard fix for this stage-wise sample-selection bias.")
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    dcfg = load_config(args.data_config)
    if args.lambda_ce is not None:
        cfg["loss"]["lambda_ce"] = args.lambda_ce
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    dev = device()
    fdir = Path(cfg["paths"]["features_dir"])
    seqs, ex, item_table, user_table, aff, meta = load_all(fdir)
    if args.window == "trainval":
        if not args.fixed_epochs:
            raise SystemExit("--window trainval requires --fixed-epochs (val is inside "
                             "the training window; early-stopping on it is self-selection)")
        ex = dict(np.load(fdir / "examples_trainval.npz").items())
    n_items, n_cats = meta["n_items_space"], meta["n_cats"]
    dt_edges = np.asarray(cfg["buckets"]["dt_edges"])
    max_h = cfg["model"]["max_len"]

    model = SeqRank(n_items, n_cats, cfg, mode=args.encoder).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])
    item_side = ItemSide(item_table, n_items, dev)

    proc = processed_dir(dcfg)
    val_imps = None
    if not args.fixed_epochs:
        val_df = pl.read_parquet(proc / "val.parquet")
        val_imps = sample_eval_impressions(
            val_df, cfg["train"]["val_users"], cfg["train"]["val_cap_per_user"],
            cfg["eval"]["min_impressions"], cfg["seed"],
        )

    from streamrank.tracking import tracking_run

    cm = tracking_run(cfg["mlflow"]["tracking_uri"], cfg["mlflow"]["experiment"], args.run_name)
    mlf, _ = cm.__enter__()
    mlf.log_params({"variant": args.run_name, "encoder": args.encoder,
                    "lambda_ce": cfg["loss"]["lambda_ce"], "d_model": cfg["model"]["d_model"],
                    "mixed_negatives": args.mixed_negatives,
                    "params": n_params, "n_examples": meta["n_examples"], "seed": cfg["seed"]})

    n_ex = len(ex["item"])
    bs = cfg["train"]["batch_size"]
    lam_b, lam_c = cfg["loss"]["lambda_bce"], cfg["loss"]["lambda_ce"]
    rng = np.random.default_rng(cfg["seed"])
    best_ndcg, best_state, bad, history = -1.0, None, 0, []

    catalog = np.unique(ex["item"]).astype(np.int64)

    def make_batch(idx):
        it, wb, dtb, lens = gather_history(
            seqs, args.window, ex["hist_start"][idx], ex["hist_end"][idx],
            ex["ts"][idx], max_h, model.encoder.pad_idx, dt_edges,
        )
        u = model.encoder(
            torch.from_numpy(it).to(dev), torch.from_numpy(wb).to(dev),
            torch.from_numpy(dtb).to(dev), torch.from_numpy(lens).to(dev),
        )
        items_np = ex["item"][idx].astype(np.int64)
        engaged_np = ex["engaged"][idx].astype(np.float32)
        qwb_np = ex["qw_bucket"][idx].astype(np.int64)
        if args.mixed_negatives > 0:
            # re-item a slice of the batch to random catalog items, label 0 / lowest
            # watch bucket: the "user was shown a random item" counterfactual that
            # calibrates the head off the exposure distribution (funnel finding, K6)
            n_mix = int(len(idx) * args.mixed_negatives)
            if n_mix:
                mix = rng.choice(len(idx), size=n_mix, replace=False)
                items_np = items_np.copy()
                items_np[mix] = rng.choice(catalog, size=n_mix)
                engaged_np = engaged_np.copy()
                engaged_np[mix] = 0.0
                qwb_np = qwb_np.copy()
                qwb_np[mix] = 0
        cats_t, dec_t, scal = item_side.batch(items_np, ex["ts"][idx], ex["user"][idx], aff)
        items_t = torch.from_numpy(items_np).to(dev)
        el, ql = model.head(u, items_t, cats_t, dec_t, scal)
        engaged = torch.from_numpy(engaged_np).to(dev)
        qwb = torch.from_numpy(qwb_np).to(dev)
        return el, ql, engaged, qwb

    n_per_pass = min(cfg["train"].get("samples_per_epoch", n_ex), n_ex)
    n_epochs = args.fixed_epochs or cfg["train"]["max_epochs"]
    for epoch in range(n_epochs):
        model.train()
        order = rng.permutation(n_ex)[:n_per_pass]  # fresh sample each pass (see config)
        t0, steps = time.time(), 0
        loss_accum = torch.zeros((), device=dev)
        for b0 in range(0, n_per_pass, bs):
            idx = order[b0 : b0 + bs]
            if len(idx) < 8:
                continue
            el, ql, engaged, qwb = make_batch(idx)
            bce, ce = model.losses(el, ql, engaged, qwb)
            loss = lam_b * bce + lam_c * ce
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_accum += loss.detach()
            steps += 1
            if steps % 500 == 0:  # heartbeat: never train blind again
                rate = steps / (time.time() - t0)
                print(f"  epoch {epoch} step {steps}/{n_per_pass // bs} "
                      f"({rate:.1f} steps/s)", flush=True)
            if args.max_steps and steps >= args.max_steps:
                break

        model.train()  # probe needs grads
        probe_idx = [rng.integers(0, n_ex, 512)
                     for _ in range(cfg["train"]["grad_probe_batches"])]
        gcos = (grad_cosine_probe(model, make_batch, probe_idx, dev)
                if lam_c > 0 else float("nan"))

        if args.fixed_epochs:
            # fixed-budget retrain: no val eval, no early stop (see --fixed-epochs help)
            history.append({"epoch": epoch, "loss": float(loss_accum) / max(steps, 1),
                            "grad_cos": gcos, "secs": time.time() - t0})
            print(json.dumps(history[-1]))
            mlf.log_metrics({"train_loss": history[-1]["loss"],
                             "grad_cos": 0.0 if np.isnan(gcos) else gcos}, step=epoch)
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            if args.max_steps:
                break
            continue

        model.eval()
        el, ql = score_impressions(model, seqs, "full", val_imps, item_side, aff, cfg, dev)
        # epoch selection on p_engage scores (α/β sweep comes after training)
        v_ndcg = ndcg_by_user(val_imps, el, 10)
        v_auc = auc(el, val_imps["engaged"].astype(np.int64))
        history.append({"epoch": epoch, "loss": float(loss_accum) / max(steps, 1),
                        "val_ndcg10": v_ndcg, "val_auc": v_auc, "grad_cos": gcos,
                        "secs": time.time() - t0})
        print(json.dumps(history[-1]))
        mlf.log_metrics({"train_loss": history[-1]["loss"], "val_ndcg10": v_ndcg,
                         "val_auc": v_auc, "grad_cos": 0.0 if np.isnan(gcos) else gcos},
                        step=epoch)
        if v_ndcg > best_ndcg:
            best_ndcg, bad = v_ndcg, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["train"]["patience"]:
                print(f"early stop at epoch {epoch}")
                break
        if args.max_steps:
            break

    model.load_state_dict(best_state)
    model.eval()

    if args.fixed_epochs:
        # fixed-budget retrain: no val available -> inherit the incumbent's fusion weights
        # (the swept optimum was (1.0, 0.0); a challenger sweeping on its own training data
        # would be self-selection)
        best_ab, best_ndcg, sweep = (1.0, 0.0), float("nan"), {}
    else:
        # (α, β) sweep on val NDCG@10 over fused utility
        el, ql = score_impressions(model, seqs, "full", val_imps, item_side, aff, cfg, dev)
        best_ab, best_ab_ndcg = (1.0, 0.0), -1.0
        qw_mid = (np.arange(cfg["model"]["qw_buckets"]) + 0.5) / cfg["model"]["qw_buckets"]
        p = 1 / (1 + np.exp(-el))
        ew = (np.exp(ql - ql.max(axis=1, keepdims=True))
              / np.exp(ql - ql.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True) @ qw_mid)
        sweep = {}
        for a in cfg["loss"]["alpha_beta_grid"]["alphas"]:
            for b in cfg["loss"]["alpha_beta_grid"]["betas"]:
                nd = ndcg_by_user(val_imps, a * p + b * ew, 10)
                sweep[f"a{a}_b{b}"] = nd
                if nd > best_ab_ndcg:
                    best_ab_ndcg, best_ab = nd, (a, b)
        print(f"alpha/beta sweep: {sweep} -> best {best_ab} ndcg {best_ab_ndcg:.4f}")

    run_dir = Path(cfg["paths"]["models_dir"]) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "model.pt")
    # TorchScript export on CPU (serving is CPU): encoder ×1, head ×N split
    cpu_model = SeqRank(n_items, n_cats, cfg, mode=args.encoder)
    cpu_model.load_state_dict(best_state)
    cpu_model.eval()
    # Realistic trace exemplars: a padded history (pad after the first token) and a 2-row
    # head batch. check_trace=False: the graph has shape-derived control flow (causal mask),
    # so eager-vs-traced re-runs on random inputs warn spuriously; the funnel test validates
    # the exported modules against the eager model for real.
    L, pad = cfg["model"]["max_len"], cpu_model.encoder.pad_idx
    hist = torch.full((1, L), pad, dtype=torch.long)
    hist[0, 0] = 1
    enc_ex = (hist, torch.zeros(1, L, dtype=torch.long),
              torch.zeros(1, L, dtype=torch.long), torch.ones(1, dtype=torch.long))
    with torch.no_grad():
        torch.jit.trace(cpu_model.encoder, enc_ex, check_trace=False).save(
            str(run_dir / "encoder.ts"))
        head_ex = (torch.zeros(2, cfg["model"]["d_model"]), torch.zeros(2, dtype=torch.long),
                   torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long),
                   torch.zeros(2, N_SCALARS))
        torch.jit.trace(cpu_model.head, head_ex, check_trace=False).save(
            str(run_dir / "head.ts"))
    fixed = bool(args.fixed_epochs)
    (run_dir / "meta.json").write_text(json.dumps({
        "run": args.run_name, "encoder": args.encoder, "lambda_ce": lam_c,
        "mixed_negatives": args.mixed_negatives,
        "window": args.window, "fixed_epochs": args.fixed_epochs,
        "params": n_params, "best_val_ndcg10": None if fixed else best_ndcg,
        "alpha_beta": best_ab,
        "ab_sweep": sweep, "epochs": history, "n_items": n_items, "n_cats": n_cats,
    }, indent=2))
    if not fixed:
        mlf.log_metric("best_val_ndcg10", best_ndcg)
    cm.__exit__(None, None, None)
    tag = "fixed-budget (no val)" if fixed else f"best val NDCG@10 = {best_ndcg:.4f}"
    print(f"DONE {args.run_name}: {tag}, alpha/beta = {best_ab} -> {run_dir}")


if __name__ == "__main__":
    main()
