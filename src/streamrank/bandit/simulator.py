"""Bandit simulation over oracle users (plan §6.2, §10.3).

Oracle-support constraint: users AND candidate catalog restricted to the small matrix —
the oracle can only price what it observed; missing cells are excluded from slate reward
means (coverage reported), never imputed as zero.

Design: per (user, arm) the funnel is deterministic — candidates, SeqRank utilities, and
the greedy re-rank don't change between rounds — so ALL 1,411 x 4 slates and their true
oracle rewards are precomputed once. Rounds then reduce to context lookup + arm selection
+ reward lookup + LinUCB update. Consequences, stated honestly: rewards carry no
per-impression noise (they are oracle EXPECTED rewards); the randomness in the logs comes
from user sampling and ε-exploration. The full (user x arm) truth table is retained —
hidden from the bandit and from OPE — as the ground truth for the agreement check.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from streamrank.bandit.context import build_context
from streamrank.bandit.linucb import EpsGreedyLinUCB
from streamrank.bandit.oracle import RewardOracle
from streamrank.config import load_config
from streamrank.multiobjective.rerank import greedy_rerank, ild

SECONDS_PER_DAY = 86_400.0


def precompute(bcfg: dict, oracle: RewardOracle):
    """Per eligible oracle user: top-50 candidates (U, emb, age), context vector,
    per-arm slates + true rewards + ILD. Returns the sim tables."""
    from streamrank.eval.ranking import load_seqrank
    from streamrank.ranking.train_seqrank import ItemSide, device
    from streamrank.retrieval.model import TwoTower

    rcfg = load_config("config/ranking.yaml")
    retr_cfg = load_config("config/retrieval.yaml")
    dcfg = load_config("config/data.yaml")
    dev = device()
    now_ts = int(dcfg["split"]["boundaries"]["val_end_ts"]) + 1

    # --- retrieval side (candidates from the oracle catalog only) ---
    rd = Path(retr_cfg["paths"]["models_dir"]) / "serving"
    rmeta = json.loads((rd / "meta.json").read_text())
    ritems = pl.read_parquet(Path(retr_cfg["paths"]["features_dir"]) / "item_features.parquet")
    retr = TwoTower(n_items=rmeta["n_items"], n_cats=int(ritems["cat_id"].max()) + 1,
                    d=rmeta["d"])
    retr.load_state_dict(torch.load(rd / "model.pt", map_location="cpu"))
    retr.eval()
    item_emb = np.load(rd / "item_embeddings.npy").astype(np.float32)
    oracle_items = oracle.item_ids.astype(np.int64)
    cand_emb = item_emb[oracle_items]                     # (3327, 64)

    # --- ranking side ---
    fdir = Path(rcfg["paths"]["features_dir"])
    seqs = dict(np.load(fdir / "sequences.npz").items())
    item_table = pl.read_parquet(fdir / "item_table.parquet")
    user_table = pl.read_parquet(fdir / "user_table.parquet")
    aff = np.load(fdir / "cat_affinity.npy")
    model, meta = load_seqrank(Path(rcfg["paths"]["models_dir"]) / "main_mixneg", rcfg, dev)
    item_side = ItemSide(item_table, int(item_table["item_id"].max()) + 1, dev)
    dt_edges = np.asarray(rcfg["buckets"]["dt_edges"])
    max_h = rcfg["model"]["max_len"]
    first_seen = item_side.first_seen_np
    cat_np = item_side.cat_np

    upos = {int(u): k for k, u in enumerate(seqs["trainval_users"])}
    ut = {int(r["user_id"]): r for r in user_table.iter_rows(named=True)}

    arms = list(bcfg["bandit"]["arms"].keys())
    weights = [bcfg["bandit"]["arms"][a] for a in arms]
    from_top, slate_k = bcfg["rerank"]["from_top"], bcfg["rerank"]["slate_k"]
    hl = bcfg["rerank"]["freshness_halflife_days"]

    users, X = [], []
    reward_tab, cover_tab, ild_tab = [], [], []
    cand_ids_all, cand_U_all, cand_emb_all, cand_age_all = [], [], [], []
    for u in oracle.user_ids:
        k = upos.get(int(u))
        if k is None:
            continue
        s, e = seqs["trainval_offsets"][k], seqs["trainval_offsets"][k + 1]
        s_h = max(s, e - max_h)
        h_items = seqs["trainval_items"][s_h:e].astype(np.int64)
        h_ts = seqs["trainval_ts"][s_h:e]
        h_wb = seqs["trainval_wb"][s_h:e].astype(np.int64)

        # retrieval over the oracle catalog
        eng = h_items[h_wb >= 4]
        eng = eng if len(eng) else h_items
        with torch.no_grad():
            q = retr.user_forward(
                torch.from_numpy(eng).unsqueeze(0), torch.tensor([len(eng)]),
                torch.tensor([int((h_ts[-1] % 86_400) // 3_600)]),
            ).numpy()[0]
        scores = cand_emb @ q
        top = np.argsort(-scores)[:500]

        # SeqRank utilities on the top-500 (encoder x1, head x500)
        L = max_h
        hi = np.full((1, L), model.encoder.pad_idx, np.int64)
        hw = np.zeros((1, L), np.int64)
        hd = np.zeros((1, L), np.int64)
        hi[0, : len(h_items)] = h_items
        hw[0, : len(h_wb)] = h_wb
        hd[0, : len(h_ts)] = np.digitize(np.maximum(now_ts - h_ts, 0), dt_edges)
        with torch.no_grad():
            uvec = model.encoder(torch.from_numpy(hi).to(dev), torch.from_numpy(hw).to(dev),
                                 torch.from_numpy(hd).to(dev),
                                 torch.tensor([len(h_items)]).to(dev))
            cand_ids = oracle_items[top]
            cats_t, dec_t, scal = item_side.batch(
                cand_ids, np.full(len(cand_ids), now_ts, np.int64),
                np.full(len(cand_ids), int(u), np.int64), aff)
            el, ql = model.head(uvec.expand(len(cand_ids), -1).contiguous(),
                                torch.from_numpy(cand_ids).to(dev), cats_t, dec_t, scal)
            alpha, beta = meta.get("alpha_beta", [1.0, 0.0])
            p_eng = torch.sigmoid(el).cpu().numpy()
            U = alpha * p_eng  # beta=0 per the swept fusion

        order = np.argsort(-U)[:from_top]
        c_ids = cand_ids[order]
        c_U = U[order].astype(np.float64)
        c_emb = item_emb[c_ids]
        c_age = np.maximum(now_ts - first_seen[c_ids], 0) / SECONDS_PER_DAY

        row_r, row_c, row_i = [], [], []
        for w in weights:
            sel = greedy_rerank(c_U, c_emb, c_age, w["w_e"], w["w_d"], w["w_f"],
                                k=slate_k, halflife_days=hl)
            slate = c_ids[sel]
            r, cov = oracle.slate_reward(int(u), slate)
            row_r.append(r)
            row_c.append(cov)
            row_i.append(ild(c_emb[sel]))
        if not np.isfinite(row_r).all():
            continue  # user lacks oracle support for some arm's slate -> exclude

        agg = ut.get(int(u), {"n_train": 0, "eng_rate_u": 0.0, "mean_w_u": 0.0})
        w_hist = np.array([0.125, 0.375, 0.625, 0.875, 1.25, 1.75, 2.25, 2.75])[
            np.clip(h_wb, 0, 7)]
        x = build_context(w_hist, cat_np[h_items], int(agg["n_train"]),
                          float(agg["eng_rate_u"]), float(agg["mean_w_u"]),
                          now_ts, scores[top])
        users.append(int(u))
        X.append(x)
        reward_tab.append(row_r)
        cover_tab.append(row_c)
        ild_tab.append(row_i)
        cand_ids_all.append(c_ids)
        cand_U_all.append(c_U)
        cand_emb_all.append(c_emb)
        cand_age_all.append(c_age)

    X = np.array(X)
    # z-score non-bias dims for LinUCB conditioning (stats saved for serving parity)
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-9
    X[:, 1:] = (X[:, 1:] - mu) / sd
    pre = {
        "users": np.array(users), "X": X, "arms": arms,
        "rewards": np.array(reward_tab), "coverage": np.array(cover_tab),
        "ild": np.array(ild_tab), "ctx_mu": mu, "ctx_sd": sd,
    }
    # per-user candidate sets (each `from_top` long -> stackable) for the Pareto sweep
    cands = {
        "ids": np.array(users),
        "items": np.stack(cand_ids_all),
        "U": np.stack(cand_U_all),
        "emb": np.stack(cand_emb_all),
        "age": np.stack(cand_age_all),
    }
    return pre, cands


def run_sim(pre: dict, bcfg: dict, seed: int):
    """ε-greedy LinUCB over precomputed tables. Returns the decision log."""
    rng = np.random.default_rng(seed)
    arms = pre["arms"]
    # stationary sim -> no forgetting (γ=1.0); the live serving path keeps bandit.gamma<1
    sim_gamma = bcfg["simulation"].get("gamma", bcfg["bandit"]["gamma"])
    bandit = EpsGreedyLinUCB(arms, d=pre["X"].shape[1],
                             alpha=bcfg["bandit"]["alpha"], gamma=sim_gamma,
                             epsilon=bcfg["bandit"]["epsilon"], seed=seed)
    n_users = len(pre["users"])
    rounds = bcfg["simulation"]["rounds"]
    log = {"user_idx": np.empty(rounds, np.int64), "arm": np.empty(rounds, np.int64),
           "propensity": np.empty(rounds), "reward": np.empty(rounds)}
    for t in range(rounds):
        ui = int(rng.integers(n_users))
        x = pre["X"][ui]
        arm, prop = bandit.select(x)
        r = pre["rewards"][ui, arm]
        bandit.update(arm, x, r)
        log["user_idx"][t] = ui
        log["arm"][t] = arm
        log["propensity"][t] = prop
        log["reward"][t] = r
    return bandit, log
