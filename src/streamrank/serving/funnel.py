"""The retrieve -> rank -> re-rank -> serve funnel (plan §6, §8).

Per-stage timing populates stage_latencies_ms (the latency-budget proof). Each stage degrades
rather than 500s (plan §8.2 fallback ladder): no history -> popularity; index down ->
popularity; ranker down -> retrieval order. Multi-objective + bandit re-rank arrive in Phase 4;
here re-rank = take top-k by fused utility.
"""

from __future__ import annotations

import time

import numpy as np
import torch

SECONDS_PER_DAY = 86_400.0


class Funnel:
    def __init__(self, state, history_provider, retrieve_n=500, rank_n=50):
        self.s = state
        self.hp = history_provider
        self.retrieve_n = retrieve_n
        self.rank_n = rank_n

    def recommend(self, user_id: int, ts: int, k: int = 10) -> dict:
        lat, fallbacks = {}, []
        t = _Timer()

        # ---- features: user history ----
        with t.stage(lat, "features"):
            hist = self.hp.get(user_id, self.s.max_len)
        if not self.s.components.get("redis"):  # online features unavailable -> batch only
            fallbacks.append("redis_unavailable->batch_features")

        if hist is None:  # cold user -> popularity slate (fallback)
            fallbacks.append("cold_user->popularity")
            items = self._popularity_topk(k)
            lat["retrieve"] = lat["rank"] = lat["rerank"] = 0.0
            return self._response(items, None, lat, fallbacks, t.total())

        # ---- encode user (retrieval tower ×1) + retrieve ----
        with t.stage(lat, "retrieve"):
            try:
                q = self._retrieval_query(hist)
                seen = set(int(x) for x in hist["items"])
                cand, retr_scores = self._retrieve(q, seen)
            except Exception:
                fallbacks.append("index_error->popularity")
                cand = self._popularity_topk(self.retrieve_n, exclude=set(hist["items"]))
                retr_scores = np.zeros(len(cand), dtype=np.float32)

        # ---- rank (encoder ×1, head ×N) ----
        with t.stage(lat, "rank"):
            try:
                scores, p_eng, pred_w = self._rank(hist, cand, ts)
                order = np.argsort(-scores)[: self.rank_n]
            except Exception:
                fallbacks.append("ranker_error->retrieval_order")
                order = np.arange(min(self.rank_n, len(cand)))
                scores = np.zeros(len(cand))
                p_eng = pred_w = None

        # ---- re-rank: multi-objective + ε-LinUCB over the top-50 -> serve top-k ----
        with t.stage(lat, "rerank"):
            cand50 = cand[order]                    # top rank_n by utility
            util50 = scores[order]
            arm_name, propensity = None, None
            if self.s.bandit is not None and p_eng is not None:
                try:
                    sel, arm_name, propensity = self._bandit_rerank(
                        user_id, hist, cand50, util50, ts, retr_scores)
                except Exception:
                    fallbacks.append("bandit_error->topk_utility")
                    sel = np.arange(min(k, len(cand50)))
            else:
                sel = np.arange(min(k, len(cand50)))
            top = cand50[sel][:k]
            top_scores = util50[sel][:k]
            details = None
            if p_eng is not None:
                pe = p_eng[order][sel][:k]
                pw = pred_w[order][sel][:k]
                details = {"p_engage": pe, "pred_watch": pw}

        resp = self._response(
            list(zip(top.tolist(), top_scores.tolist(), strict=True)),
            details, lat, fallbacks, t.total(), arm_name, propensity)
        self._log_served(user_id, resp, ts)  # async decision log -> recs.served (OPE substrate)
        return resp

    # ---- stages ----
    def _retrieval_query(self, hist) -> np.ndarray:
        eng = self.hp.engaged_items(hist)[-self.s.max_len:]
        if len(eng) == 0:
            eng = hist["items"][-self.s.max_len:]
        h = torch.from_numpy(eng.astype(np.int64)).unsqueeze(0)
        ln = torch.tensor([len(eng)])
        hour = torch.tensor([int((hist["ts"][-1] % SECONDS_PER_DAY) // 3600)])
        with torch.no_grad():
            u = self.s.retriever.user_forward(h, ln, hour)
        return u.numpy().astype(np.float32)

    def _retrieve(self, q: np.ndarray, seen: set) -> tuple[np.ndarray, np.ndarray]:
        sc, idx = self.s.index.search(q, self.retrieve_n + len(seen))
        # faiss pads with -1 when fewer than k neighbors exist (index smaller than
        # retrieve_n); those must be dropped or they become out-of-range embedding ids.
        keep = [(int(i), float(s)) for i, s in zip(idx[0], sc[0], strict=True)
                if i >= 0 and i not in seen][: self.retrieve_n]
        cand = np.array([i for i, _ in keep], dtype=np.int64)
        scores = np.array([s for _, s in keep], dtype=np.float32)
        return cand, scores

    _W_MID = np.array([0.125, 0.375, 0.625, 0.875, 1.25, 1.75, 2.25, 2.75])

    def _bandit_rerank(self, user_id: int, hist, cand: np.ndarray, util: np.ndarray,
                       ts: int, retr_scores: np.ndarray):
        """Build context, ε-LinUCB selects a weight-preset arm (with propensity), greedy
        multi-objective re-rank produces the slate. Same context definition as the sim
        (bandit/context.py) — no train/serve skew."""
        from streamrank.bandit.context import build_context
        from streamrank.multiobjective.rerank import greedy_rerank

        hist_w = self._W_MID[np.clip(hist["wb"], 0, 7)]
        hist_cats = self.s.h_cat[hist["items"]]
        agg = self._user_agg(user_id, hist)
        x = build_context(hist_w, hist_cats, agg["n"], agg["eng_rate"], agg["mean_w"],
                          ts, retr_scores)
        x[1:] = (x[1:] - self.s.ctx_mu) / self.s.ctx_sd     # sim-parity normalization
        arm, prop = self.s.bandit.select(x)
        w = self.s.arm_weights[arm]
        emb = self.s.item_embeddings[cand]
        age = np.maximum(ts - self.s.h_first_seen[cand], 0).astype(np.float64) \
            / SECONDS_PER_DAY
        sel = greedy_rerank(util.astype(np.float64), emb, age, w["w_e"], w["w_d"], w["w_f"],
                            k=self.s.rerank_cfg["slate_k"],
                            halflife_days=self.s.rerank_cfg["freshness_halflife_days"])
        return sel, self.s.bandit.arms[arm], float(prop)

    def _user_agg(self, user_id: int, hist) -> dict:
        """User aggregates for the context: Redis agg if present, else derived from the
        merged history window (keeps the funnel working without the streaming consumer)."""
        if self.s.components.get("redis"):
            try:
                r = self.s.redis.hgetall(f"u:{user_id}:agg")
            except Exception:
                r = None
            if r:
                cnt = float(r.get(b"cnt", 1) or 1)
                return {"n": int(cnt),
                        "eng_rate": float(r.get(b"engaged", 0) or 0) / max(cnt, 1),
                        "mean_w": float(r.get(b"w_sum", 0) or 0) / max(cnt, 1)}
        return {"n": len(hist["items"]),
                "eng_rate": float((hist["wb"] >= 4).mean()),
                "mean_w": float(self._W_MID[np.clip(hist["wb"], 0, 7)].mean())}

    def _rank(self, hist, cand: np.ndarray, ts: int):
        items = hist["items"][-self.s.max_len:]
        wb = hist["wb"][-self.s.max_len:]
        hts = hist["ts"][-self.s.max_len:]
        L = self.s.max_len
        pad = self.s.pad_idx
        hi = np.full(L, pad, np.int64)
        hi[: len(items)] = items
        hw = np.zeros(L, np.int64)
        hw[: len(wb)] = wb
        dt = np.zeros(L, np.int64)
        dtv = np.digitize(np.maximum(ts - hts, 0), self.s.dt_edges)
        dt[: len(dtv)] = dtv
        lens = np.array([len(items)])
        with torch.no_grad():
            u = self.s.encoder(torch.from_numpy(hi).unsqueeze(0),
                               torch.from_numpy(hw).unsqueeze(0),
                               torch.from_numpy(dt).unsqueeze(0),
                               torch.from_numpy(lens))
            u = u.expand(len(cand), -1).contiguous()
            scal = self._head_scalars(cand, ts)
            el, ql = self.s.head(u, torch.from_numpy(cand),
                                 torch.from_numpy(self.s.h_cat[cand]),
                                 torch.from_numpy(self.s.h_decile[cand]), scal)
        p = torch.sigmoid(el).numpy()
        sm = torch.softmax(ql, dim=-1).numpy()
        ew = sm @ self.s.qw_mid
        util = self.s.alpha * p + self.s.beta * ew
        return util, p, ew

    def _head_scalars(self, cand: np.ndarray, ts: int) -> torch.Tensor:
        age = np.maximum(ts - self.s.h_first_seen[cand], 0).astype(np.float32) / SECONDS_PER_DAY
        # affinity for a cold funnel user defaults to 0; Phase 3 online features refine this
        aff = np.zeros(len(cand), np.float32)
        scal = np.stack([self.s.h_log_pop[cand], self.s.h_eng_rate[cand],
                         np.log1p(age), aff], axis=1)
        return torch.from_numpy(scal)

    def _popularity_topk(self, k: int, exclude: set | None = None) -> np.ndarray:
        order = np.argsort(-self.s.h_log_pop)
        if exclude:
            order = np.array([i for i in order if i not in exclude])
        return order[:k].astype(np.int64)

    def _response(self, items, details, lat, fallbacks, total_ms,
                  arm_name=None, propensity=None):
        lat["total"] = round(total_ms, 3)
        out = []
        for i, (item_id, score) in enumerate(
            items if isinstance(items[0], tuple) else [(x, 0.0) for x in items]
        ):
            entry = {"item_id": str(item_id), "score": float(score)}
            if details is not None:
                entry["reason"] = (f"p_engage={details['p_engage'][i]:.3f}, "
                                   f"pred_watch_q={details['pred_watch'][i]:.3f}")
            out.append(entry)
        reranker = (f"multiobj+linucb:{arm_name}" if arm_name
                    else "topk-utility")
        policy = {
            "retriever": self.s.space_id,
            "ranker": f"seqrank-{self.s.rank_meta.get('run', '?')}",
            "reranker": reranker,
            "fallbacks": fallbacks,
        }
        if arm_name is not None:
            policy["bandit_arm"] = arm_name
            policy["propensity"] = round(propensity, 4)
        return {
            "items": out,
            "stage_latencies_ms": {k: round(v, 3) for k, v in lat.items()},
            "policy": policy,
        }

    def _log_served(self, user_id: int, resp: dict, ts: int) -> None:
        """Async decision log -> recs.served (plan §7 schema): slate + scores + bandit_arm
        + PROPENSITY + stage latencies. This is the substrate for online OPE — without the
        propensity logged AT decision time, the Phase 4 estimators cannot run on live
        traffic. Never on the request path; best-effort (drops on any error)."""
        producer = getattr(self.s, "producer", None)
        if producer is None:
            return
        try:
            import json
            import uuid
            pol = resp["policy"]
            rec = {
                "rec_id": str(uuid.uuid4()), "user_id": str(user_id), "ts": int(ts),
                "items": [{"item_id": it["item_id"], "position": i,
                           "score_utility": it["score"]}
                          for i, it in enumerate(resp["items"])],
                "policy": {k: pol[k] for k in ("retriever", "ranker", "reranker")},
                "bandit_arm": pol.get("bandit_arm"),
                "propensity": pol.get("propensity"),
                "stage_latencies_ms": resp["stage_latencies_ms"],
            }
            producer.produce("recs.served", key=str(user_id), value=json.dumps(rec).encode())
            producer.poll(0)
        except Exception:
            pass


class _Timer:
    def __init__(self):
        self._t0 = time.perf_counter()

    def total(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    def stage(self, lat: dict, name: str):
        return _Stage(lat, name)


class _Stage:
    def __init__(self, lat, name):
        self.lat, self.name = lat, name

    def __enter__(self):
        self._s = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.lat[self.name] = round((time.perf_counter() - self._s) * 1000, 3)
