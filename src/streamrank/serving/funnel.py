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
                cand = self._retrieve(q, seen)
            except Exception:
                fallbacks.append("index_error->popularity")
                cand = self._popularity_topk(self.retrieve_n, exclude=set(hist["items"]))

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

        # ---- re-rank -> serve top-k (Phase 4 adds multi-objective + bandit) ----
        with t.stage(lat, "rerank"):
            top = cand[order][:k]
            top_scores = scores[order][:k]
            details = None
            if p_eng is not None:
                details = {"p_engage": p_eng[order][:k], "pred_watch": pred_w[order][:k]}

        return self._response(
            list(zip(top.tolist(), top_scores.tolist(), strict=True)),
            details, lat, fallbacks, t.total())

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

    def _retrieve(self, q: np.ndarray, seen: set) -> np.ndarray:
        _, idx = self.s.index.search(q, self.retrieve_n + len(seen))
        # faiss pads with -1 when fewer than k neighbors exist (index smaller than
        # retrieve_n); those must be dropped or they become out-of-range embedding ids.
        cand = [i for i in idx[0] if i >= 0 and i not in seen][: self.retrieve_n]
        return np.array(cand, dtype=np.int64)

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

    def _response(self, items, details, lat, fallbacks, total_ms):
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
        return {
            "items": out,
            "stage_latencies_ms": {k: round(v, 3) for k, v in lat.items()},
            "policy": {
                "retriever": self.s.space_id,
                "ranker": f"seqrank-{self.s.rank_meta.get('run', '?')}",
                "reranker": "topk-utility",  # Phase 4: multiobj+bandit
                "fallbacks": fallbacks,
            },
        }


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
