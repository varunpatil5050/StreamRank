"""User history provider. Redis-first (populated by the Phase 3 consumer), falling back to
an in-memory snapshot of the train+val sequences so the funnel works today (plan §8.2).

Redis list `u:{uid}:seq` holds newest-first "item:ts:wclip" entries (Phase 3 writes these);
the in-memory snapshot holds the same fields from the offline trainval view. The funnel is
agnostic to which source answered — only the `source` flag differs, surfaced in the response.
"""

from __future__ import annotations

import numpy as np


class HistoryProvider:
    def __init__(self, state, w_engaged_bucket: int = 4):
        fdir = _rank_features_dir(state)
        seqs = np.load(fdir / "sequences.npz")
        self.users = seqs["trainval_users"]
        self.offsets = seqs["trainval_offsets"]
        self.items = seqs["trainval_items"]
        self.ts = seqs["trainval_ts"]
        self.wb = seqs["trainval_wb"]
        self.upos = {int(u): k for k, u in enumerate(self.users)}
        self.w_engaged_bucket = w_engaged_bucket  # wb >= this => engaged (w_clip >= 1.0)
        self.state = state

    def get(self, user_id: int, max_len: int) -> dict | None:
        """Return newest-last arrays {items, ts, wb, source} or None if the user is unknown."""
        r = self._from_redis(user_id, max_len)
        if r is not None:
            return r
        k = self.upos.get(int(user_id))
        if k is None:
            return None
        s, e = self.offsets[k], self.offsets[k + 1]
        s = max(s, e - max_len)
        return {"items": self.items[s:e].astype(np.int64),
                "ts": self.ts[s:e].astype(np.int64),
                "wb": self.wb[s:e].astype(np.int64), "source": "batch"}

    def _from_redis(self, user_id: int, max_len: int) -> dict | None:
        if not self.state.components.get("redis"):
            return None
        try:
            raw = self.state.redis.lrange(f"u:{user_id}:seq", 0, max_len - 1)
        except Exception:
            return None
        if not raw:
            return None
        items, ts, wb = [], [], []
        for entry in reversed(raw):  # stored newest-first -> want newest-last
            it, t, w = entry.decode().split(":")
            items.append(int(it))
            ts.append(int(t))
            wb.append(int(np.digitize(min(float(w), 3.0), self.state.w_edges)))
        return {"items": np.array(items), "ts": np.array(ts),
                "wb": np.array(wb), "source": "online"}

    def engaged_items(self, hist: dict) -> np.ndarray:
        return hist["items"][hist["wb"] >= self.w_engaged_bucket]


def _rank_features_dir(state):
    from pathlib import Path
    return Path(state.rcfg["paths"]["features_dir"])
