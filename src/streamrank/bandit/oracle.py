"""Reward oracle from KuaiRec's ~fully-observed small matrix (plan A3, §10.3).

The small matrix records watch_ratio for ~99.6% of (user, item) pairs over 1,411 users x
3,327 items — so the TRUE reward of any slate over that support is computable, which is
what lets this project validate its OPE estimators against ground truth instead of just
reporting them. Missing cells are excluded from a slate's reward mean (never imputed as
zero — that would bias against exploratory policies, which visit unobserved cells more
often by construction); per-slate coverage is tracked and reported.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from streamrank.config import load_config, processed_dir


class RewardOracle:
    def __init__(self, matrix: np.ndarray, user_ids: np.ndarray, item_ids: np.ndarray):
        self.matrix = matrix                      # (U, I) w_clip, NaN = unobserved
        self.user_ids = user_ids                  # oracle row -> global user id
        self.item_ids = item_ids                  # oracle col -> global item id
        self.user_pos = {int(u): i for i, u in enumerate(user_ids)}
        self.item_pos = {int(v): j for j, v in enumerate(item_ids)}
        self.density = float(np.isfinite(matrix).mean())

    @classmethod
    def load(cls, data_cfg: str = "config/data.yaml") -> RewardOracle:
        proc = processed_dir(load_config(data_cfg))
        df = pl.read_parquet(proc / "small_matrix.parquet").select(
            "user_id", "item_id", "watch_ratio"
        )
        # duplicate (user, item) rows (repeat exposures): keep the MEAN watch ratio
        df = df.group_by(["user_id", "item_id"]).agg(pl.col("watch_ratio").mean())
        users = np.sort(df["user_id"].unique().to_numpy())
        items = np.sort(df["item_id"].unique().to_numpy())
        upos = {int(u): i for i, u in enumerate(users)}
        ipos = {int(v): j for j, v in enumerate(items)}
        m = np.full((len(users), len(items)), np.nan, dtype=np.float32)
        u_idx = np.fromiter((upos[int(u)] for u in df["user_id"].to_numpy()),
                            dtype=np.int64, count=df.height)
        i_idx = np.fromiter((ipos[int(v)] for v in df["item_id"].to_numpy()),
                            dtype=np.int64, count=df.height)
        m[u_idx, i_idx] = np.clip(df["watch_ratio"].to_numpy(), 0.0, 3.0)
        return cls(m, users, items)

    def slate_reward(self, user_id: int, slate_items: np.ndarray) -> tuple[float, float]:
        """(mean w_clip over observed cells, coverage). NaN reward if nothing observed."""
        row = self.user_pos.get(int(user_id))
        if row is None:
            return float("nan"), 0.0
        cols = [self.item_pos[int(i)] for i in slate_items if int(i) in self.item_pos]
        if not cols:
            return float("nan"), 0.0
        vals = self.matrix[row, cols]
        ok = np.isfinite(vals)
        cov = float(ok.mean()) * len(cols) / len(slate_items)
        if not ok.any():
            return float("nan"), cov
        return float(vals[ok].mean()), cov
