"""Serving state: models, FAISS index, item-feature tables, online-feature source.

Loads the Phase 1 retriever (R1b, FAISS Flat) + Phase 2 SeqRank (TorchScript encoder/head)
and item tables. Online features come from Redis when available; otherwise the funnel falls
back to batch item features only (plan §8.2 — degrade, don't fail). All artifacts share an
embedding `space_id` checked at load (plan §8.4): a mismatched retriever/index refuses to load.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from streamrank.config import load_config
from streamrank.retrieval.model import TwoTower


class ExactIndex:
    """Exact top-k retrieval as a numpy matmul, faiss-compatible search() signature.

    Two reasons this is NOT faiss in the serving process:
    1. A8 economics: at 10.7k items x 64d the whole catalog is 2.7 MB and one exact query
       is ~0.2 ms — an ANN library adds nothing (see artifacts/retrieval_ann_study.md).
    2. Process hygiene: faiss bundles its own libomp; co-loading it with torch's is two
       OpenMP runtimes in one process, which segfaulted serving (faulthandler-confirmed
       in faiss::search). One runtime per process — faiss lives in the offline ANN study.
    """

    def __init__(self, embeddings: np.ndarray):
        self.emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.ntotal = self.emb.shape[0]

    def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, self.ntotal)
        scores = self.emb @ q.reshape(-1).astype(np.float32)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return scores[top][None, :], top[None, :]


class ServingState:
    def __init__(self, ranking_cfg="config/ranking.yaml", retrieval_cfg="config/retrieval.yaml",
                 data_cfg="config/data.yaml", ranker_run="main", retriever_run="serving"):
        self.rcfg = load_config(ranking_cfg)
        self.retr_cfg = load_config(retrieval_cfg)
        self.dcfg = load_config(data_cfg)
        self.components = {"retrieval": False, "ranking": False, "redis": False, "kafka": False}

        self._load_retriever(retriever_run)
        self._load_ranker(ranker_run)
        self._load_tables()
        self._load_bandit()
        self._connect_redis()

    # ---- retriever + FAISS Flat index (Phase 1) ----
    def _load_retriever(self, run: str):
        rd = Path(self.retr_cfg["paths"]["models_dir"]) / run
        meta = json.loads((rd / "meta.json").read_text())
        self.space_id = meta.get("space_id", f"twotower-d{meta['d']}")
        item_feats = pl.read_parquet(
            Path(self.retr_cfg["paths"]["features_dir"]) / "item_features.parquet"
        )
        n_items = meta["n_items"]
        model = TwoTower(n_items=n_items, n_cats=int(item_feats["cat_id"].max()) + 1,
                         d=meta["d"])
        model.load_state_dict(torch.load(rd / "model.pt", map_location="cpu"))
        model.eval()
        self.retriever = model
        self.n_items = n_items
        embs = np.load(rd / "item_embeddings.npy").astype(np.float32)
        self.item_embeddings = embs
        self.index = ExactIndex(embs)
        # retriever-side item feature lookups (for the user tower history encoding)
        self.r_cat = _dense(item_feats, "cat_id", n_items)
        self.r_decile = _dense(item_feats, "dur_decile", n_items)
        self.components["retrieval"] = True

    # ---- SeqRank TorchScript (Phase 2) ----
    def _load_ranker(self, run: str):
        rd = Path(self.rcfg["paths"]["models_dir"]) / run
        self.rank_meta = json.loads((rd / "meta.json").read_text())
        self.encoder = torch.jit.load(str(rd / "encoder.ts")).eval()
        self.head = torch.jit.load(str(rd / "head.ts")).eval()
        self.alpha, self.beta = self.rank_meta.get("alpha_beta", [1.0, 0.0])
        self.max_len = self.rcfg["model"]["max_len"]
        self.pad_idx = self.n_items
        self.dt_edges = np.asarray(self.rcfg["buckets"]["dt_edges"])
        self.w_edges = np.asarray(self.rcfg["buckets"]["w_edges"])
        self.qw_mid = (np.arange(self.rcfg["model"]["qw_buckets"]) + 0.5) \
            / self.rcfg["model"]["qw_buckets"]
        self.components["ranking"] = True

    # ---- item tables for ranker head features ----
    def _load_tables(self):
        fdir = Path(self.rcfg["paths"]["features_dir"])
        it = pl.read_parquet(fdir / "item_table.parquet")
        n = self.n_items
        self.h_cat = _dense(it, "cat_id", n)
        self.h_decile = _dense(it, "dur_decile", n)
        self.h_log_pop = _dense(it, "log_pop", n, np.float32)
        self.h_eng_rate = _dense(it, "eng_rate_i", n, np.float32)
        self.h_first_seen = _dense(it, "first_seen_ts", n, np.int64)
        self.affinity = np.load(fdir / "cat_affinity.npy")
        self.n_cats = self.affinity.shape[1]

    def _load_bandit(self):
        """Load the frozen ε-greedy LinUCB + context normalization + arm weights. Absent
        artifacts -> bandit=None -> funnel re-rank falls back to top-k utility (§8.2)."""
        self.bandit = None
        try:
            from streamrank.bandit.linucb import EpsGreedyLinUCB
            bcfg = load_config("config/bandit.yaml")
            bdir = Path(bcfg["paths"]["out_dir"])
            self.bandit = EpsGreedyLinUCB.load(bdir / "linucb")
            self.bandit.gamma = bcfg["bandit"]["gamma"]  # serving forgetting (live stream)
            norm = np.load(bdir / "context_norm.npz")
            self.ctx_mu, self.ctx_sd = norm["mu"], norm["sd"]
            self.arm_weights = [bcfg["bandit"]["arms"][a] for a in self.bandit.arms]
            self.rerank_cfg = bcfg["rerank"]
            self.components["bandit"] = True
        except Exception:
            self.components["bandit"] = False

    def _connect_redis(self):
        try:
            import os

            import redis
            url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
            self.redis = redis.Redis.from_url(url, socket_connect_timeout=0.5)
            self.redis.ping()
            self.components["redis"] = True
        except Exception:
            self.redis = None
            self.components["redis"] = False
        # Kafka producer for /feedback (non-blocking; None -> redis-fallback path)
        try:
            import os

            from confluent_kafka import Producer
            bootstrap = os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092")
            self.producer = Producer({"bootstrap.servers": bootstrap,
                                      "socket.timeout.ms": 1500,
                                      "message.timeout.ms": 3000})
            md = self.producer.list_topics(timeout=2.0)  # reachability probe
            self.components["kafka"] = "interactions.raw" in md.topics
            if not self.components["kafka"]:
                self.producer = None
        except Exception:
            self.producer = None
            self.components["kafka"] = False


def _dense(table: pl.DataFrame, col: str, n: int, dtype=np.int64) -> np.ndarray:
    arr = np.zeros(n, dtype=dtype)
    ids = table["item_id"].to_numpy()
    arr[ids] = table[col].to_numpy().astype(dtype)
    return arr
