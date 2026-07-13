"""Serving-layer tests: TorchScript exports round-trip against the eager model (the
validation deferred from the trace's check_trace=False), and the funnel contract shape.
Self-contained — builds a tiny model and exports to a temp dir, no trained artifacts needed.
"""

import numpy as np
import pytest
import torch

from streamrank.config import load_config
from streamrank.ranking.model import N_SCALARS, SeqRank


@pytest.fixture()
def cfg():
    c = load_config("config/ranking.yaml")
    c["model"]["max_len"] = 12  # small for speed
    return c


def test_torchscript_encoder_head_roundtrip(cfg, tmp_path):
    torch.manual_seed(0)
    n_items, n_cats = 100, 8
    model = SeqRank(n_items, n_cats, cfg, mode="transformer")
    model.eval()
    L, d = cfg["model"]["max_len"], cfg["model"]["d_model"]
    pad = model.encoder.pad_idx

    hist = torch.full((1, L), pad, dtype=torch.long)
    hist[0, 0] = 1
    enc_ex = (hist, torch.zeros(1, L, dtype=torch.long),
              torch.zeros(1, L, dtype=torch.long), torch.ones(1, dtype=torch.long))
    with torch.no_grad():
        enc_ts = torch.jit.trace(model.encoder, enc_ex, check_trace=False)
        head_ex = (torch.zeros(2, d), torch.zeros(2, dtype=torch.long),
                   torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long),
                   torch.zeros(2, N_SCALARS))
        head_ts = torch.jit.trace(model.head, head_ex, check_trace=False)

    # random realistic inputs; traced == eager within tolerance
    rng = np.random.default_rng(1)
    items = torch.from_numpy(rng.integers(0, n_items, (5, L)))
    wb = torch.from_numpy(rng.integers(0, 8, (5, L)))
    dt = torch.from_numpy(rng.integers(0, 16, (5, L)))
    lens = torch.from_numpy(rng.integers(1, L + 1, (5,)))
    with torch.no_grad():
        u_eager = model.encoder(items, wb, dt, lens)
        u_ts = enc_ts(items, wb, dt, lens)
    assert torch.allclose(u_eager, u_ts, atol=1e-5)

    cand = torch.from_numpy(rng.integers(0, n_items, (5,)))
    cats = torch.from_numpy(rng.integers(0, n_cats, (5,)))
    dec = torch.from_numpy(rng.integers(0, 10, (5,)))
    scal = torch.randn(5, N_SCALARS)
    with torch.no_grad():
        e1, q1 = model.head(u_eager, cand, cats, dec, scal)
        e2, q2 = head_ts(u_eager, cand, cats, dec, scal)
    assert torch.allclose(e1, e2, atol=1e-5)
    assert torch.allclose(q1, q2, atol=1e-5)


def test_cache_key_includes_model_version():
    """Cache key must carry model version so a model swap self-invalidates (plan §8.4)."""
    from streamrank.serving.app import _cache_key

    class S1:
        space_id = "twotower-d64"
        rank_meta = {"run": "main_mixneg"}

    class S2:
        space_id = "twotower-d64"
        rank_meta = {"run": "main"}      # different ranker version

    k1 = _cache_key(S1(), 42, 10)
    assert k1 == "cache:rec:42:10:twotower-d64:main_mixneg"
    assert _cache_key(S2(), 42, 10) != k1          # version change -> different key
    assert _cache_key(S1(), 42, 5) != k1           # k is part of the key


def test_exact_index_matches_bruteforce():
    from streamrank.serving.state import ExactIndex

    rng = np.random.default_rng(0)
    emb = rng.standard_normal((200, 16)).astype(np.float32)
    q = rng.standard_normal(16).astype(np.float32)
    scores, idx = ExactIndex(emb).search(q, 10)
    truth = np.argsort(-(emb @ q))[:10]
    assert idx[0].tolist() == truth.tolist()
    assert np.allclose(scores[0], (emb @ q)[truth])
    # k larger than the index clamps instead of padding with -1
    _, idx_all = ExactIndex(emb).search(q, 500)
    assert idx_all.shape[1] == 200


def test_funnel_response_contract(cfg, tmp_path, monkeypatch):
    """Funnel returns the §7 contract shape on a known user, with populated stage latencies."""
    from streamrank.serving.funnel import Funnel
    from streamrank.serving.state import ExactIndex

    # minimal fake state + history provider (no disk artifacts)
    class FakeState:
        def __init__(self):
            self.max_len = cfg["model"]["max_len"]
            self.n_items = 100
            self.pad_idx = 100
            n = 100
            torch.manual_seed(0)
            self.model = SeqRank(n, 8, cfg, mode="transformer").eval()
            self.encoder = self.model.encoder
            self.head = self.model.head
            self.alpha, self.beta = 1.0, 0.0
            self.dt_edges = np.asarray(cfg["buckets"]["dt_edges"])
            self.w_edges = np.asarray(cfg["buckets"]["w_edges"])
            self.qw_mid = (np.arange(cfg["model"]["qw_buckets"]) + 0.5) \
                / cfg["model"]["qw_buckets"]
            embs = np.random.default_rng(0).standard_normal((n, 64)).astype(np.float32)
            embs /= np.linalg.norm(embs, axis=1, keepdims=True)
            self.item_embeddings = embs
            self.index = ExactIndex(embs)
            self.retriever = _FakeRetriever()
            self.h_cat = np.zeros(n, np.int64)
            self.h_decile = np.zeros(n, np.int64)
            self.h_log_pop = np.random.default_rng(1).random(n).astype(np.float32)
            self.h_eng_rate = np.zeros(n, np.float32)
            self.h_first_seen = np.zeros(n, np.int64)
            self.space_id = "test"
            self.rank_meta = {"run": "test"}
            self.bandit = None            # topk-utility fallback path
            self.producer = None
            self.components = {"redis": False}

    class _FakeRetriever:
        def user_forward(self, h, ln, hour):
            v = torch.randn(h.shape[0], 64)
            return v / v.norm(dim=1, keepdim=True)

    class FakeHistory:
        def get(self, user_id, max_len):
            return {"items": np.arange(5, dtype=np.int64),
                    "ts": np.arange(5, dtype=np.int64) * 100,
                    "wb": np.array([4, 4, 0, 5, 4]), "source": "batch"}

        def engaged_items(self, hist):
            return hist["items"][hist["wb"] >= 4]

    funnel = Funnel(FakeState(), FakeHistory())
    resp = funnel.recommend(1, 1000, 10)
    assert set(resp) >= {"items", "stage_latencies_ms", "policy"}
    assert len(resp["items"]) == 10
    assert all({"item_id", "score"} <= set(it) for it in resp["items"])
    for stage in ("features", "retrieve", "rank", "rerank", "total"):
        assert stage in resp["stage_latencies_ms"]
    # fake has redis off -> the only expected fallback is batch-features (no ranker/index errors)
    assert resp["policy"]["fallbacks"] == ["redis_unavailable->batch_features"]


def test_funnel_bandit_rerank_logs_propensity(cfg):
    """With a bandit loaded, the re-rank stage selects an arm and the response policy
    carries bandit_arm + propensity (the online-OPE substrate)."""
    from streamrank.bandit.context import CONTEXT_DIM
    from streamrank.bandit.linucb import EpsGreedyLinUCB
    from streamrank.serving.funnel import Funnel
    from streamrank.serving.state import ExactIndex

    n = 80
    rng = np.random.default_rng(0)

    class S:
        max_len = cfg["model"]["max_len"]
        n_items = n
        pad_idx = n
        space_id = "t"
        rank_meta = {"run": "t"}
        producer = None
        components = {"redis": False}

    s = S()
    torch.manual_seed(0)
    model = SeqRank(n, 8, cfg, mode="transformer").eval()
    s.encoder, s.head = model.encoder, model.head
    s.alpha, s.beta = 1.0, 0.0
    s.dt_edges = np.asarray(cfg["buckets"]["dt_edges"])
    s.w_edges = np.asarray(cfg["buckets"]["w_edges"])
    s.qw_mid = (np.arange(cfg["model"]["qw_buckets"]) + 0.5) / cfg["model"]["qw_buckets"]
    emb = rng.standard_normal((n, 64)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    s.item_embeddings = emb
    s.index = ExactIndex(emb)

    class Retr:
        def user_forward(self, h, ln, hour):
            v = torch.randn(h.shape[0], 64)
            return v / v.norm(dim=1, keepdim=True)
    s.retriever = Retr()
    s.h_cat = np.zeros(n, np.int64)
    s.h_decile = np.zeros(n, np.int64)
    s.h_log_pop = rng.random(n).astype(np.float32)
    s.h_eng_rate = np.zeros(n, np.float32)
    s.h_first_seen = np.zeros(n, np.int64)
    s.bandit = EpsGreedyLinUCB(["engagement", "diverse", "fresh", "balanced"],
                               d=CONTEXT_DIM, seed=0)
    s.ctx_mu = np.zeros(CONTEXT_DIM - 1)
    s.ctx_sd = np.ones(CONTEXT_DIM - 1)
    s.arm_weights = [{"w_e": 1.0, "w_d": 0.0, "w_f": 0.0},
                     {"w_e": 1.0, "w_d": 0.4, "w_f": 0.0},
                     {"w_e": 1.0, "w_d": 0.0, "w_f": 0.3},
                     {"w_e": 1.0, "w_d": 0.2, "w_f": 0.1}]
    s.rerank_cfg = {"slate_k": 10, "freshness_halflife_days": 7.0}

    class H:
        def get(self, user_id, max_len):
            return {"items": np.arange(6, dtype=np.int64),
                    "ts": np.arange(6, dtype=np.int64) * 100,
                    "wb": np.array([4, 4, 0, 5, 4, 2]), "source": "batch"}

        def engaged_items(self, hist):
            return hist["items"][hist["wb"] >= 4]

    resp = Funnel(s, H()).recommend(1, 1000, 10)
    assert len(resp["items"]) == 10
    assert resp["policy"]["reranker"].startswith("multiobj+linucb:")
    assert resp["policy"]["bandit_arm"] in s.bandit.arms
    p = resp["policy"]["propensity"]
    # propensity law: eps/K + (1-eps)*1[greedy], eps=0.1 K=4 -> {0.025, 0.925}
    assert p == pytest.approx(0.025) or p == pytest.approx(0.925)


def test_funnel_cold_user_falls_back(cfg):
    """Unknown user (no history) must degrade to a popularity slate, not error (plan §8.2)."""
    from streamrank.serving.funnel import Funnel
    from streamrank.serving.state import ExactIndex

    class ColdState:
        max_len = cfg["model"]["max_len"]
        n_items = 50
        pad_idx = 50
        space_id = "t"
        rank_meta = {"run": "t"}
        bandit = None
        producer = None
        components = {"redis": False}
        h_log_pop = np.random.default_rng(0).random(50).astype(np.float32)
        h_first_seen = np.zeros(50, np.int64)
        index = ExactIndex(np.zeros((50, 64), dtype=np.float32))

    class NoHistory:
        def get(self, user_id, max_len):
            return None

    resp = Funnel(ColdState(), NoHistory()).recommend(999, 1000, 5)
    assert len(resp["items"]) == 5
    assert any("popularity" in f for f in resp["policy"]["fallbacks"])
