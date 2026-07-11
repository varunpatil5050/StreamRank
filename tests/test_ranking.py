"""SeqRank model + AUC + featurizer tests."""

import numpy as np
import pytest
import torch

from streamrank.config import load_config
from streamrank.ranking.model import SeqRank
from streamrank.ranking.train_seqrank import auc, gather_history


@pytest.fixture()
def cfg():
    return load_config("config/ranking.yaml")


def _model(cfg, mode="transformer", n_items=200, n_cats=8):
    torch.manual_seed(0)
    return SeqRank(n_items, n_cats, cfg, mode=mode), n_items, n_cats


def test_encoder_output_shape_both_modes(cfg):
    for mode in ("transformer", "mean"):
        m, n, _ = _model(cfg, mode)
        B, L = 4, cfg["model"]["max_len"]
        items = torch.randint(0, n, (B, L))
        wb = torch.randint(0, 8, (B, L))
        dt = torch.randint(0, 16, (B, L))
        lens = torch.randint(1, L + 1, (B,))
        u = m.encoder(items, wb, dt, lens)
        assert u.shape == (B, cfg["model"]["d_model"])
        assert torch.isfinite(u).all()


def test_causal_encoder_ignores_future(cfg):
    """Transformer with causal mask + last-valid-token readout: appending events AFTER the
    last valid position must not change the state at that position."""
    m, n, _ = _model(cfg, "transformer")
    m.eval()
    L = cfg["model"]["max_len"]
    items = torch.randint(0, n, (1, L))
    wb = torch.zeros(1, L, dtype=torch.long)
    dt = torch.zeros(1, L, dtype=torch.long)
    lens = torch.tensor([3])  # only first 3 valid
    with torch.no_grad():
        u1 = m.encoder(items.clone(), wb, dt, lens)
        items2 = items.clone()
        items2[0, 3:] = torch.randint(0, n, (L - 3,))  # change "future" positions
        u2 = m.encoder(items2, wb, dt, lens)
    assert torch.allclose(u1, u2, atol=1e-5)


def test_head_shapes_and_utility(cfg):
    m, n, nc = _model(cfg)
    B = 6
    u = torch.randn(B, cfg["model"]["d_model"])
    items = torch.randint(0, n, (B,))
    cats = torch.randint(0, nc, (B,))
    dec = torch.randint(0, 10, (B,))
    scal = torch.randn(B, 4)
    el, ql = m.head(u, items, cats, dec, scal)
    assert el.shape == (B,)
    assert ql.shape == (B, cfg["model"]["qw_buckets"])
    util = m.head.utility(el, ql, 1.0, 0.5)
    assert util.shape == (B,) and torch.isfinite(util).all()


def test_head_item_embedding_is_seqranks_own(cfg):
    """Plan §5.2: head must share the ENCODER's item table, never an external one —
    guarantees one item space inside SeqRank."""
    m, _, _ = _model(cfg)
    assert m.head.item_emb is m.encoder.item_emb


def test_auc_matches_known_values():
    # perfect separation -> 1.0
    assert auc(np.array([0.1, 0.2, 0.9, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(1.0)
    # inverted -> 0.0
    assert auc(np.array([0.9, 0.8, 0.1, 0.2]), np.array([0, 0, 1, 1])) == pytest.approx(0.0)
    # ties average -> 0.5
    assert auc(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0, 1, 0, 1])) == pytest.approx(0.5)


def test_gather_history_strictly_past_alignment():
    view = {
        "p_items": np.array([10, 11, 12, 20, 21], dtype=np.int32),
        "p_wb": np.array([4, 0, 5, 4, 0], dtype=np.int8),
        "p_ts": np.array([100, 200, 300, 150, 250], dtype=np.int64),
    }
    # one impression: history = indices [0,3) (items 10,11,12) at eval ts 350
    items, wb, dtb, lens = gather_history(
        view, "p", np.array([0]), np.array([3]), np.array([350]),
        max_h=5, pad=999, dt_edges=np.array([60, 120, 300]),
    )
    assert items[0, :3].tolist() == [10, 11, 12]
    assert items[0, 3] == 999  # padded
    assert lens[0] == 3
    # dt = 350 - [100,200,300] = [250,150,50] -> digitize by [60,120,300] = [2,2,0]
    assert dtb[0, :3].tolist() == [2, 2, 0]
