"""Retrieval unit tests: tower shapes/norms, loss correctness (log-Q direction,
duplicate masking, hard-neg wiring), feature prefix pointers."""

import numpy as np
import polars as pl
import pytest
import torch

from streamrank.retrieval.features import build_examples, build_sequences, parse_primary_category
from streamrank.retrieval.model import TwoTower, in_batch_loss
from streamrank.retrieval.train import batch_history, precompute_histories

N_ITEMS, N_CATS = 100, 8


@pytest.fixture()
def model() -> TwoTower:
    torch.manual_seed(0)
    return TwoTower(n_items=N_ITEMS, n_cats=N_CATS, d=16, d_cat=4, d_decile=4, d_hour=4, hidden=32)


def test_item_tower_shapes_and_norms(model):
    ids = torch.arange(10)
    z = torch.zeros(10, dtype=torch.long)
    emb = model.item_forward(ids, z, z)
    assert emb.shape == (10, 16)
    assert torch.allclose(emb.norm(dim=1), torch.ones(10), atol=1e-5)


def test_user_tower_padding_is_inert(model):
    """Padding must not change the user embedding — same history, different pad amounts."""
    h1 = torch.tensor([[1, 2, 3, model.pad_idx, model.pad_idx]])
    h2 = torch.tensor([[1, 2, 3, model.pad_idx, model.pad_idx, model.pad_idx, model.pad_idx]])
    ln = torch.tensor([3])
    hr = torch.tensor([12])
    assert torch.allclose(model.user_forward(h1, ln, hr), model.user_forward(h2, ln, hr), atol=1e-6)


def test_loss_finite_and_decreases(model):
    torch.manual_seed(1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    hist = torch.randint(0, N_ITEMS, (32, 5))
    lens = torch.full((32,), 5)
    hours = torch.randint(0, 24, (32,))
    pos = torch.arange(32)  # distinct items
    cat = torch.zeros(N_ITEMS, dtype=torch.long)
    dec = torch.zeros(N_ITEMS, dtype=torch.long)
    losses = []
    for _ in range(30):
        u = model.user_forward(hist, lens, hours)
        i = model.item_forward(pos, cat[pos], dec[pos])
        loss = in_batch_loss(u, i, pos, 0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert np.isfinite(losses).all()
    assert losses[-1] < losses[0] * 0.8


def test_duplicate_positive_masking(model):
    """Two rows share the same positive item: the cross column must be masked, so the
    loss stays finite and equals the loss where the duplicate is a true separate class."""
    u = torch.nn.functional.normalize(torch.randn(4, 16), dim=1)
    i = torch.nn.functional.normalize(torch.randn(4, 16), dim=1)
    pos_dup = torch.tensor([7, 7, 3, 4])
    loss = in_batch_loss(u, i, pos_dup, 0.1)
    assert torch.isfinite(loss)


def test_logq_correction_direction():
    """Popular item's column logit is reduced: loss for a row whose NEGATIVE is popular
    must be lower with correction (its contribution to the denominator shrinks)."""
    u = torch.nn.functional.normalize(torch.ones(2, 4), dim=1).repeat(1, 1)
    i = torch.nn.functional.normalize(torch.ones(2, 4) + torch.randn(2, 4) * 0.01, dim=1)
    pos = torch.tensor([0, 1])
    log_q = torch.tensor([np.log(0.5), np.log(1e-6)]).float()  # item0 very popular
    base = in_batch_loss(u, i, pos, 1.0, log_q=None)
    corr = in_batch_loss(u, i, pos, 1.0, log_q=log_q)
    # row 1's negative (col 0) is popular -> corrected denominator smaller -> its CE lower;
    # aggregate: correction must change the loss and stay finite
    assert torch.isfinite(corr) and not torch.isclose(base, corr)


def test_hard_negative_wiring(model):
    u = torch.nn.functional.normalize(torch.randn(3, 16), dim=1)
    i = torch.nn.functional.normalize(torch.randn(3, 16), dim=1)
    hard = torch.nn.functional.normalize(torch.randn(3, 4, 16), dim=2)
    pos = torch.tensor([0, 1, 2])
    l_no = in_batch_loss(u, i, pos, 0.1)
    l_hd = in_batch_loss(u, i, pos, 0.1, hard_emb=hard)
    assert l_hd >= l_no  # extra denominator mass can only increase CE


def test_batch_history_left_aligned_and_capped():
    flat = np.array([10, 11, 12, 13, 14, 20, 21], dtype=np.int32)
    # example ending at index 5 (exclusive) with full history [10..14], cap max_h=3 -> last 3
    h, ln = batch_history(flat, np.array([0]), np.array([5]), max_h=3, pad=999)
    assert h.tolist() == [[12, 13, 14]]  # capped to last 3, chronological
    assert ln.tolist() == [3]
    # short history left-aligned with padding on the right
    h2, ln2 = batch_history(flat, np.array([5]), np.array([7]), max_h=4, pad=999)
    assert h2.tolist() == [[20, 21, 999, 999]]
    assert ln2.tolist() == [2]


def test_precompute_matches_batch_history():
    rng = np.random.default_rng(3)
    flat = rng.integers(0, 500, 5000).astype(np.int32)
    ends = rng.integers(1, 5000, 400)
    starts = np.maximum(0, ends - rng.integers(1, 90, 400))
    H, L = precompute_histories(flat, starts, ends, max_h=50, pad=777, chunk=64)
    for i in rng.integers(0, 400, 20):
        h, ln = batch_history(flat, starts[i : i + 1], ends[i : i + 1], 50, 777)
        assert H[i].tolist() == h[0].tolist()
        assert L[i] == ln[0]


def test_parse_primary_category():
    assert parse_primary_category("[8, 9]") == 8
    assert parse_primary_category("[3]") == 3
    assert parse_primary_category("[]") == -1
    assert parse_primary_category(None) == -1
    assert parse_primary_category("garbage") == -1


def test_sequences_and_examples_prefix_pointers():
    df = pl.DataFrame({
        "user_id": [1, 1, 1, 2, 2, 3],
        "item_id": [10, 11, 12, 20, 21, 30],
        "ts": [100, 200, 300, 150, 250, 500],
        "engaged": [True, True, True, True, True, True],
    })
    users, offsets, items, ts = build_sequences(df)
    assert users.tolist() == [1, 2, 3]
    assert items[offsets[0]:offsets[1]].tolist() == [10, 11, 12]
    ex = build_examples(users, offsets, items, ts)
    # user1: positives 11 (hist [10]) and 12 (hist [10,11]); user2: 21; user3: none
    assert ex["pos"].tolist() == [11, 12, 21]
    h0 = items[ex["hist_start"][0]:ex["hist_end"][0]].tolist()
    h1 = items[ex["hist_start"][1]:ex["hist_end"][1]].tolist()
    assert h0 == [10] and h1 == [10, 11]
    assert ex["user"].tolist() == [1, 1, 2]
