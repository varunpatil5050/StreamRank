"""Two-tower retriever (plan §4.1). One architecture, owned deeply.

- Item tower: id emb (d) ++ category emb ++ duration-decile emb -> MLP -> L2-norm (d)
- User tower: masked mean-pool of history item-id embs (SHARED item table) ++ hour emb
  -> MLP -> L2-norm (d)
- Score = cosine / temperature (normalization makes dot = cosine)

Pooling, not attention, here: the sequence-depth budget is spent in the ranker (SeqRank);
retrieval needs a cheap, cacheable user vector (writeup line).
"""

import torch
import torch.nn.functional as F
from torch import nn


class TwoTower(nn.Module):
    def __init__(
        self,
        n_items: int,
        n_cats: int,
        n_deciles: int = 10,
        d: int = 64,
        d_cat: int = 16,
        d_decile: int = 8,
        d_hour: int = 8,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.d = d
        # +1 row = padding index for history (masked out of the mean anyway; keeps ids clean)
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=n_items)
        self.cat_emb = nn.Embedding(n_cats, d_cat)
        self.decile_emb = nn.Embedding(n_deciles, d_decile)
        self.hour_emb = nn.Embedding(24, d_hour)
        self.item_mlp = nn.Sequential(
            nn.Linear(d + d_cat + d_decile, hidden), nn.ReLU(), nn.Linear(hidden, d)
        )
        self.user_mlp = nn.Sequential(
            nn.Linear(d + d_hour, hidden), nn.ReLU(), nn.Linear(hidden, d)
        )
        self.pad_idx = n_items

    def item_forward(
        self, item_ids: torch.Tensor, cat_ids: torch.Tensor, decile_ids: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat(
            [self.item_emb(item_ids), self.cat_emb(cat_ids), self.decile_emb(decile_ids)],
            dim=-1,
        )
        return F.normalize(self.item_mlp(x), dim=-1)

    def user_forward(
        self, hist: torch.Tensor, hist_len: torch.Tensor, hour: torch.Tensor
    ) -> torch.Tensor:
        """hist: (B, L) padded with pad_idx; hist_len: (B,); hour: (B,)."""
        emb = self.item_emb(hist)                       # (B, L, d); pad rows are zero
        mask = (hist != self.pad_idx).unsqueeze(-1)     # (B, L, 1)
        summed = (emb * mask).sum(dim=1)
        pooled = summed / hist_len.clamp(min=1).unsqueeze(-1)
        x = torch.cat([pooled, self.hour_emb(hour)], dim=-1)
        return F.normalize(self.user_mlp(x), dim=-1)


def in_batch_loss(
    user_emb: torch.Tensor,
    pos_emb: torch.Tensor,
    pos_ids: torch.Tensor,
    temperature: float,
    log_q: torch.Tensor | None = None,
    hard_emb: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sampled softmax over in-batch negatives (plan §4.2).

    - log-Q correction: subtract log q̂(j) from column j — in-batch negatives arrive
      ∝ popularity; uncorrected, the model learns to suppress popular items.
    - Duplicate-positive masking: if items i and j in the batch are the same item,
      column j is a FALSE negative for row i — masked to -inf (diagonal kept).
    - Hard negatives (B, H, d): appended to the denominator without log-Q (their
      sampling law is the miner, not popularity — documented in the writeup).
    """
    logits = (user_emb @ pos_emb.T) / temperature       # (B, B)
    if log_q is not None:
        logits = logits - log_q.unsqueeze(0)            # broadcast over rows
    dup = pos_ids.unsqueeze(0) == pos_ids.unsqueeze(1)  # (B, B) same-item pairs
    eye = torch.eye(len(pos_ids), dtype=torch.bool, device=pos_ids.device)
    logits = logits.masked_fill(dup & ~eye, float("-inf"))
    if hard_emb is not None:
        hard_logits = torch.einsum("bd,bhd->bh", user_emb, hard_emb) / temperature
        logits = torch.cat([logits, hard_logits], dim=1)  # (B, B+H)
    labels = torch.arange(len(pos_ids), device=user_emb.device)
    return F.cross_entropy(logits, labels)
