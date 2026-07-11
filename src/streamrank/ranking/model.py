"""SeqRank — sequential multi-task ranker (plan §5). The one owned ranking architecture.

Encoder: last L=50 events, token = [item emb 64 ∥ watch-bucket emb 8 ∥ Δt-bucket emb 8]
→ linear to d_model=128 → 2-layer causal transformer (4 heads, FFN 256) + learned positions
→ final-valid-token state = the session embedding `u`. K1 ablation swaps the transformer
for a masked mean-pool over the same token projections (is the transformer earning its
latency?).

Head (the serving trick — encoder ×1 per request, head ×500):
x_c = [u→64 ∥ e_c ∥ u⊙e_c ∥ u·e_c ∥ cat emb ∥ decile emb ∥ scalars(log_pop, eng_rate,
log_age_days, affinity)] → MLP [256→128] → two heads:
  p_engage (BCE vs engaged)  and  P(q_w bucket) (CE vs duration-debiased watch quantile).
Fused utility U = α·p_engage + β·E[q_w], (α,β) swept on val NDCG@10.

`e_c` is SeqRank's OWN item table — the retrieval space never enters except as a scalar
feature (plan §5.2: avoid coupling ranker quality to retriever redeploys).
"""

import torch
import torch.nn.functional as F
from torch import nn

N_SCALARS = 4  # log_pop, eng_rate_i, log_age_days, affinity


class _CausalBlock(nn.Module):
    """Pre-norm causal transformer block on the SDPA fast path.

    Why not nn.TransformerEncoderLayer: passing BOTH a causal mask and a padding mask
    disables the fused-attention fast path (225 ms/step on MPS, profiled). With
    right-padded sequences + causal attention + last-valid-token readout, the padding
    mask is mathematically unnecessary — a valid position can never attend to a later
    pad position — so this block uses pure `is_causal=True` SDPA (1.7x faster; the
    causality unit test pins the equivalence)."""

    def __init__(self, d_model: int, n_heads: int, ffn: int, dropout: float):
        super().__init__()
        self.h = n_heads
        self.n1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.n2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, ffn)
        self.ff2 = nn.Linear(ffn, d_model)
        self.drop = nn.Dropout(dropout)
        self.attn_dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.h, D // self.h).transpose(1, 2)
        k = k.view(B, L, self.h, D // self.h).transpose(1, 2)
        v = v.view(B, L, self.h, D // self.h).transpose(1, 2)
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, L, D)))
        return x + self.drop(self.ff2(F.relu(self.ff1(self.n2(x)))))


class SeqRankEncoder(nn.Module):
    def __init__(self, n_items: int, d_item=64, d_w=8, d_dt=8, d_model=128,
                 n_layers=2, n_heads=4, ffn=256, dropout=0.2, max_len=50,
                 n_w_buckets=8, n_dt_buckets=16, mode: str = "transformer"):
        super().__init__()
        assert mode in ("transformer", "mean")
        self.mode = mode
        self.pad_idx = n_items
        self.item_emb = nn.Embedding(n_items + 1, d_item, padding_idx=n_items)
        self.w_emb = nn.Embedding(n_w_buckets, d_w)
        self.dt_emb = nn.Embedding(n_dt_buckets, d_dt)
        self.proj = nn.Linear(d_item + d_w + d_dt, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        if mode == "transformer":
            self.blocks = nn.ModuleList(
                [_CausalBlock(d_model, n_heads, ffn, dropout) for _ in range(n_layers)]
            )
        self.norm = nn.LayerNorm(d_model)
        self.max_len = max_len
        self.d_model = d_model

    def forward(self, items: torch.Tensor, wb: torch.Tensor, dtb: torch.Tensor,
                lens: torch.Tensor) -> torch.Tensor:
        """items/wb/dtb: (B, L) left-aligned, right-padded; lens: (B,). Returns (B, d_model)."""
        x = torch.cat([self.item_emb(items), self.w_emb(wb), self.dt_emb(dtb)], dim=-1)
        x = self.proj(x)
        L = items.shape[1]
        if self.mode == "mean":
            pad_mask = items == self.pad_idx  # (B, L) True = pad
            m = (~pad_mask).unsqueeze(-1).float()
            u = (x * m).sum(1) / lens.clamp(min=1).unsqueeze(-1).float()
            return self.norm(u)
        x = x + self.pos(torch.arange(L, device=items.device)).unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        last = (lens.clamp(min=1) - 1).long()
        u = x[torch.arange(items.shape[0], device=items.device), last]
        return self.norm(u)


class SeqRankHead(nn.Module):
    def __init__(self, n_items: int, n_cats: int, n_deciles=10, d_item=64, d_model=128,
                 d_cat=16, d_decile=8, hidden=(256, 128), qw_buckets=10,
                 item_emb: nn.Embedding | None = None):
        super().__init__()
        # e_c: share the encoder's item table by default (one item space inside SeqRank)
        self.item_emb = item_emb if item_emb is not None else nn.Embedding(n_items + 1, d_item)
        self.cat_emb = nn.Embedding(n_cats, d_cat)
        self.decile_emb = nn.Embedding(n_deciles, d_decile)
        self.u_proj = nn.Linear(d_model, d_item)
        d_in = d_item * 3 + 1 + d_cat + d_decile + N_SCALARS
        h1, h2 = hidden
        self.mlp = nn.Sequential(nn.Linear(d_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU())
        self.engage = nn.Linear(h2, 1)
        self.qw = nn.Linear(h2, qw_buckets)
        self.register_buffer(
            "qw_mid", (torch.arange(qw_buckets).float() + 0.5) / qw_buckets
        )

    def forward(self, u: torch.Tensor, items: torch.Tensor, cats: torch.Tensor,
                deciles: torch.Tensor, scalars: torch.Tensor):
        """u: (B, d_model); items/cats/deciles: (B,); scalars: (B, N_SCALARS).
        Returns (engage_logit (B,), qw_logits (B, K))."""
        u64 = self.u_proj(u)
        e = self.item_emb(items)
        dot = (u64 * e).sum(-1, keepdim=True)
        x = torch.cat([u64, e, u64 * e, dot, self.cat_emb(cats),
                       self.decile_emb(deciles), scalars], dim=-1)
        h = self.mlp(x)
        return self.engage(h).squeeze(-1), self.qw(h)

    def utility(self, engage_logit: torch.Tensor, qw_logits: torch.Tensor,
                alpha: float, beta: float) -> torch.Tensor:
        p = torch.sigmoid(engage_logit)
        ew = (F.softmax(qw_logits, dim=-1) * self.qw_mid).sum(-1)
        return alpha * p + beta * ew


class SeqRank(nn.Module):
    """Encoder + head. Multi-task loss L = λ1·BCE(engaged) + λ2·CE(q_w bucket)."""

    def __init__(self, n_items: int, n_cats: int, cfg: dict, mode: str = "transformer"):
        super().__init__()
        m = cfg["model"]
        self.encoder = SeqRankEncoder(
            n_items, d_item=m["d_item"], d_w=m["d_wbucket"], d_dt=m["d_dt"],
            d_model=m["d_model"], n_layers=m["n_layers"], n_heads=m["n_heads"],
            ffn=m["ffn"], dropout=m["dropout"], max_len=m["max_len"],
            n_w_buckets=len(cfg["buckets"]["w_edges"]) + 1,
            n_dt_buckets=len(cfg["buckets"]["dt_edges"]) + 1, mode=mode,
        )
        self.head = SeqRankHead(
            n_items, n_cats, d_item=m["d_item"], d_model=m["d_model"], d_cat=m["d_cat"],
            d_decile=m["d_decile"], hidden=tuple(m["head_hidden"]),
            qw_buckets=m["qw_buckets"], item_emb=self.encoder.item_emb,
        )

    def losses(self, engage_logit, qw_logits, engaged, qw_bucket):
        bce = F.binary_cross_entropy_with_logits(engage_logit, engaged.float())
        ce = F.cross_entropy(qw_logits, qw_bucket.long())
        return bce, ce
