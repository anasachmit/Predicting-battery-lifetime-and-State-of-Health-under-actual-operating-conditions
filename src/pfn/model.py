"""BatteryPFN: a small set transformer that returns SOH quantiles.

* No positional encoding: context points are an unordered set, the cycle is a feature.
* Queries carry (temperature, C-rate, cycle) and never SOH, so nothing needs masking.
* Seven quantiles, monotone by construction, trained with the pinball loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

QUANTILES = (0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95)


class TransformerBlock(nn.Module):
    """Pre-norm self-attention block."""

    def __init__(self, d: int, n_heads: int, ff_mult: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff_mult * d), nn.GELU(), nn.Linear(ff_mult * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.ff(self.norm2(x))


class BatteryPFN(nn.Module):
    def __init__(self, d_model: int = 256, n_layers: int = 4, n_heads: int = 8, ff_mult: int = 4,
                 quantiles: tuple = QUANTILES) -> None:
        super().__init__()
        self.quantiles = tuple(quantiles)
        self.d_model = d_model
        # a context point has 4 features (SOH included), a query only 3
        self.context_encoder = nn.Sequential(nn.Linear(4, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.query_encoder = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.token_type = nn.Parameter(torch.zeros(2, d_model))      # context / query
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, ff_mult) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, len(self.quantiles))
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=0.02)

    def decode(self, tokens: list[torch.Tensor], n_query: int) -> torch.Tensor:
        """Run the blocks and read the last ``n_query`` tokens as quantiles."""
        z = torch.cat(tokens, dim=1)
        for block in self.blocks:
            z = block(z)
        raw = self.head(self.norm_out(z[:, -n_query:]))
        steps = F.softplus(raw[..., 1:])                             # positive: quantiles cannot cross
        return torch.cat([raw[..., :1], raw[..., :1] + torch.cumsum(steps, -1)], -1)


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, quantiles: tuple = QUANTILES) -> torch.Tensor:
    """``pred`` (B, Nq, n_quantiles), ``target`` (B, Nq)."""
    tau = torch.tensor(quantiles, dtype=pred.dtype, device=pred.device)
    e = target.unsqueeze(-1) - pred
    return torch.maximum(tau * e, (tau - 1.0) * e).mean()
