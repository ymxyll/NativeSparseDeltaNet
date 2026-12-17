"""Product-Key Memory (PKM) Router with L2-normalized codebooks and load balancing."""

from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_USE_COMPILE_ROUTER = os.environ.get("NSD_COMPILE_ROUTER", "0") == "1"


def _pkm_route_core_eager(
    tag: torch.Tensor,
    cr: torch.Tensor,
    cc: torch.Tensor,
    log_temp: torch.Tensor,
    k1: int,
    k2: int,
    d_half: int,
    k_sub_1: int,
    k_sub_2: int,
    k_out: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, G, _ = tag.shape
    t1, t2 = tag.split(d_half, dim=-1)
    t1 = F.normalize(t1.float(), p=2, dim=-1, eps=1e-3).to(tag.dtype)
    t2 = F.normalize(t2.float(), p=2, dim=-1, eps=1e-3).to(tag.dtype)

    cr_norm = F.normalize(cr.float(), p=2, dim=-1, eps=1e-3).to(tag.dtype)
    cc_norm = F.normalize(cc.float(), p=2, dim=-1, eps=1e-3).to(tag.dtype)

    temp = log_temp.float().clamp(-1.0, 2.5).exp().view(1, 1, G, 1)

    t1_g = t1.permute(2, 0, 1, 3).reshape(G, B * T, d_half)
    t2_g = t2.permute(2, 0, 1, 3).reshape(G, B * T, d_half)
    s1 = (
        torch.matmul(t1_g, cr_norm.transpose(-1, -2))
        .reshape(G, B, T, k1)
        .permute(1, 2, 0, 3)
        .float()
        * temp
    )
    s2 = (
        torch.matmul(t2_g, cc_norm.transpose(-1, -2))
        .reshape(G, B, T, k2)
        .permute(1, 2, 0, 3)
        .float()
        * temp
    )

    top_s1, idx1 = torch.topk(s1, k=k_sub_1, dim=-1, largest=True, sorted=False)
    top_s2, idx2 = torch.topk(s2, k=k_sub_2, dim=-1, largest=True, sorted=False)

    pair_scores = top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2)
    pair_flat = pair_scores.reshape(B, T, G, k_sub_1 * k_sub_2)
    top_scores, pair_idx = torch.topk(pair_flat, k=k_out, dim=-1, largest=True, sorted=True)

    sub_r = pair_idx // k_sub_2
    sub_c = pair_idx % k_sub_2
    row_idx = torch.gather(idx1, dim=-1, index=sub_r)
    col_idx = torch.gather(idx2, dim=-1, index=sub_c)
    slot_idx = (row_idx * k2 + col_idx).to(torch.int32)

    w = F.softmax(top_scores, dim=-1)
    gamma = (w * torch.rsqrt((w * w).sum(dim=-1, keepdim=True) + 1e-12)).to(tag.dtype)
    return slot_idx, gamma, s1, s2, row_idx, col_idx


_pkm_route_core_compiled = (
    torch.compile(_pkm_route_core_eager) if _USE_COMPILE_ROUTER else _pkm_route_core_eager
)


class PKMRouter(nn.Module):
    """Batched GPU Product-Key Memory router.

    Splits a routing key `tag` of shape `[B, T, G, tag_dim]` into two halves of
    size `tag_dim // 2`, scores against L2-normalized row/column codebooks
    `C_row [G, k1, d_half]` and `C_col [G, k2, d_half]`, selects exact global
    top-`topk` slots from the `k_sub x k_sub` candidate grid, and returns:
      - `slot_idx`: `int32` tensor `[B, T, G, topk]` in `[0, k1 * k2)`
      - `gamma`: L2-normalized positive routing weights `[B, T, G, topk]`
                 satisfying `sum_m gamma[m]^2 == 1`
      - `aux_loss`: scalar load-balancing auxiliary loss (0.0 in eval mode)
    """

    def __init__(
        self,
        num_groups: int,
        k1: int,
        k2: int,
        tag_dim: int,
        topk: int,
        temperature: float = 4.0,
        candidate_floor: int = 16,
        aux_loss_weight: float = 0.02,
    ) -> None:
        super().__init__()
        assert tag_dim % 2 == 0, f"tag_dim ({tag_dim}) must be even"
        assert topk <= k1 * k2, f"topk ({topk}) exceeds total slots ({k1 * k2})"
        self.num_groups = num_groups
        self.k1 = k1
        self.k2 = k2
        self.num_slots = k1 * k2
        self.tag_dim = tag_dim
        self.d_half = tag_dim // 2
        self.topk = topk
        self.candidate_floor = candidate_floor
        self.k_sub_1 = min(k1, max(topk, candidate_floor))
        self.k_sub_2 = min(k2, max(topk, candidate_floor))
        self.aux_loss_weight = aux_loss_weight

        # Initialize orthogonal-ish unit-norm codebooks
        c_row = torch.randn(num_groups, k1, self.d_half)
        c_col = torch.randn(num_groups, k2, self.d_half)
        c_row = F.normalize(c_row, p=2, dim=-1)
        c_col = F.normalize(c_col, p=2, dim=-1)
        self.c_row = nn.Parameter(c_row)
        self.c_col = nn.Parameter(c_col)
        self.log_temp = nn.Parameter(torch.full((num_groups,), math.log(temperature)))
        self.log_temp._no_weight_decay = True

    def forward(
        self,
        tag: torch.Tensor,
        topk: Optional[int] = None,
        c_row_override: Optional[torch.Tensor] = None,
        c_col_override: Optional[torch.Tensor] = None,
        return_aux: bool = True,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Route `tag [B, T, G, tag_dim]` -> `(slot_idx, gamma, aux_loss)`."""
        k_out = self.topk if topk is None else topk
        if not 1 <= k_out <= self.num_slots:
            raise ValueError("Invalid number of selected pages")
        k_sub_1 = min(self.k1, max(k_out, self.candidate_floor))
        k_sub_2 = min(self.k2, max(k_out, self.candidate_floor))

        cr = self.c_row if c_row_override is None else c_row_override
        cc = self.c_col if c_col_override is None else c_col_override

        # Use compiled fused core when training/standard static shapes; eager fallback if T is tiny/unusual
        route_fn = (
            _pkm_route_core_compiled
            if (tag.is_cuda and tag.shape[1] >= 64)
            else _pkm_route_core_eager
        )
        slot_idx, gamma, s1, s2, row_idx, col_idx = route_fn(
            tag, cr, cc, self.log_temp, self.k1, self.k2, self.d_half, k_sub_1, k_sub_2, k_out
        )

        if return_aux and self.training and self.aux_loss_weight > 0.0:
            aux_loss = self._load_balance_loss(s1, s2, row_idx, col_idx, valid_mask)
        else:
            aux_loss = tag.new_zeros((), dtype=torch.float32)

        return slot_idx, gamma, aux_loss

    def _load_balance_loss(
        self,
        s1: torch.Tensor,
        s2: torch.Tensor,
        row_idx: torch.Tensor,
        col_idx: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Switch-Transformer style load balancing on both row and col codebooks."""
        B, T, G, K1 = s1.shape
        K2 = s2.shape[-1]
        p1 = F.softmax(s1, dim=-1)  # [B, T, G, K1]
        p2 = F.softmax(s2, dim=-1)  # [B, T, G, K2]

        if valid_mask is not None:
            vm = valid_mask.float().view(B, T, 1, 1)
            denom = vm.sum().clamp_min(1.0)
            mean_p1 = (p1 * vm).sum(dim=(0, 1)) / denom  # [G, K1]
            mean_p2 = (p2 * vm).sum(dim=(0, 1)) / denom  # [G, K2]
        else:
            mean_p1 = p1.mean(dim=(0, 1))
            mean_p2 = p2.mean(dim=(0, 1))

        # Empirical selection frequencies (no grad)
        with torch.no_grad():
            f1 = torch.zeros(G, K1, device=s1.device, dtype=torch.float32)
            f2 = torch.zeros(G, K2, device=s2.device, dtype=torch.float32)
            if valid_mask is not None:
                w_tok = valid_mask.float().view(B, T, 1, 1).expand_as(row_idx)
                denom_f = w_tok.sum(dim=(0, 1, 3)).clamp_min(1.0)  # [G]
            else:
                w_tok = torch.ones_like(row_idx, dtype=torch.float32)
                denom_f = torch.full((G,), float(B * T * row_idx.shape[-1]), device=s1.device)
            # Scatter-add across B, T, k_out per group
            r_flat = row_idx.permute(2, 0, 1, 3).reshape(G, -1)
            c_flat = col_idx.permute(2, 0, 1, 3).reshape(G, -1)
            w_flat = w_tok.permute(2, 0, 1, 3).reshape(G, -1)
            f1.scatter_add_(1, r_flat, w_flat)
            f2.scatter_add_(1, c_flat, w_flat)
            f1 = f1 / denom_f.unsqueeze(-1)
            f2 = f2 / denom_f.unsqueeze(-1)

        loss_row = (K1 * (mean_p1 * f1).sum(dim=-1)).mean()
        loss_col = (K2 * (mean_p2 * f2).sum(dim=-1)).mean()
        return self.aux_loss_weight * (
            (loss_row - 1.0).clamp_min(0.0) + (loss_col - 1.0).clamp_min(0.0)
        )
