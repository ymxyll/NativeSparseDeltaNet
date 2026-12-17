"""Block-sparse WY recurrence and shared pretrained reads."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


def _solve_unit_lower_tril(L_c: torch.Tensor) -> torch.Tensor:
    """Solve (I + L_c)^{-1} exactly in FP32 without Neumann power-of-2 cancellation."""
    BG, NT, BT, _ = L_c.shape
    if L_c.is_cuda and BT in (16, 32, 64):
        from fla.ops.utils import solve_tril

        return solve_tril(L_c.view(BG, NT * BT, 1, BT), output_dtype=torch.float32).view(
            BG, NT, BT, BT
        )
    I_bt = torch.eye(BT, device=L_c.device, dtype=torch.float32)
    return torch.linalg.solve_triangular(I_bt + L_c, I_bt.expand_as(L_c), upper=False)


# ============================================================================
# 1. Parallel Read-Only Shared Parameter Table M_0 (Ours-v2 static knowledge)
# ============================================================================


@triton.jit
def _readonly_pkm_read_fwd_kernel(
    M0_ptr,  # [G, N, R_dim, V]
    q_loc_ptr,  # [B, G, T, R_dim]
    idx_r_ptr,  # [B, G, T, R_mat] int32
    gamma_r_ptr,  # [B, G, T, R_mat]
    out_ptr,  # [B, G, T, V]
    B,
    G,
    T,
    N_slots,
    R_dim: tl.constexpr,
    R_mat: tl.constexpr,
    V: tl.constexpr,
    R_PAD: tl.constexpr,
    V_PAD: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_bg = tl.program_id(1)
    if pid_t >= T:
        return
    i_b = pid_bg // G
    i_g = pid_bg % G

    base_bgt = ((i_b * G + i_g) * T + pid_t).to(tl.int64)
    o_r = tl.arange(0, R_PAD)
    m_r = o_r < R_dim
    o_v = tl.arange(0, V_PAD)
    m_v = o_v < V

    q_vec = tl.load(q_loc_ptr + base_bgt * R_dim + o_r, mask=m_r, other=0.0).to(tl.float32)
    acc = tl.zeros([V_PAD], dtype=tl.float32)

    m0_g_base = (i_g * N_slots).to(tl.int64) * (R_dim * V)
    for n in tl.static_range(R_mat):
        slot = tl.load(idx_r_ptr + base_bgt * R_mat + n).to(tl.int64)
        gam = tl.load(gamma_r_ptr + base_bgt * R_mat + n).to(tl.float32)
        tile_ptr = M0_ptr + m0_g_base + slot * (R_dim * V) + o_r[:, None] * V + o_v[None, :]
        tile = tl.load(tile_ptr, mask=m_r[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        # Contract along R_dim
        vec = tl.sum(tile * q_vec[:, None], axis=0)
        acc += gam * vec

    tl.store(out_ptr + base_bgt * V + o_v, acc.to(out_ptr.dtype.element_ty), mask=m_v)


@triton.jit
def _readonly_pkm_read_bwd_kernel(
    M0_ptr,  # [G, N, R_dim, V]
    q_loc_ptr,  # [B, G, T, R_dim]
    idx_r_ptr,  # [B, G, T, R_mat]
    gamma_r_ptr,  # [B, G, T, R_mat]
    dout_ptr,  # [B, G, T, V]
    dM0_ptr,  # [G, N, R_dim, V] fp32
    dq_loc_ptr,  # [B, G, T, R_dim]
    dgamma_r_ptr,  # [B, G, T, R_mat]
    B,
    G,
    T,
    N_slots,
    R_dim: tl.constexpr,
    R_mat: tl.constexpr,
    V: tl.constexpr,
    R_PAD: tl.constexpr,
    V_PAD: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_bg = tl.program_id(1)
    if pid_t >= T:
        return
    i_b = pid_bg // G
    i_g = pid_bg % G

    base_bgt = ((i_b * G + i_g) * T + pid_t).to(tl.int64)
    o_r = tl.arange(0, R_PAD)
    m_r = o_r < R_dim
    o_v = tl.arange(0, V_PAD)
    m_v = o_v < V

    q_vec = tl.load(q_loc_ptr + base_bgt * R_dim + o_r, mask=m_r, other=0.0).to(tl.float32)
    dy = tl.load(dout_ptr + base_bgt * V + o_v, mask=m_v, other=0.0).to(tl.float32)
    dq_acc = tl.zeros([R_PAD], dtype=tl.float32)

    m0_g_base = (i_g * N_slots).to(tl.int64) * (R_dim * V)
    for n in tl.static_range(R_mat):
        slot = tl.load(idx_r_ptr + base_bgt * R_mat + n).to(tl.int64)
        gam = tl.load(gamma_r_ptr + base_bgt * R_mat + n).to(tl.float32)
        tile_off = m0_g_base + slot * (R_dim * V) + o_r[:, None] * V + o_v[None, :]
        tile = tl.load(M0_ptr + tile_off, mask=m_r[:, None] & m_v[None, :], other=0.0).to(
            tl.float32
        )

        proj = tl.sum(tile * dy[None, :], axis=1)  # [R_PAD]
        dgam = tl.sum(proj * q_vec)
        tl.store(dgamma_r_ptr + base_bgt * R_mat + n, dgam.to(dgamma_r_ptr.dtype.element_ty))
        dq_acc += gam * proj

        dm0_upd = (gam * q_vec)[:, None] * dy[None, :]
        tl.atomic_add(dM0_ptr + tile_off, dm0_upd, mask=m_r[:, None] & m_v[None, :])

    tl.store(dq_loc_ptr + base_bgt * R_dim + o_r, dq_acc.to(dq_loc_ptr.dtype.element_ty), mask=m_r)


class _ReadOnlyPKMReadFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, M0: torch.Tensor, q_loc: torch.Tensor, idx_r: torch.Tensor, gamma_r: torch.Tensor
    ):
        M0 = M0.contiguous()
        q_loc = q_loc.contiguous()
        idx_r = idx_r.contiguous()
        gamma_r = gamma_r.contiguous()
        G, N_slots, R_dim, V = M0.shape
        B, G2, T, R_mat = idx_r.shape
        assert G == G2
        out = torch.empty((B, G, T, V), device=M0.device, dtype=q_loc.dtype)
        R_PAD = triton.next_power_of_2(R_dim)
        V_PAD = triton.next_power_of_2(V)
        grid = (T, B * G)
        _readonly_pkm_read_fwd_kernel[grid](
            M0,
            q_loc,
            idx_r,
            gamma_r,
            out,
            B,
            G,
            T,
            N_slots,
            R_dim=R_dim,
            R_mat=R_mat,
            V=V,
            R_PAD=R_PAD,
            V_PAD=V_PAD,
            num_warps=4,
        )
        ctx.save_for_backward(M0, q_loc, idx_r, gamma_r)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        M0, q_loc, idx_r, gamma_r = ctx.saved_tensors
        dout = dout.contiguous()
        G, N_slots, R_dim, V = M0.shape
        B, _, T, R_mat = idx_r.shape
        dM0 = torch.zeros_like(M0, dtype=torch.float32)
        dq_loc = torch.empty_like(q_loc)
        dgamma_r = torch.empty_like(gamma_r)
        R_PAD = triton.next_power_of_2(R_dim)
        V_PAD = triton.next_power_of_2(V)
        grid = (T, B * G)
        _readonly_pkm_read_bwd_kernel[grid](
            M0,
            q_loc,
            idx_r,
            gamma_r,
            dout,
            dM0,
            dq_loc,
            dgamma_r,
            B,
            G,
            T,
            N_slots,
            R_dim=R_dim,
            R_mat=R_mat,
            V=V,
            R_PAD=R_PAD,
            V_PAD=V_PAD,
            num_warps=4,
        )
        return dM0.to(M0.dtype), dq_loc, None, dgamma_r


@torch.compiler.disable
def readonly_pkm_memory_read(
    M0: torch.Tensor,
    q_loc: torch.Tensor,
    idx_r: torch.Tensor,
    gamma_r: torch.Tensor,
) -> torch.Tensor:
    """Parallel Triton read from global read-only shared `M0 [G, N, r, V]`."""
    return _ReadOnlyPKMReadFunction.apply(M0, q_loc, idx_r, gamma_r)


# ============================================================================
# 2. Chunkwise Block-Sparse Micro-Matrix WY Kernels (Forward + Exact Backward)
# ============================================================================


@triton.jit
def _intra_chunk_prep_kernel(
    idx_w_ptr,  # [BG, NT, BT, W] int32
    gamma_w_ptr,  # [BG, NT, BT, W]
    k_loc_ptr,  # [BG, NT, BT, R_dim]
    idx_r_ptr,  # [BG, NT, BT, R_mat] int32
    gamma_r_ptr,  # [BG, NT, BT, R_mat]
    q_loc_ptr,  # [BG, NT, BT, R_dim]
    beta_ptr,  # [BG, NT, BT]
    log_alpha_ptr,  # [BG, NT, BT] or dummy
    seg_id_ptr,  # [BG, NT, BT] int32 (-1 for pad)
    L_out_ptr,  # [BG, NT, BT, BT] fp32 (strictly lower triangular L_mat)
    Gqk_out_ptr,  # [BG, NT, BT, BT] fp32
    d_pre_w_ptr,  # [BG, NT, BT, W] fp32
    d_end_w_ptr,  # [BG, NT, BT, W] fp32
    d_read_ptr,  # [BG, NT, BT, R_mat] fp32
    first_hit_ptr,  # [BG, NT, BT, W] int8
    first_hit_r_ptr,  # [BG, NT, BT, R_mat] int8
    BG,
    NT,
    W_rt,
    R_rt,
    BT: tl.constexpr,
    R_dim: tl.constexpr,
    R_PAD: tl.constexpr,
    R_DOT_PAD: tl.constexpr,
    USE_DECAY: tl.constexpr,
):
    """Per-chunk exact sparse overlap, active-only slot decay, and strictly lower-triangular L_mat."""
    i_c = tl.program_id(0)
    i_bg = tl.program_id(1)
    if i_c >= NT or i_bg >= BG:
        return

    chunk_off = (i_bg * NT + i_c).to(tl.int64)
    o_t = tl.arange(0, BT)
    o_r = tl.arange(0, R_DOT_PAD)
    m_r = o_r < R_dim

    seg = tl.load(seg_id_ptr + chunk_off * BT + o_t)  # [BT] int32
    valid = seg >= 0
    same_seg = (seg[:, None] == seg[None, :]) & valid[:, None] & valid[None, :]
    strict_lower = (o_t[:, None] > o_t[None, :]) & same_seg
    causal_mask = (o_t[:, None] >= o_t[None, :]) & same_seg

    beta = tl.load(beta_ptr + chunk_off * BT + o_t).to(tl.float32)
    beta = tl.where(valid, beta, 0.0)
    if USE_DECAY:
        la = tl.load(log_alpha_ptr + chunk_off * BT + o_t).to(tl.float32)
        la = tl.where(valid, la, 0.0)
    else:
        la = tl.zeros([BT], dtype=tl.float32)

    # Local key/query dot products [BT, BT]
    if R_dim == 1:
        k_dot = tl.full([BT, BT], 1.0, dtype=tl.float32)
        qk_dot = tl.full([BT, BT], 1.0, dtype=tl.float32)
    else:
        k_loc = tl.load(
            k_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            mask=m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        q_loc = tl.load(
            q_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            mask=m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        k_dot = tl.dot(k_loc, tl.trans(k_loc), input_precision="ieee")
        qk_dot = tl.dot(q_loc, tl.trans(k_loc), input_precision="ieee")

    # 1. Compute first_hit[t, m] and active-only cumulative log-decays per (t, m) and (t, n)
    # Using vectorized [BT, BT] comparisons over (m, n)
    L_mat = tl.zeros([BT, BT], dtype=tl.float32)
    Gqk_mat = tl.zeros([BT, BT], dtype=tl.float32)

    # First pass: compute d_pre_w, d_end_w, first_hit for each write slot (t, m)
    for m in range(W_rt):
        iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)  # [BT]
        has_earlier = tl.zeros([BT], dtype=tl.int32)
        log_pre = tl.zeros([BT], dtype=tl.float32)
        log_end = tl.zeros([BT], dtype=tl.float32)
        for n in range(W_rt):
            iw_n = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n)  # [BT]
            match = (iw_m[:, None] == iw_n[None, :]) & same_seg  # [BT, BT]
            # Strictly earlier (s < t) or same token (s == t, n < m)
            earlier = match & (
                (o_t[None, :] < o_t[:, None]) | ((o_t[None, :] == o_t[:, None]) & (n < m))
            )
            has_earlier = has_earlier + tl.sum(earlier.to(tl.int32), axis=1)
            if USE_DECAY:
                # Match for any s <= t (note: each token s's W slots are distinct, so at most one n matches iw_m)
                le_match = match & (o_t[None, :] <= o_t[:, None])
                log_pre = log_pre + tl.sum(tl.where(le_match, la[None, :], 0.0), axis=1)
                log_end = log_end + tl.sum(tl.where(match, la[None, :], 0.0), axis=1)

        fh = tl.where(valid & (has_earlier == 0), 1, 0).to(tl.int8)
        tl.store(first_hit_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m, fh)
        if USE_DECAY:
            tl.store(d_pre_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m, tl.exp(log_pre))
            tl.store(d_end_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m, tl.exp(log_end))
        else:
            tl.store(
                d_pre_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m,
                tl.full([BT], 1.0, dtype=tl.float32),
            )
            tl.store(
                d_end_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m,
                tl.full([BT], 1.0, dtype=tl.float32),
            )

    # Compute first_hit_r[t, n], d_read[t, n], and Gqk_mat[t, s]
    for n in range(R_rt):
        ir_n = tl.load(idx_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n)
        gr_n = tl.load(gamma_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n).to(tl.float32)

        has_earlier_r = tl.zeros([BT], dtype=tl.int32)
        for n2 in range(R_rt):
            ir_n2 = tl.load(idx_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n2)
            match_rr = (ir_n[:, None] == ir_n2[None, :]) & same_seg
            earlier_r = match_rr & (
                (o_t[None, :] < o_t[:, None]) | ((o_t[None, :] == o_t[:, None]) & (n2 < n))
            )
            has_earlier_r = has_earlier_r + tl.sum(earlier_r.to(tl.int32), axis=1)
        fhr = tl.where(valid & (has_earlier_r == 0), 1, 0).to(tl.int8)
        tl.store(first_hit_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n, fhr)

        if USE_DECAY:
            log_rd = tl.zeros([BT], dtype=tl.float32)
            for m in range(W_rt):
                iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
                match = (ir_n[:, None] == iw_m[None, :]) & causal_mask
                log_rd = log_rd + tl.sum(tl.where(match, la[None, :], 0.0), axis=1)
            d_rd_n = tl.exp(log_rd)
            tl.store(d_read_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n, d_rd_n)
        else:
            d_rd_n = tl.full([BT], 1.0, dtype=tl.float32)
            tl.store(d_read_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n, d_rd_n)

        for m in range(W_rt):
            iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
            gw_m = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m).to(tl.float32)
            match_rk = (ir_n[:, None] == iw_m[None, :]) & causal_mask
            if USE_DECAY:
                d_pre_m = tl.load(d_pre_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
                ratio = d_rd_n[:, None] / tl.maximum(d_pre_m[None, :], 1e-12)
                Gqk_mat += tl.where(match_rk, gr_n[:, None] * gw_m[None, :] * ratio, 0.0)
            else:
                Gqk_mat += tl.where(match_rk, gr_n[:, None] * gw_m[None, :], 0.0)

    Gqk_mat = Gqk_mat * qk_dot
    tl.store(Gqk_out_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :], Gqk_mat)

    # Compute L_mat[t, s] (strict lower triangle)
    for m in range(W_rt):
        iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
        gw_m = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m).to(tl.float32)
        if USE_DECAY:
            d_pre_m = tl.load(d_pre_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
        for n in range(W_rt):
            iw_n = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n)
            gw_n = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n).to(tl.float32)
            match_kk = (iw_m[:, None] == iw_n[None, :]) & strict_lower
            if USE_DECAY:
                d_pre_n = tl.load(d_pre_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n)
                ratio = d_pre_m[:, None] / tl.maximum(d_pre_n[None, :], 1e-12)
                L_mat += tl.where(match_kk, gw_m[:, None] * gw_n[None, :] * ratio, 0.0)
            else:
                L_mat += tl.where(match_kk, gw_m[:, None] * gw_n[None, :], 0.0)

    L_mat = tl.where(strict_lower, L_mat * k_dot * beta[:, None], 0.0)
    tl.store(L_out_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :], L_mat)


# --- O(N log N) Sort-Grouped intra-chunk prep kernels for large W / R_mat (> 8, e.g. Vanilla SDM W=64) ---


def _build_sorted_chunk_events(
    idx_w_c: torch.Tensor,  # [BG, NT, BT, W] int32
    idx_r_c: torch.Tensor,  # [BG, NT, BT, R_mat] int32
    seg_id_c: torch.Tensor,  # [BG, NT, BT] int32
    gen_base: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `(seg_local, slot, t, is_read, sub)` into int64 keys, radix-sort per chunk, and compute `[run_start, run_end)`."""
    BG, NT, BT, W = idx_w_c.shape
    R_mat = idx_r_c.shape[-1]
    device = idx_w_c.device
    C = BG * NT
    NW = BT * W
    NR = BT * R_mat
    NE = NW + NR

    seg_local = torch.where(
        seg_id_c >= 0,
        (seg_id_c - gen_base + 1),
        torch.zeros_like(seg_id_c),
    ).to(
        torch.int64
    )  # [BG, NT, BT]

    seg_w = seg_local.unsqueeze(-1).expand(BG, NT, BT, W).reshape(C, NW)
    slot_w = idx_w_c.reshape(C, NW).to(torch.int64)
    t_w = (
        torch.arange(BT, device=device, dtype=torch.int64)
        .view(1, BT, 1)
        .expand(C, BT, W)
        .reshape(C, NW)
    )
    sub_w = (
        torch.arange(W, device=device, dtype=torch.int64)
        .view(1, 1, W)
        .expand(C, BT, W)
        .reshape(C, NW)
    )
    key_w = (seg_w << 38) | (slot_w << 16) | (t_w << 9) | sub_w

    seg_r = seg_local.unsqueeze(-1).expand(BG, NT, BT, R_mat).reshape(C, NR)
    slot_r = idx_r_c.reshape(C, NR).to(torch.int64)
    t_r = (
        torch.arange(BT, device=device, dtype=torch.int64)
        .view(1, BT, 1)
        .expand(C, BT, R_mat)
        .reshape(C, NR)
    )
    sub_r = (
        torch.arange(R_mat, device=device, dtype=torch.int64)
        .view(1, 1, R_mat)
        .expand(C, BT, R_mat)
        .reshape(C, NR)
    )
    key_r = (seg_r << 38) | (slot_r << 16) | (t_r << 9) | (1 << 8) | sub_r

    keys = torch.cat([key_w, key_r], dim=1)  # [C, NE] int64
    sorted_keys, _ = torch.sort(keys, dim=1)

    grp = sorted_keys >> 16
    idx_ar = torch.arange(NE, device=device, dtype=torch.int32).unsqueeze(0).expand(C, NE)

    is_start = torch.ones((C, NE), device=device, dtype=torch.bool)
    is_start[:, 1:] = grp[:, 1:] != grp[:, :-1]
    run_start = torch.cummax(torch.where(is_start, idx_ar, torch.zeros_like(idx_ar)), dim=1).values

    is_end = torch.ones((C, NE), device=device, dtype=torch.bool)
    is_end[:, :-1] = grp[:, :-1] != grp[:, 1:]
    end_mk = torch.where(is_end, idx_ar + 1, torch.full_like(idx_ar, NE + 1))
    run_end = (NE + 1) - torch.cummax(((NE + 1) - end_mk).flip(1), dim=1).values.flip(1)

    return sorted_keys.contiguous(), run_start.contiguous(), run_end.contiguous()


@triton.jit
def _intra_prep_sorted_s1_kernel(
    sorted_keys_ptr,  # [C, NE] int64
    run_start_ptr,  # [C, NE] int32
    run_end_ptr,  # [C, NE] int32
    log_alpha_ptr,  # [C, BT] fp32 or dummy
    d_pre_w_ptr,  # [C, BT, W] fp32 (pre-init to 1.0)
    d_end_w_ptr,  # [C, BT, W] fp32 (pre-init to 1.0)
    d_read_ptr,  # [C, BT, R_mat] fp32 (pre-init to 1.0)
    first_hit_ptr,  # [C, BT, W] int8 (pre-init to 0)
    first_hit_r_ptr,  # [C, BT, R_mat] int8 (pre-init to 0)
    C,
    NE,
    W_rt,
    R_rt,
    BT: tl.constexpr,
    BLOCK_E: tl.constexpr,
    USE_DECAY: tl.constexpr,
):
    pid_e = tl.program_id(0)
    c = tl.program_id(1).to(tl.int64)
    if c >= C:
        return

    o_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    in_b = o_e < NE
    c_ne = c * NE

    sk = tl.load(sorted_keys_ptr + c_ne + o_e.to(tl.int64), mask=in_b, other=0)
    seg_loc = (sk >> 38).to(tl.int32)
    valid_ev = in_b & (seg_loc > 0)

    t_k = ((sk >> 9) & 0x7F).to(tl.int32)
    is_read_k = ((sk >> 8) & 1).to(tl.int32)
    sub_k = (sk & 0xFF).to(tl.int32)

    rs = tl.load(run_start_ptr + c_ne + o_e.to(tl.int64), mask=valid_ev, other=0)
    re = tl.load(run_end_ptr + c_ne + o_e.to(tl.int64), mask=valid_ev, other=0)
    rlen = tl.where(valid_ev, re - rs, 0)
    tile_max = tl.max(rlen, axis=0)

    has_earlier = tl.zeros([BLOCK_E], dtype=tl.int32)
    log_pre = tl.zeros([BLOCK_E], dtype=tl.float32)
    log_end = tl.zeros([BLOCK_E], dtype=tl.float32)

    for off in range(tile_max):
        j = rs + off
        m_j = valid_ev & (j < re)
        sk_j = tl.load(sorted_keys_ptr + c_ne + j.to(tl.int64), mask=m_j, other=0)
        t_j = ((sk_j >> 9) & 0x7F).to(tl.int32)
        is_read_j = ((sk_j >> 8) & 1).to(tl.int32)
        sub_j = (sk_j & 0xFF).to(tl.int32)

        is_earlier = (
            m_j & (is_read_j == is_read_k) & ((t_j < t_k) | ((t_j == t_k) & (sub_j < sub_k)))
        )
        has_earlier += is_earlier.to(tl.int32)

        if USE_DECAY:
            is_w_j = m_j & (is_read_j == 0)
            la_j = tl.load(log_alpha_ptr + c * BT + t_j.to(tl.int64), mask=is_w_j, other=0.0).to(
                tl.float32
            )
            log_end += la_j
            log_pre += tl.where(is_w_j & (t_j <= t_k), la_j, 0.0)

    valid_w = valid_ev & (is_read_k == 0)
    valid_r = valid_ev & (is_read_k == 1)
    w_off = c * (BT * W_rt) + (t_k * W_rt + sub_k).to(tl.int64)
    r_off = c * (BT * R_rt) + (t_k * R_rt + sub_k).to(tl.int64)

    fh = tl.where(has_earlier == 0, 1, 0).to(tl.int8)
    tl.store(first_hit_ptr + w_off, fh, mask=valid_w)
    tl.store(first_hit_r_ptr + r_off, fh, mask=valid_r)

    if USE_DECAY:
        tl.store(d_pre_w_ptr + w_off, tl.exp(log_pre), mask=valid_w)
        tl.store(d_end_w_ptr + w_off, tl.exp(log_end), mask=valid_w)
        tl.store(d_read_ptr + r_off, tl.exp(log_pre), mask=valid_r)


@triton.jit
def _intra_prep_sorted_s2_kernel(
    sorted_keys_ptr,  # [C, NE] int64
    run_start_ptr,  # [C, NE] int32
    run_end_ptr,  # [C, NE] int32
    gamma_w_ptr,  # [C, BT, W]
    gamma_r_ptr,  # [C, BT, R_mat]
    d_pre_w_ptr,  # [C, BT, W] fp32
    d_read_ptr,  # [C, BT, R_mat] fp32
    L_buf_ptr,  # [C, BT, BT] fp32 (zero-init, atomic_add)
    Gqk_out_ptr,  # [C, BT, BT] fp32 (zero-init, atomic_add)
    C,
    NE,
    W_rt,
    R_rt,
    BT: tl.constexpr,
    BLOCK_E: tl.constexpr,
    USE_DECAY: tl.constexpr,
):
    pid_e = tl.program_id(0)
    c = tl.program_id(1).to(tl.int64)
    if c >= C:
        return

    o_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    in_b = o_e < NE
    c_ne = c * NE

    sk = tl.load(sorted_keys_ptr + c_ne + o_e.to(tl.int64), mask=in_b, other=0)
    seg_loc = (sk >> 38).to(tl.int32)
    valid_ev = in_b & (seg_loc > 0)

    rs = tl.load(run_start_ptr + c_ne + o_e.to(tl.int64), mask=valid_ev, other=0)
    re = tl.load(run_end_ptr + c_ne + o_e.to(tl.int64), mask=valid_ev, other=0)
    active_k = valid_ev & ((re - rs) >= 2)
    rlen = tl.where(active_k, re - rs, 0)
    tile_max = tl.max(rlen, axis=0)
    if tile_max == 0:
        return

    t_k = ((sk >> 9) & 0x7F).to(tl.int32)
    is_read_k = ((sk >> 8) & 1).to(tl.int32)
    sub_k = (sk & 0xFF).to(tl.int32)

    act_w = active_k & (is_read_k == 0)
    act_r = active_k & (is_read_k == 1)
    w_off = c * (BT * W_rt) + (t_k * W_rt + sub_k).to(tl.int64)
    r_off = c * (BT * R_rt) + (t_k * R_rt + sub_k).to(tl.int64)

    gw_k = tl.load(gamma_w_ptr + w_off, mask=act_w, other=0.0).to(tl.float32)
    gr_k = tl.load(gamma_r_ptr + r_off, mask=act_r, other=0.0).to(tl.float32)
    g_k = tl.where(act_w, gw_k, gr_k)

    if USE_DECAY:
        dp_k = tl.load(d_pre_w_ptr + w_off, mask=act_w, other=1.0).to(tl.float32)
        dr_k = tl.load(d_read_ptr + r_off, mask=act_r, other=1.0).to(tl.float32)
        d_k = tl.where(act_w, dp_k, dr_k)
    else:
        d_k = tl.full([BLOCK_E], 1.0, dtype=tl.float32)

    mat_base = c * (BT * BT)
    for off in range(tile_max):
        j = rs + off
        m_j = active_k & (j < re)
        sk_j = tl.load(sorted_keys_ptr + c_ne + j.to(tl.int64), mask=m_j, other=0)
        t_j = ((sk_j >> 9) & 0x7F).to(tl.int32)
        is_read_j = ((sk_j >> 8) & 1).to(tl.int32)
        sub_j = (sk_j & 0xFF).to(tl.int32)

        is_w_j = m_j & (is_read_j == 0)
        w_off_j = c * (BT * W_rt) + (t_j * W_rt + sub_j).to(tl.int64)
        gw_j = tl.load(gamma_w_ptr + w_off_j, mask=is_w_j, other=0.0).to(tl.float32)
        if USE_DECAY:
            dp_j = tl.load(d_pre_w_ptr + w_off_j, mask=is_w_j, other=1.0).to(tl.float32)
            ratio = d_k / tl.maximum(dp_j, 1e-12)
            prod = g_k * gw_j * ratio
        else:
            prod = g_k * gw_j

        mat_idx = mat_base + (t_k * BT + t_j).to(tl.int64)
        hit_kk = is_w_j & act_w & (t_j < t_k)
        tl.atomic_add(L_buf_ptr + mat_idx, prod, mask=hit_kk)
        hit_qk = is_w_j & act_r & (t_j <= t_k)
        tl.atomic_add(Gqk_out_ptr + mat_idx, prod, mask=hit_qk)


@triton.jit
def _intra_prep_p3_solve_kernel(
    k_loc_ptr,  # [BG, NT, BT, R_dim]
    q_loc_ptr,  # [BG, NT, BT, R_dim]
    beta_ptr,  # [BG, NT, BT]
    seg_id_ptr,  # [BG, NT, BT] int32
    L_buf_ptr,  # [BG, NT, BT, BT] fp32 (in: O_kk, out: strictly lower L_mat)
    Gqk_out_ptr,  # [BG, NT, BT, BT] fp32 (in: O_qk, out: O_qk * qk_dot)
    BG,
    NT,
    BT: tl.constexpr,
    R_dim: tl.constexpr,
    R_DOT_PAD: tl.constexpr,
):
    i_c = tl.program_id(0)
    i_bg = tl.program_id(1)
    if i_c >= NT or i_bg >= BG:
        return

    chunk_off = (i_bg * NT + i_c).to(tl.int64)
    o_t = tl.arange(0, BT)
    o_r = tl.arange(0, R_DOT_PAD)
    m_r = o_r < R_dim

    seg = tl.load(seg_id_ptr + chunk_off * BT + o_t)
    valid = seg >= 0
    same_seg = (seg[:, None] == seg[None, :]) & valid[:, None] & valid[None, :]
    strict_lower = (o_t[:, None] > o_t[None, :]) & same_seg
    beta = tl.where(valid, tl.load(beta_ptr + chunk_off * BT + o_t).to(tl.float32), 0.0)

    if R_dim == 1:
        k_dot = tl.full([BT, BT], 1.0, dtype=tl.float32)
        qk_dot = tl.full([BT, BT], 1.0, dtype=tl.float32)
    else:
        k_loc = tl.load(
            k_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            mask=m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        q_loc = tl.load(
            q_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            mask=m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        k_dot = tl.dot(k_loc, tl.trans(k_loc), input_precision="ieee")
        qk_dot = tl.dot(q_loc, tl.trans(k_loc), input_precision="ieee")

    O_qk = tl.load(Gqk_out_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :]).to(
        tl.float32
    )
    tl.store(Gqk_out_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :], O_qk * qk_dot)

    O_kk = tl.load(L_buf_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :]).to(
        tl.float32
    )
    L_mat = tl.where(strict_lower, O_kk * k_dot * beta[:, None], 0.0)
    tl.store(L_buf_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :], L_mat)


@triton.jit
def _chunk_sparse_wy_fwd_kernel(
    A_ptr,  # [BG, NT, BT, BT] fp32
    Gqk_ptr,  # [BG, NT, BT, BT] fp32
    idx_w_ptr,  # [BG, NT, BT, W] int32
    idx_r_ptr,  # [BG, NT, BT, R_mat] int32
    kw_pre_ptr,  # [BG, NT, BT, W, R_dim] fp32
    qr_pre_ptr,  # [BG, NT, BT, R_mat, R_dim] fp32
    kw_end_ptr,  # [BG, NT, BT, W, R_dim] fp32
    d_end_w_ptr,  # [BG, NT, BT, W] fp32
    first_hit_ptr,  # [BG, NT, BT, W] int8
    v_ptr,  # [BG, NT, BT, V]
    beta_ptr,  # [BG, NT, BT]
    seg_id_ptr,  # [BG, NT, BT] int32
    init_state_ptr,  # [G, N_slots, R_dim, V] or dummy
    S_work_ptr,  # [BG, N_slots, R_dim, V] fp32
    slot_gen_ptr,  # [NV, BG, N_slots] int32
    S_undo_ptr,  # [BG, NT, BT, W, R_dim, V] (stored in undo_dtype)
    undo_gen_ptr,  # [NV, BG, NT, BT, W] int32
    H_write_ptr,  # [BG, NT, BT, V] fp32
    V_new_ptr,  # [BG, NT, BT, V] fp32
    out_ptr,  # [BG, NT, BT, V]
    BG,
    G,
    NT,
    N_slots,
    BT: tl.constexpr,
    W: tl.constexpr,
    R_mat: tl.constexpr,
    R_dim: tl.constexpr,
    R_PAD: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BT_SUB_W: tl.constexpr,
    P_W: tl.constexpr,
    BT_SUB_R: tl.constexpr,
    P_R: tl.constexpr,
    USE_INIT: tl.constexpr,
    USE_DECAY: tl.constexpr,
):
    """Vectorized high-MLP inter-chunk recurrence kernel. One CTA per (v_tile, bg) owns disjoint S_work[:, :, :, v_slice]."""
    i_v = tl.program_id(0)
    i_bg = tl.program_id(1)
    if i_bg >= BG:
        return
    i_g = i_bg % G

    o_r = tl.arange(0, R_PAD)
    m_r = o_r < R_dim
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_t = tl.arange(0, BT)
    o_pw = tl.arange(0, P_W)
    o_ts_w = tl.arange(0, BT_SUB_W)
    o_pr = tl.arange(0, P_R)
    o_ts_r = tl.arange(0, BT_SUB_R)

    s_bg_base = i_bg.to(tl.int64) * N_slots * R_dim * V
    init_g_base = i_g.to(tl.int64) * N_slots * R_dim * V
    gen_base = (i_v * BG + i_bg).to(tl.int64) * N_slots

    for i_c in range(NT):
        chunk_off = (i_bg * NT + i_c).to(tl.int64)
        undo_gen_chunk = ((i_v * BG + i_bg) * NT + i_c).to(tl.int64) * (BT * W)
        seg_last = tl.load(seg_id_ptr + chunk_off * BT + (BT - 1))

        t_cursor = 0
        while t_cursor < BT:
            cur_seg = tl.load(seg_id_ptr + chunk_off * BT + t_cursor)
            if t_cursor == 0 and cur_seg == seg_last:
                t_end = BT
            else:
                t_end = t_cursor + 1
                scanning = 1
                while t_end < BT and scanning == 1:
                    nxt_seg = tl.load(seg_id_ptr + chunk_off * BT + t_end)
                    if nxt_seg == cur_seg:
                        t_end += 1
                    else:
                        scanning = 0

            if cur_seg < 0:
                for t in range(t_cursor, t_end):
                    tok_off = chunk_off * BT + t
                    z = tl.zeros([BV], dtype=tl.float32)
                    tl.store(H_write_ptr + tok_off * V + o_v, z, mask=m_v)
                    tl.store(V_new_ptr + tok_off * V + o_v, z, mask=m_v)
                    tl.store(out_ptr + tok_off * V + o_v, z.to(out_ptr.dtype.element_ty), mask=m_v)
            else:
                # --- Step F1: Vectorized [P_W, R_PAD, BV] H_write gather & S_undo save ---
                t_base = t_cursor
                while t_base < t_end:
                    o_ts = t_base + o_ts_w
                    m_ts = o_ts < t_end
                    ts_idx = t_base + (o_pw // W)
                    w_idx = o_pw % W
                    m_pw = ts_idx < t_end
                    pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                    slots = tl.load(idx_w_ptr + pw_off, mask=m_pw, other=0).to(tl.int64)
                    fh = tl.load(first_hit_ptr + pw_off, mask=m_pw, other=0)
                    g_cur = tl.load(slot_gen_ptr + gen_base + slots, mask=m_pw, other=-1)

                    s_ptrs = (
                        S_work_ptr
                        + s_bg_base
                        + slots[:, None, None] * (R_dim * V)
                        + o_r[None, :, None] * V
                        + o_v[None, None, :]
                    )
                    tile_mask = m_pw[:, None, None] & m_r[None, :, None] & m_v[None, None, :]
                    raw_tiles = tl.load(s_ptrs, mask=tile_mask, other=0.0, cache_modifier=".cg").to(
                        tl.float32
                    )

                    fh_mask = m_pw & (fh != 0)
                    u_ptrs = (
                        S_undo_ptr
                        + pw_off[:, None, None] * (R_dim * V)
                        + o_r[None, :, None] * V
                        + o_v[None, None, :]
                    )
                    tl.store(
                        u_ptrs,
                        raw_tiles.to(S_undo_ptr.dtype.element_ty),
                        mask=fh_mask[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                    )
                    tl.store(
                        undo_gen_ptr + undo_gen_chunk + ts_idx * W + w_idx, g_cur, mask=fh_mask
                    )

                    if USE_INIT:
                        need_init = m_pw & (g_cur != cur_seg)
                        i_ptrs = (
                            init_state_ptr
                            + init_g_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        init_tiles = tl.load(
                            i_ptrs,
                            mask=need_init[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                            other=0.0,
                        ).to(tl.float32)
                        eff_tiles = tl.where(
                            (g_cur == cur_seg)[:, None, None], raw_tiles, init_tiles
                        )
                    else:
                        eff_tiles = tl.where((g_cur == cur_seg)[:, None, None], raw_tiles, 0.0)

                    kw = tl.load(
                        kw_pre_ptr + pw_off[:, None] * R_dim + o_r[None, :],
                        mask=m_pw[:, None] & m_r[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    hw_pw = tl.sum(eff_tiles * kw[:, :, None], axis=1)
                    hw_sub = tl.sum(tl.reshape(hw_pw, [BT_SUB_W, W, BV]), axis=1)
                    tl.store(
                        H_write_ptr + (chunk_off * BT + o_ts)[:, None] * V + o_v[None, :],
                        hw_sub,
                        mask=m_ts[:, None] & m_v[None, :],
                    )
                    t_base += BT_SUB_W
                tl.debug_barrier()

                # --- Step F2: Vectorized [P_R, R_PAD, BV] H_read gather ---
                t_base = t_cursor
                while t_base < t_end:
                    o_ts = t_base + o_ts_r
                    m_ts = o_ts < t_end
                    ts_idx = t_base + (o_pr // R_mat)
                    r_idx = o_pr % R_mat
                    m_pr = ts_idx < t_end
                    pr_off = (chunk_off * BT + ts_idx).to(tl.int64) * R_mat + r_idx

                    slots = tl.load(idx_r_ptr + pr_off, mask=m_pr, other=0).to(tl.int64)
                    g_cur = tl.load(slot_gen_ptr + gen_base + slots, mask=m_pr, other=-1)
                    hit_live = m_pr & (g_cur == cur_seg)
                    s_ptrs = (
                        S_work_ptr
                        + s_bg_base
                        + slots[:, None, None] * (R_dim * V)
                        + o_r[None, :, None] * V
                        + o_v[None, None, :]
                    )
                    live_tiles = tl.load(
                        s_ptrs,
                        mask=hit_live[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        other=0.0,
                        cache_modifier=".cg",
                    ).to(tl.float32)
                    if USE_INIT:
                        need_init = m_pr & (g_cur != cur_seg)
                        i_ptrs = (
                            init_state_ptr
                            + init_g_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        init_tiles = tl.load(
                            i_ptrs,
                            mask=need_init[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                            other=0.0,
                        ).to(tl.float32)
                        eff_tiles = tl.where(hit_live[:, None, None], live_tiles, init_tiles)
                    else:
                        eff_tiles = live_tiles

                    qr = tl.load(
                        qr_pre_ptr + pr_off[:, None] * R_dim + o_r[None, :],
                        mask=m_pr[:, None] & m_r[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    hr_pr = tl.sum(eff_tiles * qr[:, :, None], axis=1)
                    hr_sub = tl.sum(tl.reshape(hr_pr, [BT_SUB_R, R_mat, BV]), axis=1)
                    tl.store(
                        out_ptr + (chunk_off * BT + o_ts)[:, None] * V + o_v[None, :],
                        hr_sub.to(out_ptr.dtype.element_ty),
                        mask=m_ts[:, None] & m_v[None, :],
                    )
                    t_base += BT_SUB_R
                tl.debug_barrier()

                # --- Step F3: Exact WY V_new = A @ (beta * (V - H_write)) & O = H_read + Gqk @ V_new ---
                in_run = (o_t >= t_cursor) & (o_t < t_end)
                b_v = tl.load(
                    v_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    mask=in_run[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_hw = tl.load(
                    H_write_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    mask=in_run[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_hr = tl.load(
                    out_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    mask=in_run[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_beta = tl.load(beta_ptr + chunk_off * BT + o_t, mask=in_run, other=0.0).to(
                    tl.float32
                )
                b_rhs = tl.where(in_run[:, None], b_beta[:, None] * (b_v - b_hw), 0.0)

                b_A = tl.load(
                    A_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :],
                    mask=in_run[:, None] & in_run[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_vnew = tl.dot(b_A, b_rhs, input_precision="ieee")

                b_Gqk = tl.load(
                    Gqk_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :],
                    mask=in_run[:, None] & in_run[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_o = b_hr + tl.dot(b_Gqk, b_vnew, input_precision="ieee")

                tl.store(
                    V_new_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    b_vnew,
                    mask=in_run[:, None] & m_v[None, :],
                )
                tl.store(
                    out_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    b_o.to(out_ptr.dtype.element_ty),
                    mask=in_run[:, None] & m_v[None, :],
                )
                tl.debug_barrier()

                # --- Step F4a: Vectorized unique-slot init/decay on fh != 0 (strictly disjoint slots!) ---
                t_base = t_cursor
                while t_base < t_end:
                    ts_idx = t_base + (o_pw // W)
                    w_idx = o_pw % W
                    m_pw = ts_idx < t_end
                    pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                    fh = tl.load(first_hit_ptr + pw_off, mask=m_pw, other=0)
                    fh_mask = m_pw & (fh != 0)
                    slots = tl.load(idx_w_ptr + pw_off, mask=fh_mask, other=0).to(tl.int64)
                    g_cur = tl.load(slot_gen_ptr + gen_base + slots, mask=fh_mask, other=-1)

                    hit_live = fh_mask & (g_cur == cur_seg)
                    s_ptrs = (
                        S_work_ptr
                        + s_bg_base
                        + slots[:, None, None] * (R_dim * V)
                        + o_r[None, :, None] * V
                        + o_v[None, None, :]
                    )
                    live_tiles = tl.load(
                        s_ptrs,
                        mask=hit_live[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        other=0.0,
                        cache_modifier=".cg",
                    ).to(tl.float32)
                    if USE_INIT:
                        need_init = fh_mask & (g_cur != cur_seg)
                        i_ptrs = (
                            init_state_ptr
                            + init_g_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        init_tiles = tl.load(
                            i_ptrs,
                            mask=need_init[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                            other=0.0,
                        ).to(tl.float32)
                        base_tiles = tl.where(hit_live[:, None, None], live_tiles, init_tiles)
                    else:
                        base_tiles = live_tiles

                    if USE_DECAY:
                        dend = tl.load(d_end_w_ptr + pw_off, mask=fh_mask, other=1.0).to(tl.float32)
                        base_tiles = base_tiles * dend[:, None, None]

                    tl.store(
                        s_ptrs,
                        base_tiles,
                        mask=fh_mask[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        cache_modifier=".cg",
                    )
                    tl.debug_barrier()
                    tl.store(
                        slot_gen_ptr + gen_base + slots,
                        tl.full([P_W], cur_seg, dtype=tl.int32),
                        mask=fh_mask,
                    )
                    t_base += BT_SUB_W
                tl.debug_barrier()

                # --- Step F4b: Vectorized FP32 atomic_add of kw_end * V_new into S_work ---
                t_base = t_cursor
                while t_base < t_end:
                    ts_idx = t_base + (o_pw // W)
                    w_idx = o_pw % W
                    m_pw = ts_idx < t_end
                    pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                    b_tok = tl.load(beta_ptr + chunk_off * BT + ts_idx, mask=m_pw, other=0.0).to(
                        tl.float32
                    )
                    if USE_DECAY or (tl.max(tl.abs(b_tok)) != 0.0):
                        active_pw = m_pw if USE_DECAY else (m_pw & (b_tok != 0.0))
                        slots = tl.load(idx_w_ptr + pw_off, mask=active_pw, other=0).to(tl.int64)
                        kw_e = tl.load(
                            kw_end_ptr + pw_off[:, None] * R_dim + o_r[None, :],
                            mask=active_pw[:, None] & m_r[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        vnew = tl.load(
                            V_new_ptr + (chunk_off * BT + ts_idx)[:, None] * V + o_v[None, :],
                            mask=active_pw[:, None] & m_v[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        delta_tiles = kw_e[:, :, None] * vnew[:, None, :]
                        s_ptrs = (
                            S_work_ptr
                            + s_bg_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        tl.atomic_add(
                            s_ptrs,
                            delta_tiles,
                            mask=active_pw[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        )
                    t_base += BT_SUB_W
                tl.debug_barrier()

            t_cursor = t_end


@triton.jit
def _chunk_sparse_wy_bwd_kernel(
    A_ptr,  # [BG, NT, BT, BT] fp32
    Gqk_ptr,  # [BG, NT, BT, BT] fp32
    idx_w_ptr,  # [BG, NT, BT, W] int32
    idx_r_ptr,  # [BG, NT, BT, R_mat] int32
    kw_pre_ptr,  # [BG, NT, BT, W, R_dim] fp32
    qr_pre_ptr,  # [BG, NT, BT, R_mat, R_dim] fp32
    kw_end_ptr,  # [BG, NT, BT, W, R_dim] fp32
    d_end_w_ptr,  # [BG, NT, BT, W] fp32
    first_hit_ptr,  # [BG, NT, BT, W] int8
    first_hit_r_ptr,  # [BG, NT, BT, R_mat] int8
    v_ptr,  # [BG, NT, BT, V]
    beta_ptr,  # [BG, NT, BT]
    seg_id_ptr,  # [BG, NT, BT] int32
    init_state_ptr,  # [G, N_slots, R_dim, V] or dummy
    S_work_ptr,  # [BG, N_slots, R_dim, V] fp32 (live from end of fwd; rewound in-place!)
    slot_gen_ptr,  # [NV, BG, N_slots] int32 (rewound in-place!)
    S_undo_ptr,  # [BG, NT, BT, W, R_dim, V]
    undo_gen_ptr,  # [NV, BG, NT, BT, W] int32
    H_write_ptr,  # [BG, NT, BT, V] fp32
    V_new_ptr,  # [BG, NT, BT, V] fp32
    dO_ptr,  # [BG, NT, BT, V]
    dS_work_ptr,  # [BG, N_slots, R_dim, V] fp32 (grad workspace)
    dslot_gen_ptr,  # [NV, BG, N_slots] int32
    # Outputs (accumulated across NV tiles via atomic_add for key/scalar grads, direct store for V-tiled grads):
    dV_ptr,  # [BG, NT, BT, V]
    d_beta_ptr,  # [BG, NT, BT] fp32 (atomic_add over NV)
    dA_ptr,  # [BG, NT, BT, BT] fp32 (atomic_add over NV)
    dGqk_ptr,  # [BG, NT, BT, BT] fp32 (atomic_add over NV)
    d_kw_pre_ptr,  # [BG, NT, BT, W, R_dim] fp32 (atomic_add over NV)
    d_qr_pre_ptr,  # [BG, NT, BT, R_mat, R_dim] fp32 (atomic_add over NV)
    d_kw_end_ptr,  # [BG, NT, BT, W, R_dim] fp32 (atomic_add over NV)
    d_dend_ptr,  # [BG, NT, BT, W] fp32 (atomic_add over NV)
    d_init_ptr,  # [G, N_slots, R_dim, V] fp32 (atomic_add over B) or dummy
    BG,
    G,
    NT,
    N_slots,
    BT: tl.constexpr,
    W: tl.constexpr,
    R_mat: tl.constexpr,
    R_dim: tl.constexpr,
    R_PAD: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BT_SUB_W: tl.constexpr,
    P_W: tl.constexpr,
    BT_SUB_R: tl.constexpr,
    P_R: tl.constexpr,
    USE_INIT: tl.constexpr,
    USE_DECAY: tl.constexpr,
):
    """Vectorized high-MLP reverse-mode recurrence walking i_c = NT-1 .. 0 with bit-exact Undo rewind."""
    i_v = tl.program_id(0)
    i_bg = tl.program_id(1)
    if i_bg >= BG:
        return
    i_g = i_bg % G

    o_r = tl.arange(0, R_PAD)
    m_r = o_r < R_dim
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_t = tl.arange(0, BT)
    o_pw = tl.arange(0, P_W)
    o_ts_w = tl.arange(0, BT_SUB_W)
    o_pr = tl.arange(0, P_R)

    s_bg_base = i_bg.to(tl.int64) * N_slots * R_dim * V
    init_g_base = i_g.to(tl.int64) * N_slots * R_dim * V
    gen_base = (i_v * BG + i_bg).to(tl.int64) * N_slots

    for rev_c in range(NT):
        i_c = NT - 1 - rev_c
        chunk_off = (i_bg * NT + i_c).to(tl.int64)
        undo_gen_chunk = ((i_v * BG + i_bg) * NT + i_c).to(tl.int64) * (BT * W)

        t_end = BT
        while t_end > 0:
            cur_seg = tl.load(seg_id_ptr + chunk_off * BT + (t_end - 1))
            t_start = t_end - 1
            if t_end == BT and cur_seg == tl.load(seg_id_ptr + chunk_off * BT):
                t_start = 0
            else:
                scanning = 1
                while t_start > 0 and scanning == 1:
                    prv_seg = tl.load(seg_id_ptr + chunk_off * BT + (t_start - 1))
                    if prv_seg == cur_seg:
                        t_start -= 1
                    else:
                        scanning = 0

            if cur_seg < 0:
                for t in range(t_start, t_end):
                    tok_off = chunk_off * BT + t
                    tl.store(
                        dV_ptr + tok_off * V + o_v,
                        tl.zeros([BV], dtype=dV_ptr.dtype.element_ty),
                        mask=m_v,
                    )
            else:
                in_run = (o_t >= t_start) & (o_t < t_end)

                # --- Step B1: Vectorized Undo rewind on fh != 0 (strictly disjoint slots!) ---
                t_base = t_start
                while t_base < t_end:
                    ts_idx = t_base + (o_pw // W)
                    w_idx = o_pw % W
                    m_pw = ts_idx < t_end
                    pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                    fh = tl.load(first_hit_ptr + pw_off, mask=m_pw, other=0)
                    fh_mask = m_pw & (fh != 0)
                    slots = tl.load(idx_w_ptr + pw_off, mask=fh_mask, other=0).to(tl.int64)
                    u_ptrs = (
                        S_undo_ptr
                        + pw_off[:, None, None] * (R_dim * V)
                        + o_r[None, :, None] * V
                        + o_v[None, None, :]
                    )
                    u_tiles = tl.load(
                        u_ptrs,
                        mask=fh_mask[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        other=0.0,
                    ).to(tl.float32)
                    u_gen = tl.load(
                        undo_gen_ptr + undo_gen_chunk + ts_idx * W + w_idx, mask=fh_mask, other=-1
                    )
                    s_ptrs = (
                        S_work_ptr
                        + s_bg_base
                        + slots[:, None, None] * (R_dim * V)
                        + o_r[None, :, None] * V
                        + o_v[None, None, :]
                    )
                    tl.store(
                        s_ptrs,
                        u_tiles,
                        mask=fh_mask[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        cache_modifier=".cg",
                    )
                    tl.debug_barrier()
                    tl.store(slot_gen_ptr + gen_base + slots, u_gen, mask=fh_mask)
                    t_base += BT_SUB_W
                tl.debug_barrier()

                # --- Step B2: dO -> dGqk, dV_new (intra + vectorized inter from dS_next), and d_kw_end ---
                b_dO = tl.load(
                    dO_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    mask=in_run[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_vnew = tl.load(
                    V_new_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    mask=in_run[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_Gqk = tl.load(
                    Gqk_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :],
                    mask=in_run[:, None] & in_run[None, :],
                    other=0.0,
                ).to(tl.float32)

                b_dGqk = tl.dot(b_dO, tl.trans(b_vnew), input_precision="ieee")
                tl.atomic_add(
                    dGqk_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :],
                    b_dGqk,
                    mask=in_run[:, None] & in_run[None, :],
                )

                b_dVnew_intra = tl.dot(tl.trans(b_Gqk), b_dO, input_precision="ieee")
                tl.store(
                    dV_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    b_dVnew_intra.to(dV_ptr.dtype.element_ty),
                    mask=in_run[:, None] & m_v[None, :],
                )
                tl.debug_barrier()

                # Vectorized inter-chunk contribution from dS_next on active write slots (dS_work is read-only here!)
                t_base = t_start
                while t_base < t_end:
                    o_ts = t_base + o_ts_w
                    m_ts = o_ts < t_end
                    ts_idx = t_base + (o_pw // W)
                    w_idx = o_pw % W
                    m_pw = ts_idx < t_end
                    pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                    slots = tl.load(idx_w_ptr + pw_off, mask=m_pw, other=0).to(tl.int64)
                    dg_cur = tl.load(dslot_gen_ptr + gen_base + slots, mask=m_pw, other=-1)
                    hit_ds = m_pw & (dg_cur == cur_seg)
                    ds_ptrs = (
                        dS_work_ptr
                        + s_bg_base
                        + slots[:, None, None] * (R_dim * V)
                        + o_r[None, :, None] * V
                        + o_v[None, None, :]
                    )
                    ds_tiles = tl.load(
                        ds_ptrs,
                        mask=hit_ds[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        other=0.0,
                        cache_modifier=".cg",
                    ).to(tl.float32)

                    kw_e = tl.load(
                        kw_end_ptr + pw_off[:, None] * R_dim + o_r[None, :],
                        mask=hit_ds[:, None] & m_r[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    vnew = tl.load(
                        V_new_ptr + (chunk_off * BT + ts_idx)[:, None] * V + o_v[None, :],
                        mask=hit_ds[:, None] & m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)

                    dvnew_pw = tl.sum(ds_tiles * kw_e[:, :, None], axis=1)
                    dvnew_add = tl.sum(tl.reshape(dvnew_pw, [BT_SUB_W, W, BV]), axis=1)
                    dv_ptrs = dV_ptr + (chunk_off * BT + o_ts)[:, None] * V + o_v[None, :]
                    dv_cur = tl.load(dv_ptrs, mask=m_ts[:, None] & m_v[None, :], other=0.0).to(
                        tl.float32
                    )
                    tl.store(
                        dv_ptrs,
                        (dv_cur + dvnew_add).to(dV_ptr.dtype.element_ty),
                        mask=m_ts[:, None] & m_v[None, :],
                    )

                    dkw_e = tl.sum(ds_tiles * vnew[:, None, :], axis=2)
                    tl.atomic_add(
                        d_kw_end_ptr + pw_off[:, None] * R_dim + o_r[None, :],
                        dkw_e,
                        mask=hit_ds[:, None] & m_r[None, :],
                    )
                    t_base += BT_SUB_W
                tl.debug_barrier()

                # --- Step B3: Backprop through V_new = A @ (beta * (V - H_write)) ---
                b_dVnew = tl.load(
                    dV_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    mask=in_run[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_v = tl.load(
                    v_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    mask=in_run[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_hw = tl.load(
                    H_write_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    mask=in_run[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_beta = tl.load(beta_ptr + chunk_off * BT + o_t, mask=in_run, other=0.0).to(
                    tl.float32
                )
                b_diff = b_v - b_hw
                b_rhs = tl.where(in_run[:, None], b_beta[:, None] * b_diff, 0.0)

                b_dA = tl.dot(b_dVnew, tl.trans(b_rhs), input_precision="ieee")
                tl.atomic_add(
                    dA_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :],
                    b_dA,
                    mask=in_run[:, None] & in_run[None, :],
                )

                b_A = tl.load(
                    A_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :],
                    mask=in_run[:, None] & in_run[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_dB = tl.dot(tl.trans(b_A), b_dVnew, input_precision="ieee")

                b_dbeta = tl.sum(b_dB * b_diff, axis=1)
                tl.atomic_add(d_beta_ptr + chunk_off * BT + o_t, b_dbeta, mask=in_run)

                b_dV = tl.where(in_run[:, None], b_beta[:, None] * b_dB, 0.0)
                tl.store(
                    dV_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    b_dV.to(dV_ptr.dtype.element_ty),
                    mask=in_run[:, None] & m_v[None, :],
                )
                tl.debug_barrier()

                # --- Step B4: Vectorized decay dS_next -> D_end * dS_next & d_dend (strictly disjoint fh != 0!) ---
                if USE_DECAY:
                    t_base = t_start
                    while t_base < t_end:
                        ts_idx = t_base + (o_pw // W)
                        w_idx = o_pw % W
                        m_pw = ts_idx < t_end
                        pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                        fh = tl.load(first_hit_ptr + pw_off, mask=m_pw, other=0)
                        fh_mask = m_pw & (fh != 0)
                        slots = tl.load(idx_w_ptr + pw_off, mask=fh_mask, other=0).to(tl.int64)
                        dg_cur = tl.load(dslot_gen_ptr + gen_base + slots, mask=fh_mask, other=-1)
                        act_d = fh_mask & (dg_cur == cur_seg)

                        ds_ptrs = (
                            dS_work_ptr
                            + s_bg_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        ds_tiles = tl.load(
                            ds_ptrs,
                            mask=act_d[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                            other=0.0,
                            cache_modifier=".cg",
                        ).to(tl.float32)

                        g_cur = tl.load(slot_gen_ptr + gen_base + slots, mask=act_d, other=-1)
                        hit_s = act_d & (g_cur == cur_seg)
                        s_ptrs = (
                            S_work_ptr
                            + s_bg_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        live_s = tl.load(
                            s_ptrs,
                            mask=hit_s[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                            other=0.0,
                            cache_modifier=".cg",
                        ).to(tl.float32)
                        if USE_INIT:
                            need_i = act_d & (g_cur != cur_seg)
                            i_ptrs = (
                                init_state_ptr
                                + init_g_base
                                + slots[:, None, None] * (R_dim * V)
                                + o_r[None, :, None] * V
                                + o_v[None, None, :]
                            )
                            init_s = tl.load(
                                i_ptrs,
                                mask=need_i[:, None, None]
                                & m_r[None, :, None]
                                & m_v[None, None, :],
                                other=0.0,
                            ).to(tl.float32)
                            sp_tiles = tl.where(hit_s[:, None, None], live_s, init_s)
                        else:
                            sp_tiles = live_s

                        ddend = tl.sum(tl.sum(sp_tiles * ds_tiles, axis=2), axis=1)
                        tl.atomic_add(d_dend_ptr + pw_off, ddend, mask=act_d)
                        dend = tl.load(d_end_w_ptr + pw_off, mask=act_d, other=1.0).to(tl.float32)
                        tl.store(
                            ds_ptrs,
                            ds_tiles * dend[:, None, None],
                            mask=act_d[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                            cache_modifier=".cg",
                        )
                        t_base += BT_SUB_W
                    tl.debug_barrier()

                # --- Step B5w_a: Prepare unique write slots in dS_work (flush stale doc grad to d_init if USE_INIT) ---
                t_base = t_start
                while t_base < t_end:
                    ts_idx = t_base + (o_pw // W)
                    w_idx = o_pw % W
                    m_pw = ts_idx < t_end
                    pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                    fh = tl.load(first_hit_ptr + pw_off, mask=m_pw, other=0)
                    fh_mask = m_pw & (fh != 0)
                    slots = tl.load(idx_w_ptr + pw_off, mask=fh_mask, other=0).to(tl.int64)
                    dg_cur = tl.load(dslot_gen_ptr + gen_base + slots, mask=fh_mask, other=-1)
                    prep_w = fh_mask & (dg_cur != cur_seg)
                    ds_ptrs = (
                        dS_work_ptr
                        + s_bg_base
                        + slots[:, None, None] * (R_dim * V)
                        + o_r[None, :, None] * V
                        + o_v[None, None, :]
                    )
                    if USE_INIT:
                        flush_w = prep_w & (dg_cur >= 0)
                        old_ds = tl.load(
                            ds_ptrs,
                            mask=flush_w[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                            other=0.0,
                            cache_modifier=".cg",
                        ).to(tl.float32)
                        di_ptrs = (
                            d_init_ptr
                            + init_g_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        tl.atomic_add(
                            di_ptrs,
                            old_ds,
                            mask=flush_w[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        )
                    tl.store(
                        ds_ptrs,
                        tl.zeros([P_W, R_PAD, BV], dtype=tl.float32),
                        mask=prep_w[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        cache_modifier=".cg",
                    )
                    tl.debug_barrier()
                    tl.store(
                        dslot_gen_ptr + gen_base + slots,
                        tl.full([P_W], cur_seg, dtype=tl.int32),
                        mask=prep_w,
                    )
                    t_base += BT_SUB_W
                tl.debug_barrier()

                # --- Step B5w_b: Vectorized H_write grads -> d_kw_pre + atomic_add dS_work (skip beta==0 when alpha==1!) ---
                t_base = t_start
                while t_base < t_end:
                    ts_idx = t_base + (o_pw // W)
                    w_idx = o_pw % W
                    m_pw = ts_idx < t_end
                    pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                    b_tok = tl.load(beta_ptr + chunk_off * BT + ts_idx, mask=m_pw, other=0.0).to(
                        tl.float32
                    )
                    if USE_DECAY or (tl.max(tl.abs(b_tok)) != 0.0):
                        active_pw = m_pw if USE_DECAY else (m_pw & (b_tok != 0.0))
                        slots = tl.load(idx_w_ptr + pw_off, mask=active_pw, other=0).to(tl.int64)
                        kw_p = tl.load(
                            kw_pre_ptr + pw_off[:, None] * R_dim + o_r[None, :],
                            mask=active_pw[:, None] & m_r[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        dhw = -tl.load(
                            dV_ptr + (chunk_off * BT + ts_idx)[:, None] * V + o_v[None, :],
                            mask=active_pw[:, None] & m_v[None, :],
                            other=0.0,
                        ).to(tl.float32)

                        g_cur = tl.load(slot_gen_ptr + gen_base + slots, mask=active_pw, other=-1)
                        hit_s = active_pw & (g_cur == cur_seg)
                        s_ptrs = (
                            S_work_ptr
                            + s_bg_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        live_s = tl.load(
                            s_ptrs,
                            mask=hit_s[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                            other=0.0,
                            cache_modifier=".cg",
                        ).to(tl.float32)
                        if USE_INIT:
                            need_i = active_pw & (g_cur != cur_seg)
                            i_ptrs = (
                                init_state_ptr
                                + init_g_base
                                + slots[:, None, None] * (R_dim * V)
                                + o_r[None, :, None] * V
                                + o_v[None, None, :]
                            )
                            init_s = tl.load(
                                i_ptrs,
                                mask=need_i[:, None, None]
                                & m_r[None, :, None]
                                & m_v[None, None, :],
                                other=0.0,
                            ).to(tl.float32)
                            sp_tiles = tl.where(hit_s[:, None, None], live_s, init_s)
                        else:
                            sp_tiles = live_s

                        dkw_p = tl.sum(sp_tiles * dhw[:, None, :], axis=2)
                        tl.atomic_add(
                            d_kw_pre_ptr + pw_off[:, None] * R_dim + o_r[None, :],
                            dkw_p,
                            mask=active_pw[:, None] & m_r[None, :],
                        )

                        ds_ptrs = (
                            dS_work_ptr
                            + s_bg_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        tl.atomic_add(
                            ds_ptrs,
                            kw_p[:, :, None] * dhw[:, None, :],
                            mask=active_pw[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        )
                    t_base += BT_SUB_W
                tl.debug_barrier()

                # --- Step B5r_a: Prepare unique read slots in dS_work (auto-skips slots already set to cur_seg!) ---
                t_base = t_start
                while t_base < t_end:
                    ts_idx = t_base + (o_pr // R_mat)
                    r_idx = o_pr % R_mat
                    m_pr = ts_idx < t_end
                    pr_off = (chunk_off * BT + ts_idx).to(tl.int64) * R_mat + r_idx

                    fhr = tl.load(first_hit_r_ptr + pr_off, mask=m_pr, other=0)
                    fhr_mask = m_pr & (fhr != 0)
                    slots = tl.load(idx_r_ptr + pr_off, mask=fhr_mask, other=0).to(tl.int64)
                    dg_cur = tl.load(dslot_gen_ptr + gen_base + slots, mask=fhr_mask, other=-1)
                    prep_r = fhr_mask & (dg_cur != cur_seg)
                    ds_ptrs = (
                        dS_work_ptr
                        + s_bg_base
                        + slots[:, None, None] * (R_dim * V)
                        + o_r[None, :, None] * V
                        + o_v[None, None, :]
                    )
                    if USE_INIT:
                        flush_r = prep_r & (dg_cur >= 0)
                        old_ds = tl.load(
                            ds_ptrs,
                            mask=flush_r[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                            other=0.0,
                            cache_modifier=".cg",
                        ).to(tl.float32)
                        di_ptrs = (
                            d_init_ptr
                            + init_g_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        tl.atomic_add(
                            di_ptrs,
                            old_ds,
                            mask=flush_r[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        )
                    tl.store(
                        ds_ptrs,
                        tl.zeros([P_R, R_PAD, BV], dtype=tl.float32),
                        mask=prep_r[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        cache_modifier=".cg",
                    )
                    tl.debug_barrier()
                    tl.store(
                        dslot_gen_ptr + gen_base + slots,
                        tl.full([P_R], cur_seg, dtype=tl.int32),
                        mask=prep_r,
                    )
                    t_base += BT_SUB_R
                tl.debug_barrier()

                # --- Step B5r_b: Vectorized H_read grads -> d_qr_pre + atomic_add dS_work ---
                t_base = t_start
                while t_base < t_end:
                    ts_idx = t_base + (o_pr // R_mat)
                    r_idx = o_pr % R_mat
                    m_pr = ts_idx < t_end
                    pr_off = (chunk_off * BT + ts_idx).to(tl.int64) * R_mat + r_idx

                    slots = tl.load(idx_r_ptr + pr_off, mask=m_pr, other=0).to(tl.int64)
                    qr_p = tl.load(
                        qr_pre_ptr + pr_off[:, None] * R_dim + o_r[None, :],
                        mask=m_pr[:, None] & m_r[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dhr = tl.load(
                        dO_ptr + (chunk_off * BT + ts_idx)[:, None] * V + o_v[None, :],
                        mask=m_pr[:, None] & m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)

                    g_cur = tl.load(slot_gen_ptr + gen_base + slots, mask=m_pr, other=-1)
                    hit_s = m_pr & (g_cur == cur_seg)
                    s_ptrs = (
                        S_work_ptr
                        + s_bg_base
                        + slots[:, None, None] * (R_dim * V)
                        + o_r[None, :, None] * V
                        + o_v[None, None, :]
                    )
                    live_s = tl.load(
                        s_ptrs,
                        mask=hit_s[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        other=0.0,
                        cache_modifier=".cg",
                    ).to(tl.float32)
                    if USE_INIT:
                        need_i = m_pr & (g_cur != cur_seg)
                        i_ptrs = (
                            init_state_ptr
                            + init_g_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        init_s = tl.load(
                            i_ptrs,
                            mask=need_i[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                            other=0.0,
                        ).to(tl.float32)
                        sp_tiles = tl.where(hit_s[:, None, None], live_s, init_s)
                    else:
                        sp_tiles = live_s

                    dqr_p = tl.sum(sp_tiles * dhr[:, None, :], axis=2)
                    tl.atomic_add(
                        d_qr_pre_ptr + pr_off[:, None] * R_dim + o_r[None, :],
                        dqr_p,
                        mask=m_pr[:, None] & m_r[None, :],
                    )

                    ds_ptrs = (
                        dS_work_ptr
                        + s_bg_base
                        + slots[:, None, None] * (R_dim * V)
                        + o_r[None, :, None] * V
                        + o_v[None, None, :]
                    )
                    tl.atomic_add(
                        ds_ptrs,
                        qr_p[:, :, None] * dhr[:, None, :],
                        mask=m_pr[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                    )
                    t_base += BT_SUB_R
                tl.debug_barrier()

            t_end = t_start
    # Final live dS_work entries for USE_INIT=True are flushed in parallel by the host epilogue.


@triton.jit
def _intra_chunk_bwd_kernel(
    A_ptr,  # [BG, NT, BT, BT] fp32
    dA_ptr,  # [BG, NT, BT, BT] fp32
    dGqk_ptr,  # [BG, NT, BT, BT] fp32
    idx_w_ptr,  # [BG, NT, BT, W] int32
    gamma_w_ptr,  # [BG, NT, BT, W]
    k_loc_ptr,  # [BG, NT, BT, R_dim]
    idx_r_ptr,  # [BG, NT, BT, R_mat] int32
    gamma_r_ptr,  # [BG, NT, BT, R_mat]
    q_loc_ptr,  # [BG, NT, BT, R_dim]
    beta_ptr,  # [BG, NT, BT]
    log_alpha_ptr,  # [BG, NT, BT] or dummy
    seg_id_ptr,  # [BG, NT, BT] int32
    d_pre_w_ptr,  # [BG, NT, BT, W] fp32
    d_end_w_ptr,  # [BG, NT, BT, W] fp32
    d_read_ptr,  # [BG, NT, BT, R_mat] fp32
    first_hit_ptr,  # [BG, NT, BT, W] int8
    d_kw_pre_ptr,  # [BG, NT, BT, W, R_dim] fp32
    d_qr_pre_ptr,  # [BG, NT, BT, R_mat, R_dim] fp32
    d_kw_end_ptr,  # [BG, NT, BT, W, R_dim] fp32
    d_dend_ptr,  # [BG, NT, BT, W] fp32
    # Final grads:
    dk_loc_ptr,  # [BG, NT, BT, R_dim]
    dq_loc_ptr,  # [BG, NT, BT, R_dim]
    dgamma_w_ptr,  # [BG, NT, BT, W]
    dgamma_r_ptr,  # [BG, NT, BT, R_mat]
    dbeta_ptr,  # [BG, NT, BT] fp32 (adds intra-chunk L contribution)
    dlog_alpha_ptr,  # [BG, NT, BT] fp32 or dummy
    BG,
    NT,
    W_rt,
    R_rt,
    BT: tl.constexpr,
    R_dim: tl.constexpr,
    R_PAD: tl.constexpr,
    R_DOT_PAD: tl.constexpr,
    USE_DECAY: tl.constexpr,
):
    """Exact intra-chunk adjoint from (dA, dGqk, d_kw_pre, d_qr_pre, d_kw_end, d_dend) to inputs."""
    i_c = tl.program_id(0)
    i_bg = tl.program_id(1)
    if i_c >= NT or i_bg >= BG:
        return

    chunk_off = (i_bg * NT + i_c).to(tl.int64)
    o_t = tl.arange(0, BT)
    o_r = tl.arange(0, R_DOT_PAD)
    m_r = o_r < R_dim

    seg = tl.load(seg_id_ptr + chunk_off * BT + o_t)
    valid = seg >= 0
    same_seg = (seg[:, None] == seg[None, :]) & valid[:, None] & valid[None, :]
    strict_lower = (o_t[:, None] > o_t[None, :]) & same_seg
    causal_mask = (o_t[:, None] >= o_t[None, :]) & same_seg

    beta = tl.where(valid, tl.load(beta_ptr + chunk_off * BT + o_t).to(tl.float32), 0.0)
    if R_dim == 1:
        k_loc = tl.full([BT, R_DOT_PAD], 1.0, dtype=tl.float32)
        q_loc = tl.full([BT, R_DOT_PAD], 1.0, dtype=tl.float32)
        k_dot = tl.full([BT, BT], 1.0, dtype=tl.float32)
        qk_dot = tl.full([BT, BT], 1.0, dtype=tl.float32)
    else:
        k_loc = tl.load(
            k_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            mask=m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        q_loc = tl.load(
            q_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            mask=m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        k_dot = tl.dot(k_loc, tl.trans(k_loc), input_precision="ieee")
        qk_dot = tl.dot(q_loc, tl.trans(k_loc), input_precision="ieee")

    # 1. Exact inverse adjoint: dL = -(A^T @ dA @ A^T) masked to strict_lower
    A = tl.load(A_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :]).to(tl.float32)
    dA = tl.load(dA_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :]).to(tl.float32)
    dL = -tl.dot(
        tl.dot(tl.trans(A), dA, input_precision="ieee"), tl.trans(A), input_precision="ieee"
    )
    dL = tl.where(strict_lower, dL, 0.0)

    dGqk = tl.where(
        causal_mask,
        tl.load(dGqk_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :]).to(tl.float32),
        0.0,
    )

    # Reconstruct O_kk (overlap * ratio) and O_qk (overlap * ratio) for dot-product & beta grads
    O_kk = tl.zeros([BT, BT], dtype=tl.float32)
    O_qk = tl.zeros([BT, BT], dtype=tl.float32)

    for m in range(W_rt):
        iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
        gw_m = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m).to(tl.float32)
        d_pre_m = tl.load(d_pre_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
        for n in range(W_rt):
            iw_n = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n)
            gw_n = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n).to(tl.float32)
            match_kk = (iw_m[:, None] == iw_n[None, :]) & strict_lower
            if USE_DECAY:
                d_pre_n = tl.load(d_pre_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n)
                ratio = d_pre_m[:, None] / tl.maximum(d_pre_n[None, :], 1e-12)
                O_kk += tl.where(match_kk, gw_m[:, None] * gw_n[None, :] * ratio, 0.0)
            else:
                O_kk += tl.where(match_kk, gw_m[:, None] * gw_n[None, :], 0.0)

    for n in range(R_rt):
        ir_n = tl.load(idx_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n)
        gr_n = tl.load(gamma_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n).to(tl.float32)
        d_rd_n = tl.load(d_read_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n)
        for m in range(W_rt):
            iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
            gw_m = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m).to(tl.float32)
            match_rk = (ir_n[:, None] == iw_m[None, :]) & causal_mask
            if USE_DECAY:
                d_pre_m = tl.load(d_pre_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
                ratio = d_rd_n[:, None] / tl.maximum(d_pre_m[None, :], 1e-12)
                O_qk += tl.where(match_rk, gr_n[:, None] * gw_m[None, :] * ratio, 0.0)
            else:
                O_qk += tl.where(match_rk, gr_n[:, None] * gw_m[None, :], 0.0)

    # dbeta from L_mat = beta[:, None] * k_dot * O_kk
    dbeta_old = tl.load(dbeta_ptr + chunk_off * BT + o_t).to(tl.float32)
    dbeta_intra = tl.sum(dL * k_dot * O_kk, axis=1)
    tl.store(dbeta_ptr + chunk_off * BT + o_t, tl.where(valid, dbeta_old + dbeta_intra, 0.0))

    # dk_loc and dq_loc from L_mat and Gqk_mat
    d_kdot = dL * beta[:, None] * O_kk
    d_qkdot = dGqk * O_qk
    if R_dim > 1:
        dk_acc = tl.dot(d_kdot + tl.trans(d_kdot), k_loc, input_precision="ieee") + tl.dot(
            tl.trans(d_qkdot), q_loc, input_precision="ieee"
        )
        dq_acc = tl.dot(d_qkdot, k_loc, input_precision="ieee")
    else:
        dk_acc = tl.zeros([BT, R_DOT_PAD], dtype=tl.float32)
        dq_acc = tl.zeros([BT, R_DOT_PAD], dtype=tl.float32)

    # Accumulate grads wrt log_alpha (in log space: d(exp(log_x)) * exp(log_x) = d_log_x)
    dla_acc = tl.zeros([BT], dtype=tl.float32)

    # Grads wrt gamma_w, k_loc, and log_alpha from kw_pre, kw_end, L_mat, Gqk_mat, d_dend
    d_Okk = dL * beta[:, None] * k_dot
    d_Oqk = dGqk * qk_dot

    for m in range(W_rt):
        iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
        gw_m = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m).to(tl.float32)
        d_pre_m = tl.load(d_pre_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
        d_end_m = tl.load(d_end_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
        ratio_end_m = d_end_m / tl.maximum(d_pre_m, 1e-12)

        dkw_p_m = tl.load(
            d_kw_pre_ptr
            + (chunk_off * BT + o_t)[:, None] * (W_rt * R_dim)
            + m * R_dim
            + o_r[None, :],
            mask=m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        dkw_e_m = tl.load(
            d_kw_end_ptr
            + (chunk_off * BT + o_t)[:, None] * (W_rt * R_dim)
            + m * R_dim
            + o_r[None, :],
            mask=m_r[None, :],
            other=0.0,
        ).to(tl.float32)

        if R_dim > 1:
            dk_acc += dkw_p_m * (d_pre_m * gw_m)[:, None] + dkw_e_m * (ratio_end_m * gw_m)[:, None]

        # Inter-chunk contribution to dgamma_w[:, m]
        p_dot = tl.sum(dkw_p_m * k_loc, axis=1)  # [BT]
        e_dot = tl.sum(dkw_e_m * k_loc, axis=1)  # [BT]
        dgw_m = d_pre_m * p_dot + ratio_end_m * e_dot

        # Log-decay sensitivity wrt log(d_pre_m) and log(d_end_m)
        dlog_pre_m = d_pre_m * gw_m * p_dot - ratio_end_m * gw_m * e_dot
        dlog_end_m = ratio_end_m * gw_m * e_dot
        if USE_DECAY:
            fh_m = tl.load(first_hit_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
            ddend_m = tl.load(d_dend_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
            dlog_end_m += tl.where(fh_m != 0, ddend_m * d_end_m, 0.0)

        # Intra-chunk L_mat contributions (both row t and col s!)
        for n in range(W_rt):
            iw_n = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n)
            gw_n = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n).to(tl.float32)
            d_pre_n = tl.load(d_pre_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n)

            match_row = (iw_m[:, None] == iw_n[None, :]) & strict_lower
            match_col = (iw_n[:, None] == iw_m[None, :]) & strict_lower
            if USE_DECAY:
                ratio_row = d_pre_m[:, None] / tl.maximum(d_pre_n[None, :], 1e-12)
                ratio_col = d_pre_n[:, None] / tl.maximum(d_pre_m[None, :], 1e-12)
                term_row = tl.where(match_row, d_Okk * gw_n[None, :] * ratio_row, 0.0)
                term_col = tl.where(match_col, d_Okk * gw_n[:, None] * ratio_col, 0.0)
                dgw_m += tl.sum(term_row, axis=1) + tl.sum(term_col, axis=0)
                dlog_pre_m += tl.sum(term_row * gw_m[:, None], axis=1) - tl.sum(
                    term_col * gw_m[None, :], axis=0
                )
            else:
                dgw_m += tl.sum(tl.where(match_row, d_Okk * gw_n[None, :], 0.0), axis=1)
                dgw_m += tl.sum(tl.where(match_col, d_Okk * gw_n[:, None], 0.0), axis=0)

        # Intra-chunk Gqk_mat contributions (col s -> write slot m)
        for n in range(R_rt):
            ir_n = tl.load(idx_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n)
            gr_n = tl.load(gamma_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n).to(tl.float32)
            d_rd_n = tl.load(d_read_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n)
            match_rk = (ir_n[:, None] == iw_m[None, :]) & causal_mask
            if USE_DECAY:
                ratio_rk = d_rd_n[:, None] / tl.maximum(d_pre_m[None, :], 1e-12)
                term_rk = tl.where(match_rk, d_Oqk * gr_n[:, None] * ratio_rk, 0.0)
                dgw_m += tl.sum(term_rk, axis=0)
                dlog_pre_m -= tl.sum(term_rk * gw_m[None, :], axis=0)
            else:
                dgw_m += tl.sum(tl.where(match_rk, d_Oqk * gr_n[:, None], 0.0), axis=0)

        tl.store(
            dgamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m,
            tl.where(valid, dgw_m, 0.0).to(dgamma_w_ptr.dtype.element_ty),
        )

        # Scatter dlog_pre_m and dlog_end_m back to dla_acc[u]
        if USE_DECAY:
            for n in range(W_rt):
                iw_n = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n)
                match = (iw_m[:, None] == iw_n[None, :]) & same_seg
                le_match = match & (o_t[None, :] <= o_t[:, None])
                dla_acc += tl.sum(tl.where(le_match, dlog_pre_m[:, None], 0.0), axis=0)
                dla_acc += tl.sum(tl.where(match, dlog_end_m[:, None], 0.0), axis=0)

    # Grads wrt gamma_r, q_loc, and log_alpha from qr_pre and Gqk_mat
    for n in range(R_rt):
        ir_n = tl.load(idx_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n)
        gr_n = tl.load(gamma_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n).to(tl.float32)
        d_rd_n = tl.load(d_read_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n)

        dqr_p_n = tl.load(
            d_qr_pre_ptr
            + (chunk_off * BT + o_t)[:, None] * (R_rt * R_dim)
            + n * R_dim
            + o_r[None, :],
            mask=m_r[None, :],
            other=0.0,
        ).to(tl.float32)

        if R_dim > 1:
            dq_acc += dqr_p_n * (d_rd_n * gr_n)[:, None]

        rd_dot = tl.sum(dqr_p_n * q_loc, axis=1)
        dgr_n = d_rd_n * rd_dot
        dlog_rd_n = d_rd_n * gr_n * rd_dot

        for m in range(W_rt):
            iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
            gw_m = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m).to(tl.float32)
            d_pre_m = tl.load(d_pre_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
            match_rk = (ir_n[:, None] == iw_m[None, :]) & causal_mask
            if USE_DECAY:
                ratio_rk = d_rd_n[:, None] / tl.maximum(d_pre_m[None, :], 1e-12)
                term_rk = tl.where(match_rk, d_Oqk * gw_m[None, :] * ratio_rk, 0.0)
                dgr_n += tl.sum(term_rk, axis=1)
                dlog_rd_n += tl.sum(term_rk * gr_n[:, None], axis=1)
            else:
                dgr_n += tl.sum(tl.where(match_rk, d_Oqk * gw_m[None, :], 0.0), axis=1)

        tl.store(
            dgamma_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n,
            tl.where(valid, dgr_n, 0.0).to(dgamma_r_ptr.dtype.element_ty),
        )

        if USE_DECAY:
            for m in range(W_rt):
                iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
                match_rk = (ir_n[:, None] == iw_m[None, :]) & causal_mask
                dla_acc += tl.sum(tl.where(match_rk, dlog_rd_n[:, None], 0.0), axis=0)

    if R_dim > 1:
        tl.store(
            dk_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            tl.where(valid[:, None], dk_acc, 0.0).to(dk_loc_ptr.dtype.element_ty),
            mask=m_r[None, :],
        )
        tl.store(
            dq_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            tl.where(valid[:, None], dq_acc, 0.0).to(dq_loc_ptr.dtype.element_ty),
            mask=m_r[None, :],
        )
    else:
        tl.store(
            dk_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            tl.zeros([BT, R_DOT_PAD], dtype=dk_loc_ptr.dtype.element_ty),
            mask=m_r[None, :],
        )
        tl.store(
            dq_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            tl.zeros([BT, R_DOT_PAD], dtype=dq_loc_ptr.dtype.element_ty),
            mask=m_r[None, :],
        )

    if USE_DECAY:
        tl.store(dlog_alpha_ptr + chunk_off * BT + o_t, tl.where(valid, dla_acc, 0.0))


# --- Multi-CTA parallel intra-chunk backward kernels for large W / R_mat (> 8) ---


@triton.jit
def _intra_bwd_p1_prep_kernel(
    A_ptr,  # [BG, NT, BT, BT] fp32
    dA_ptr,  # [BG, NT, BT, BT] fp32
    dGqk_ptr,  # [BG, NT, BT, BT] fp32
    k_loc_ptr,  # [BG, NT, BT, R_dim]
    q_loc_ptr,  # [BG, NT, BT, R_dim]
    beta_ptr,  # [BG, NT, BT]
    seg_id_ptr,  # [BG, NT, BT] int32
    dbeta_ptr,  # [BG, NT, BT] fp32 (in/out: mask invalid tokens before atomic_add)
    dk_loc_ptr,  # [BG, NT, BT, R_dim] (zeroed if R_dim==1)
    dq_loc_ptr,  # [BG, NT, BT, R_dim] (zeroed if R_dim==1)
    dL_out_ptr,  # [BG, NT, BT, BT] fp32
    dL_kdot_ptr,  # [BG, NT, BT, BT] fp32
    d_Okk_out_ptr,  # [BG, NT, BT, BT] fp32
    d_Oqk_out_ptr,  # [BG, NT, BT, BT] fp32
    dGqk_clean_ptr,  # [BG, NT, BT, BT] fp32
    BG,
    NT,
    BT: tl.constexpr,
    R_dim: tl.constexpr,
    R_DOT_PAD: tl.constexpr,
):
    i_c = tl.program_id(0)
    i_bg = tl.program_id(1)
    if i_c >= NT or i_bg >= BG:
        return

    chunk_off = (i_bg * NT + i_c).to(tl.int64)
    o_t = tl.arange(0, BT)
    o_r = tl.arange(0, R_DOT_PAD)
    m_r = o_r < R_dim

    seg = tl.load(seg_id_ptr + chunk_off * BT + o_t)
    valid = seg >= 0
    same_seg = (seg[:, None] == seg[None, :]) & valid[:, None] & valid[None, :]
    strict_lower = (o_t[:, None] > o_t[None, :]) & same_seg
    causal_mask = (o_t[:, None] >= o_t[None, :]) & same_seg

    beta = tl.where(valid, tl.load(beta_ptr + chunk_off * BT + o_t).to(tl.float32), 0.0)
    if R_dim == 1:
        k_dot = tl.full([BT, BT], 1.0, dtype=tl.float32)
        qk_dot = tl.full([BT, BT], 1.0, dtype=tl.float32)
    else:
        k_loc = tl.load(
            k_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            mask=m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        q_loc = tl.load(
            q_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            mask=m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        k_dot = tl.dot(k_loc, tl.trans(k_loc), input_precision="ieee")
        qk_dot = tl.dot(q_loc, tl.trans(k_loc), input_precision="ieee")

    A = tl.load(A_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :]).to(tl.float32)
    dA = tl.load(dA_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :]).to(tl.float32)
    dL = -tl.dot(
        tl.dot(tl.trans(A), dA, input_precision="ieee"), tl.trans(A), input_precision="ieee"
    )
    dL = tl.where(strict_lower, dL, 0.0)

    dGqk = tl.where(
        causal_mask,
        tl.load(dGqk_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :]).to(tl.float32),
        0.0,
    )

    dL_kdot = dL * k_dot
    d_Okk = dL_kdot * beta[:, None]
    d_Oqk = dGqk * qk_dot

    mat_off = chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :]
    tl.store(dL_out_ptr + mat_off, dL)
    tl.store(dL_kdot_ptr + mat_off, dL_kdot)
    tl.store(d_Okk_out_ptr + mat_off, d_Okk)
    tl.store(d_Oqk_out_ptr + mat_off, d_Oqk)
    tl.store(dGqk_clean_ptr + mat_off, dGqk)

    dbeta_old = tl.load(dbeta_ptr + chunk_off * BT + o_t).to(tl.float32)
    tl.store(dbeta_ptr + chunk_off * BT + o_t, tl.where(valid, dbeta_old, 0.0))

    if R_dim == 1:
        tl.store(
            dk_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            tl.zeros([BT, R_DOT_PAD], dtype=dk_loc_ptr.dtype.element_ty),
            mask=m_r[None, :],
        )
        tl.store(
            dq_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            tl.zeros([BT, R_DOT_PAD], dtype=dq_loc_ptr.dtype.element_ty),
            mask=m_r[None, :],
        )


@triton.jit
def _intra_bwd_sorted_s1_kernel(
    sorted_keys_ptr,  # [C, NE] int64
    run_start_ptr,  # [C, NE] int32
    run_end_ptr,  # [C, NE] int32
    dL_ptr,  # [C, BT, BT] fp32
    dL_kdot_ptr,  # [C, BT, BT] fp32
    d_Okk_ptr,  # [C, BT, BT] fp32
    d_Oqk_ptr,  # [C, BT, BT] fp32
    dGqk_clean_ptr,  # [C, BT, BT] fp32
    gamma_w_ptr,  # [C, BT, W]
    k_loc_ptr,  # [C, BT, R_dim]
    gamma_r_ptr,  # [C, BT, R_mat]
    q_loc_ptr,  # [C, BT, R_dim]
    beta_ptr,  # [C, BT] fp32
    d_pre_w_ptr,  # [C, BT, W] fp32
    d_end_w_ptr,  # [C, BT, W] fp32
    d_read_ptr,  # [C, BT, R_mat] fp32
    first_hit_ptr,  # [C, BT, W] int8
    d_kw_pre_ptr,  # [C, BT, W, R_dim] fp32
    d_qr_pre_ptr,  # [C, BT, R_mat, R_dim] fp32
    d_kw_end_ptr,  # [C, BT, W, R_dim] fp32
    d_dend_ptr,  # [C, BT, W] fp32
    dk_buf_ptr,  # [C, BT, R_dim] fp32 (zero-init, atomic_add if R_dim > 1)
    dq_buf_ptr,  # [C, BT, R_dim] fp32 (zero-init, atomic_add if R_dim > 1)
    dgamma_w_ptr,  # [C, BT, W] (pre-init to 0)
    dgamma_r_ptr,  # [C, BT, R_mat] (pre-init to 0)
    dbeta_ptr,  # [C, BT] fp32 (atomic_add)
    dlog_pre_buf_ptr,  # [C, NE] fp32 (pre-init to 0)
    dlog_end_buf_ptr,  # [C, NE] fp32 (pre-init to 0)
    C,
    NE,
    W_rt,
    R_rt,
    BT: tl.constexpr,
    R_dim: tl.constexpr,
    BLOCK_E: tl.constexpr,
    USE_DECAY: tl.constexpr,
):
    pid_e = tl.program_id(0)
    c = tl.program_id(1).to(tl.int64)
    if c >= C:
        return

    o_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    in_b = o_e < NE
    c_ne = c * NE

    sk = tl.load(sorted_keys_ptr + c_ne + o_e.to(tl.int64), mask=in_b, other=0)
    seg_loc = (sk >> 38).to(tl.int32)
    valid_ev = in_b & (seg_loc > 0)

    t_k = ((sk >> 9) & 0x7F).to(tl.int32)
    is_read_k = ((sk >> 8) & 1).to(tl.int32)
    sub_k = (sk & 0xFF).to(tl.int32)

    valid_w = valid_ev & (is_read_k == 0)
    valid_r = valid_ev & (is_read_k == 1)
    w_off = c * (BT * W_rt) + (t_k * W_rt + sub_k).to(tl.int64)
    r_off = c * (BT * R_rt) + (t_k * R_rt + sub_k).to(tl.int64)

    gw_k = tl.load(gamma_w_ptr + w_off, mask=valid_w, other=0.0).to(tl.float32)
    d_pre_k = tl.load(d_pre_w_ptr + w_off, mask=valid_w, other=1.0).to(tl.float32)
    d_end_k = tl.load(d_end_w_ptr + w_off, mask=valid_w, other=1.0).to(tl.float32)
    ratio_end_k = d_end_k / tl.maximum(d_pre_k, 1e-12)

    gr_k = tl.load(gamma_r_ptr + r_off, mask=valid_r, other=0.0).to(tl.float32)
    d_rd_k = tl.load(d_read_ptr + r_off, mask=valid_r, other=1.0).to(tl.float32)

    if R_dim == 1:
        p_dot = tl.load(d_kw_pre_ptr + w_off, mask=valid_w, other=0.0).to(tl.float32)
        e_dot = tl.load(d_kw_end_ptr + w_off, mask=valid_w, other=0.0).to(tl.float32)
        rd_dot = tl.load(d_qr_pre_ptr + r_off, mask=valid_r, other=0.0).to(tl.float32)
    else:
        p_dot = tl.zeros([BLOCK_E], dtype=tl.float32)
        e_dot = tl.zeros([BLOCK_E], dtype=tl.float32)
        rd_dot = tl.zeros([BLOCK_E], dtype=tl.float32)
        for r_i in tl.static_range(R_dim):
            kl_r = tl.load(
                k_loc_ptr + (c * BT + t_k.to(tl.int64)) * R_dim + r_i, mask=valid_w, other=0.0
            ).to(tl.float32)
            dkwp_r = tl.load(d_kw_pre_ptr + w_off * R_dim + r_i, mask=valid_w, other=0.0).to(
                tl.float32
            )
            dkwe_r = tl.load(d_kw_end_ptr + w_off * R_dim + r_i, mask=valid_w, other=0.0).to(
                tl.float32
            )
            p_dot += dkwp_r * kl_r
            e_dot += dkwe_r * kl_r
            dk_base_r = dkwp_r * (d_pre_k * gw_k) + dkwe_r * (ratio_end_k * gw_k)
            tl.atomic_add(
                dk_buf_ptr + (c * BT + t_k.to(tl.int64)) * R_dim + r_i, dk_base_r, mask=valid_w
            )

            ql_r = tl.load(
                q_loc_ptr + (c * BT + t_k.to(tl.int64)) * R_dim + r_i, mask=valid_r, other=0.0
            ).to(tl.float32)
            dqrp_r = tl.load(d_qr_pre_ptr + r_off * R_dim + r_i, mask=valid_r, other=0.0).to(
                tl.float32
            )
            rd_dot += dqrp_r * ql_r
            dq_base_r = dqrp_r * (d_rd_k * gr_k)
            tl.atomic_add(
                dq_buf_ptr + (c * BT + t_k.to(tl.int64)) * R_dim + r_i, dq_base_r, mask=valid_r
            )

    dg_w = d_pre_k * p_dot + ratio_end_k * e_dot
    dlog_p_w = d_pre_k * gw_k * p_dot - ratio_end_k * gw_k * e_dot
    dlog_e_w = ratio_end_k * gw_k * e_dot
    if USE_DECAY:
        fh_k = tl.load(first_hit_ptr + w_off, mask=valid_w, other=0)
        ddend_k = tl.load(d_dend_ptr + w_off, mask=valid_w, other=0.0).to(tl.float32)
        dlog_e_w += tl.where(valid_w & (fh_k != 0), ddend_k * d_end_k, 0.0)

    dg_r = d_rd_k * rd_dot
    dlog_p_r = d_rd_k * gr_k * rd_dot

    dg_k = tl.where(valid_w, dg_w, dg_r)
    dlog_p_k = tl.where(valid_w, dlog_p_w, dlog_p_r)
    dlog_e_k = tl.where(valid_w, dlog_e_w, 0.0)

    rs = tl.load(run_start_ptr + c_ne + o_e.to(tl.int64), mask=valid_ev, other=0)
    re = tl.load(run_end_ptr + c_ne + o_e.to(tl.int64), mask=valid_ev, other=0)
    active_k = valid_ev & ((re - rs) >= 2)
    rlen = tl.where(active_k, re - rs, 0)
    tile_max = tl.max(rlen, axis=0)

    dbeta_add = tl.zeros([BLOCK_E], dtype=tl.float32)
    mat_base = c * (BT * BT)

    if R_dim > 1:
        beta_k = tl.load(beta_ptr + c * BT + t_k.to(tl.int64), mask=valid_w, other=0.0).to(
            tl.float32
        )

    for off in range(tile_max):
        j = rs + off
        m_j = active_k & (j < re)
        sk_j = tl.load(sorted_keys_ptr + c_ne + j.to(tl.int64), mask=m_j, other=0)
        t_j = ((sk_j >> 9) & 0x7F).to(tl.int32)
        is_read_j = ((sk_j >> 8) & 1).to(tl.int32)
        sub_j = (sk_j & 0xFF).to(tl.int32)

        w_off_j = c * (BT * W_rt) + (t_j * W_rt + sub_j).to(tl.int64)
        r_off_j = c * (BT * R_rt) + (t_j * R_rt + sub_j).to(tl.int64)

        # Subcase A1: write k, earlier write j (t_j < t_k) -> row t_k, col t_j
        is_a1 = m_j & valid_w & (is_read_j == 0) & (t_j < t_k)
        # Subcase A2: write k, later write j (t_j > t_k) -> row t_j, col t_k
        is_a2 = m_j & valid_w & (is_read_j == 0) & (t_j > t_k)
        # Subcase A3: write k, causal read j (t_j >= t_k) -> row t_j, col t_k
        is_a3 = m_j & valid_w & (is_read_j == 1) & (t_j >= t_k)
        # Subcase B1: read k, causal write j (t_j <= t_k) -> row t_k, col t_j
        is_b1 = m_j & valid_r & (is_read_j == 0) & (t_j <= t_k)

        need_wj = is_a1 | is_a2 | is_b1
        gw_j = tl.load(gamma_w_ptr + w_off_j, mask=need_wj, other=0.0).to(tl.float32)
        if USE_DECAY:
            dp_j = tl.load(d_pre_w_ptr + w_off_j, mask=need_wj, other=1.0).to(tl.float32)
        else:
            dp_j = tl.full([BLOCK_E], 1.0, dtype=tl.float32)

        # A1
        mat_kj = mat_base + (t_k * BT + t_j).to(tl.int64)
        dokk_a1 = tl.load(d_Okk_ptr + mat_kj, mask=is_a1, other=0.0).to(tl.float32)
        dlk_a1 = tl.load(dL_kdot_ptr + mat_kj, mask=is_a1, other=0.0).to(tl.float32)
        ratio_a1 = (d_pre_k / tl.maximum(dp_j, 1e-12)) if USE_DECAY else 1.0
        term_a1 = tl.where(is_a1, dokk_a1 * gw_j * ratio_a1, 0.0)
        okk_a1 = tl.where(is_a1, gw_k * gw_j * ratio_a1, 0.0)
        dg_k += term_a1
        dlog_p_k += term_a1 * gw_k
        dbeta_add += tl.where(is_a1, dlk_a1 * okk_a1, 0.0)

        # A2
        mat_jk = mat_base + (t_j * BT + t_k).to(tl.int64)
        dokk_a2 = tl.load(d_Okk_ptr + mat_jk, mask=is_a2, other=0.0).to(tl.float32)
        ratio_a2 = (dp_j / tl.maximum(d_pre_k, 1e-12)) if USE_DECAY else 1.0
        term_a2 = tl.where(is_a2, dokk_a2 * gw_j * ratio_a2, 0.0)
        dg_k += term_a2
        dlog_p_k -= term_a2 * gw_k

        # A3
        gr_j = tl.load(gamma_r_ptr + r_off_j, mask=is_a3, other=0.0).to(tl.float32)
        doqk_a3 = tl.load(d_Oqk_ptr + mat_jk, mask=is_a3, other=0.0).to(tl.float32)
        if USE_DECAY:
            drd_j = tl.load(d_read_ptr + r_off_j, mask=is_a3, other=1.0).to(tl.float32)
            ratio_a3 = drd_j / tl.maximum(d_pre_k, 1e-12)
        else:
            ratio_a3 = 1.0
        term_a3 = tl.where(is_a3, doqk_a3 * gr_j * ratio_a3, 0.0)
        dg_k += term_a3
        dlog_p_k -= term_a3 * gw_k

        # B1
        doqk_b1 = tl.load(d_Oqk_ptr + mat_kj, mask=is_b1, other=0.0).to(tl.float32)
        ratio_b1 = (d_rd_k / tl.maximum(dp_j, 1e-12)) if USE_DECAY else 1.0
        term_b1 = tl.where(is_b1, doqk_b1 * gw_j * ratio_b1, 0.0)
        dg_k += term_b1
        dlog_p_k += term_b1 * gr_k

        if R_dim > 1:
            dL_a1 = tl.load(dL_ptr + mat_kj, mask=is_a1, other=0.0).to(tl.float32)
            dkdot_a1 = tl.where(is_a1, dL_a1 * beta_k * okk_a1, 0.0)

            dL_a2 = tl.load(dL_ptr + mat_jk, mask=is_a2, other=0.0).to(tl.float32)
            beta_j = tl.load(beta_ptr + c * BT + t_j.to(tl.int64), mask=is_a2, other=0.0).to(
                tl.float32
            )
            dkdot_a2 = tl.where(is_a2, dL_a2 * beta_j * (gw_j * gw_k * ratio_a2), 0.0)

            dGqk_a3 = tl.load(dGqk_clean_ptr + mat_jk, mask=is_a3, other=0.0).to(tl.float32)
            dqkdot_a3 = tl.where(is_a3, dGqk_a3 * (gr_j * gw_k * ratio_a3), 0.0)

            dGqk_b1 = tl.load(dGqk_clean_ptr + mat_kj, mask=is_b1, other=0.0).to(tl.float32)
            dqkdot_b1 = tl.where(is_b1, dGqk_b1 * (gr_k * gw_j * ratio_b1), 0.0)

            need_klj = is_a1 | is_a2 | is_b1
            for r_i in tl.static_range(R_dim):
                kl_j = tl.load(
                    k_loc_ptr + (c * BT + t_j.to(tl.int64)) * R_dim + r_i, mask=need_klj, other=0.0
                ).to(tl.float32)
                ql_j = tl.load(
                    q_loc_ptr + (c * BT + t_j.to(tl.int64)) * R_dim + r_i, mask=is_a3, other=0.0
                ).to(tl.float32)
                dk_add = (dkdot_a1 + dkdot_a2) * kl_j + dqkdot_a3 * ql_j
                tl.atomic_add(
                    dk_buf_ptr + (c * BT + t_k.to(tl.int64)) * R_dim + r_i,
                    dk_add,
                    mask=is_a1 | is_a2 | is_a3,
                )
                tl.atomic_add(
                    dq_buf_ptr + (c * BT + t_k.to(tl.int64)) * R_dim + r_i,
                    dqkdot_b1 * kl_j,
                    mask=is_b1,
                )

    tl.store(dgamma_w_ptr + w_off, dg_k.to(dgamma_w_ptr.dtype.element_ty), mask=valid_w)
    tl.store(dgamma_r_ptr + r_off, dg_k.to(dgamma_r_ptr.dtype.element_ty), mask=valid_r)
    tl.atomic_add(
        dbeta_ptr + c * BT + t_k.to(tl.int64), dbeta_add, mask=valid_w & (dbeta_add != 0.0)
    )

    if USE_DECAY:
        tl.store(dlog_pre_buf_ptr + c_ne + o_e.to(tl.int64), dlog_p_k, mask=valid_ev)
        tl.store(dlog_end_buf_ptr + c_ne + o_e.to(tl.int64), dlog_e_k, mask=valid_ev)


@triton.jit
def _intra_bwd_sorted_s2_dla_kernel(
    sorted_keys_ptr,  # [C, NE] int64
    run_start_ptr,  # [C, NE] int32
    run_end_ptr,  # [C, NE] int32
    dlog_pre_buf_ptr,  # [C, NE] fp32
    dlog_end_buf_ptr,  # [C, NE] fp32
    dlog_alpha_ptr,  # [C, BT] fp32 (zero-init, atomic_add)
    C,
    NE,
    BT: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid_e = tl.program_id(0)
    c = tl.program_id(1).to(tl.int64)
    if c >= C:
        return

    o_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    in_b = o_e < NE
    c_ne = c * NE

    sk = tl.load(sorted_keys_ptr + c_ne + o_e.to(tl.int64), mask=in_b, other=0)
    seg_loc = (sk >> 38).to(tl.int32)
    is_read_k = ((sk >> 8) & 1).to(tl.int32)
    valid_w = in_b & (seg_loc > 0) & (is_read_k == 0)

    t_k = ((sk >> 9) & 0x7F).to(tl.int32)
    rs = tl.load(run_start_ptr + c_ne + o_e.to(tl.int64), mask=valid_w, other=0)
    re = tl.load(run_end_ptr + c_ne + o_e.to(tl.int64), mask=valid_w, other=0)
    rlen = tl.where(valid_w, re - rs, 0)
    tile_max = tl.max(rlen, axis=0)
    if tile_max == 0:
        return

    dla_k = tl.zeros([BLOCK_E], dtype=tl.float32)
    for off in range(tile_max):
        j = rs + off
        m_j = valid_w & (j < re)
        sk_j = tl.load(sorted_keys_ptr + c_ne + j.to(tl.int64), mask=m_j, other=0)
        t_j = ((sk_j >> 9) & 0x7F).to(tl.int32)
        dp_j = tl.load(dlog_pre_buf_ptr + c_ne + j.to(tl.int64), mask=m_j, other=0.0)
        de_j = tl.load(dlog_end_buf_ptr + c_ne + j.to(tl.int64), mask=m_j, other=0.0)
        dla_k += de_j + tl.where(m_j & (t_k <= t_j), dp_j, 0.0)

    tl.atomic_add(dlog_alpha_ptr + c * BT + t_k.to(tl.int64), dla_k, mask=valid_w)


# ============================================================================
# 3. Reusable Workspace Pool (Zero per-layer 256MB allocation / memset overhead!)
# ============================================================================


class _SparseWorkspaceCache:
    """Per-device reusable workspace buffers with monotonic generation counter."""

    def __init__(self) -> None:
        self._cache: dict = {}
        self._gen_cursor: int = 1

    def get(self, device: torch.device, BG: int, NV: int, N_slots: int, R_dim: int, V: int):
        key = (device, BG, NV, N_slots, R_dim, V)
        entry = self._cache.get(key)
        if entry is None:
            S_work = torch.zeros((BG, N_slots, R_dim, V), device=device, dtype=torch.float32)
            slot_gen = torch.full((NV, BG, N_slots), -1, device=device, dtype=torch.int32)
            dS_work = torch.zeros((BG, N_slots, R_dim, V), device=device, dtype=torch.float32)
            dslot_gen = torch.full((NV, BG, N_slots), -1, device=device, dtype=torch.int32)
            entry = (S_work, slot_gen, dS_work, dslot_gen)
            self._cache[key] = entry
        return entry

    def next_gen_base(self, max_segs: int, slot_gen: torch.Tensor, dslot_gen: torch.Tensor) -> int:
        # Guard against int32 wraparound
        if self._gen_cursor + max_segs + 16 >= 2_000_000_000:
            slot_gen.fill_(-1)
            dslot_gen.fill_(-1)
            self._gen_cursor = 1
        base = self._gen_cursor
        self._gen_cursor += max_segs + 2
        return base


_WORKSPACE_CACHE = _SparseWorkspaceCache()


def _build_seg_ids(
    doc_ids: Optional[torch.Tensor],
    B: int,
    G: int,
    T_pad: int,
    T_orig: int,
    device: torch.device,
    gen_base: int,
) -> torch.Tensor:
    """Convert `[B, T]` doc_ids (-1 for pad) into globally unique non-negative `[B*G, T_pad]` int32 segment IDs."""
    if doc_ids is None:
        seg = torch.full((B, T_pad), gen_base, device=device, dtype=torch.int32)
        if T_pad > T_orig:
            seg[:, T_orig:] = -1
    else:
        valid = doc_ids >= 0
        # Detect document transitions per batch element
        is_new = torch.zeros_like(valid)
        is_new[:, 0] = valid[:, 0]
        if T_orig > 1:
            is_new[:, 1:] = valid[:, 1:] & (doc_ids[:, 1:] != doc_ids[:, :-1])
        local_seg = is_new.to(torch.int32).cumsum(dim=1) - 1  # 0, 1, 2, ...
        seg_orig = torch.where(valid, local_seg + gen_base, torch.full_like(local_seg, -1))
        if T_pad > T_orig:
            seg = torch.full((B, T_pad), -1, device=device, dtype=torch.int32)
            seg[:, :T_orig] = seg_orig
        else:
            seg = seg_orig
    # Expand across G groups: [B, G, T_pad] -> [B*G, T_pad]
    return seg.unsqueeze(1).expand(B, G, T_pad).reshape(B * G, T_pad).contiguous()


class _ChunkMicroMatrixSDMFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        k_loc: torch.Tensor,  # [B, G, T, R_dim]
        q_loc: torch.Tensor,  # [B, G, T, R_dim]
        idx_w: torch.Tensor,  # [B, G, T, W] int32
        gamma_w: torch.Tensor,  # [B, G, T, W]
        idx_r: torch.Tensor,  # [B, G, T, R_mat] int32
        gamma_r: torch.Tensor,  # [B, G, T, R_mat]
        v: torch.Tensor,  # [B, G, T, V]
        beta: torch.Tensor,  # [B, G, T]
        log_alpha: Optional[torch.Tensor],  # [B, G, T] or None
        initial_state: Optional[torch.Tensor],  # [G, N_slots, R_dim, V] or None
        doc_ids: Optional[torch.Tensor],  # [B, T] or None
        N_slots: int,
        chunk_size: int = 64,
        undo_dtype: torch.dtype = torch.bfloat16,
    ):
        B, G, T, R_dim = k_loc.shape
        W = idx_w.shape[-1]
        R_mat = idx_r.shape[-1]
        V = v.shape[-1]
        BT = chunk_size
        NT = (T + BT - 1) // BT
        T_pad = NT * BT
        BG = B * G
        device = v.device
        dtype = v.dtype

        def _pad_time(x: torch.Tensor, fill=0):
            if T_pad == T:
                return x.reshape(BG, NT, BT, *x.shape[3:]).contiguous()
            pad_shape = list(x.shape)
            pad_shape[2] = T_pad - T
            pad = torch.full(pad_shape, fill, device=x.device, dtype=x.dtype)
            return torch.cat([x, pad], dim=2).reshape(BG, NT, BT, *x.shape[3:]).contiguous()

        k_loc_c = _pad_time(k_loc)
        q_loc_c = _pad_time(q_loc)
        idx_w_c = _pad_time(idx_w.to(torch.int32))
        gamma_w_c = _pad_time(gamma_w)
        idx_r_c = _pad_time(idx_r.to(torch.int32))
        gamma_r_c = _pad_time(gamma_r)
        v_c = _pad_time(v)
        orig_beta_dtype = beta.dtype
        beta_c = _pad_time(beta.float())
        use_decay = log_alpha is not None
        orig_la_dtype = log_alpha.dtype if use_decay else orig_beta_dtype
        la_c = _pad_time(log_alpha.float()) if use_decay else beta_c
        use_init = initial_state is not None
        init_c = initial_state.contiguous() if use_init else v_c

        BV = 16 if V >= 16 else triton.next_power_of_2(V)
        NV = (V + BV - 1) // BV
        R_PAD = triton.next_power_of_2(R_dim)
        R_DOT_PAD = max(16, R_PAD)

        def _pick_bt_sub(slots_per_tok: int, r_pad: int) -> int:
            bt_sub = 16
            while bt_sub > 1 and (bt_sub * slots_per_tok * r_pad) > 512:
                bt_sub //= 2
            return bt_sub

        BT_SUB_W = _pick_bt_sub(W, R_PAD)
        P_W = BT_SUB_W * W
        BT_SUB_R = _pick_bt_sub(R_mat, R_PAD)
        P_R = BT_SUB_R * R_mat

        S_work, slot_gen, dS_work, dslot_gen = _WORKSPACE_CACHE.get(
            device, BG, NV, N_slots, R_dim, V
        )
        gen_base = _WORKSPACE_CACHE.next_gen_base(T_pad, slot_gen, dslot_gen)
        seg_id_c = (
            _build_seg_ids(doc_ids, B, G, T_pad, T, device, gen_base)
            .reshape(BG, NT, BT)
            .contiguous()
        )

        # Compute intra-chunk intermediates and exact triangular inverse A_c = (I + L_c)^{-1}
        if max(W, R_mat) > 8:
            C_chunks = BG * NT
            NE = BT * (W + R_mat)
            BLOCK_E = 256
            grid_e = (triton.cdiv(NE, BLOCK_E), C_chunks)

            sorted_keys, run_start, run_end = _build_sorted_chunk_events(
                idx_w_c, idx_r_c, seg_id_c, gen_base
            )
            d_pre_w = torch.ones((BG, NT, BT, W), device=device, dtype=torch.float32)
            d_end_w = torch.ones((BG, NT, BT, W), device=device, dtype=torch.float32)
            d_read = torch.ones((BG, NT, BT, R_mat), device=device, dtype=torch.float32)
            first_hit = torch.zeros((BG, NT, BT, W), device=device, dtype=torch.int8)
            first_hit_r = torch.zeros((BG, NT, BT, R_mat), device=device, dtype=torch.int8)
            Gqk_c = torch.zeros((BG, NT, BT, BT), device=device, dtype=torch.float32)
            L_buf = torch.zeros((BG, NT, BT, BT), device=device, dtype=torch.float32)

            _intra_prep_sorted_s1_kernel[grid_e](
                sorted_keys,
                run_start,
                run_end,
                la_c,
                d_pre_w,
                d_end_w,
                d_read,
                first_hit,
                first_hit_r,
                C_chunks,
                NE,
                W,
                R_mat,
                BT=BT,
                BLOCK_E=BLOCK_E,
                USE_DECAY=use_decay,
                num_warps=8,
            )
            _intra_prep_sorted_s2_kernel[grid_e](
                sorted_keys,
                run_start,
                run_end,
                gamma_w_c,
                gamma_r_c,
                d_pre_w,
                d_read,
                L_buf,
                Gqk_c,
                C_chunks,
                NE,
                W,
                R_mat,
                BT=BT,
                BLOCK_E=BLOCK_E,
                USE_DECAY=use_decay,
                num_warps=8,
            )
            _intra_prep_p3_solve_kernel[(NT, BG)](
                k_loc_c,
                q_loc_c,
                beta_c,
                seg_id_c,
                L_buf,
                Gqk_c,
                BG,
                NT,
                BT=BT,
                R_dim=R_dim,
                R_DOT_PAD=R_DOT_PAD,
                num_warps=4,
            )
            A_c = _solve_unit_lower_tril(L_buf)
            del L_buf
        else:
            sorted_keys = beta_c[:1]
            run_start = beta_c[:1]
            run_end = beta_c[:1]
            L_c = torch.empty((BG, NT, BT, BT), device=device, dtype=torch.float32)
            d_pre_w = torch.empty((BG, NT, BT, W), device=device, dtype=torch.float32)
            d_end_w = torch.empty((BG, NT, BT, W), device=device, dtype=torch.float32)
            d_read = torch.empty((BG, NT, BT, R_mat), device=device, dtype=torch.float32)
            first_hit = torch.empty((BG, NT, BT, W), device=device, dtype=torch.int8)
            first_hit_r = torch.empty((BG, NT, BT, R_mat), device=device, dtype=torch.int8)
            Gqk_c = torch.empty((BG, NT, BT, BT), device=device, dtype=torch.float32)
            _intra_chunk_prep_kernel[(NT, BG)](
                idx_w_c,
                gamma_w_c,
                k_loc_c,
                idx_r_c,
                gamma_r_c,
                q_loc_c,
                beta_c,
                la_c,
                seg_id_c,
                L_c,
                Gqk_c,
                d_pre_w,
                d_end_w,
                d_read,
                first_hit,
                first_hit_r,
                BG,
                NT,
                W,
                R_mat,
                BT=BT,
                R_dim=R_dim,
                R_PAD=R_PAD,
                R_DOT_PAD=R_DOT_PAD,
                USE_DECAY=use_decay,
                num_warps=4,
            )
            A_c = _solve_unit_lower_tril(L_c)
            del L_c

        # Effective chunk-boundary keys in FP32
        kw_pre = (d_pre_w * gamma_w_c.float()).unsqueeze(-1) * k_loc_c.float().unsqueeze(
            -2
        )  # [BG, NT, BT, W, R_dim]
        qr_pre = (d_read * gamma_r_c.float()).unsqueeze(-1) * q_loc_c.float().unsqueeze(
            -2
        )  # [BG, NT, BT, R_mat, R_dim]
        if use_decay:
            ratio_end = d_end_w / d_pre_w.clamp_min(1e-12)
            kw_end = (ratio_end * gamma_w_c.float()).unsqueeze(-1) * k_loc_c.float().unsqueeze(-2)
        else:
            kw_end = kw_pre

        S_undo = torch.empty((BG, NT, BT, W, R_dim, V), device=device, dtype=undo_dtype)
        undo_gen = torch.empty((NV, BG, NT, BT, W), device=device, dtype=torch.int32)
        H_write = torch.empty((BG, NT, BT, V), device=device, dtype=torch.float32)
        V_new = torch.empty((BG, NT, BT, V), device=device, dtype=torch.float32)
        out_c = torch.empty((BG, NT, BT, V), device=device, dtype=dtype)

        # Reuse cached FP32 S_work workspace directly (monotonic gen_base guarantees stale slots are never read -> zero memset!)
        _chunk_sparse_wy_fwd_kernel[(NV, BG)](
            A_c,
            Gqk_c,
            idx_w_c,
            idx_r_c,
            kw_pre,
            qr_pre,
            kw_end,
            d_end_w,
            first_hit,
            v_c,
            beta_c,
            seg_id_c,
            init_c,
            S_work,
            slot_gen,
            S_undo,
            undo_gen,
            H_write,
            V_new,
            out_c,
            BG,
            G,
            NT,
            N_slots,
            BT=BT,
            W=W,
            R_mat=R_mat,
            R_dim=R_dim,
            R_PAD=R_PAD,
            V=V,
            BV=BV,
            BT_SUB_W=BT_SUB_W,
            P_W=P_W,
            BT_SUB_R=BT_SUB_R,
            P_R=P_R,
            USE_INIT=use_init,
            USE_DECAY=use_decay,
            num_warps=8,
        )

        # Save compressed final state & generation tag snapshot for backward rewind (copy=True avoids aliasing S_work when undo_dtype==float32!)
        S_final_saved = S_work.to(dtype=undo_dtype, copy=True)
        gen_final_saved = slot_gen.clone()
        ctx.save_for_backward(
            A_c,
            Gqk_c,
            idx_w_c,
            gamma_w_c,
            k_loc_c,
            idx_r_c,
            gamma_r_c,
            q_loc_c,
            kw_pre,
            qr_pre,
            kw_end,
            d_pre_w,
            d_end_w,
            d_read,
            first_hit,
            first_hit_r,
            v_c,
            beta_c,
            la_c,
            seg_id_c,
            init_c,
            S_final_saved,
            gen_final_saved,
            S_undo,
            undo_gen,
            H_write,
            V_new,
            sorted_keys,
            run_start,
            run_end,
        )
        ctx.meta = (
            B,
            G,
            T,
            T_pad,
            NT,
            BT,
            N_slots,
            W,
            R_mat,
            R_dim,
            V,
            BV,
            NV,
            R_PAD,
            BT_SUB_W,
            P_W,
            BT_SUB_R,
            P_R,
            use_decay,
            use_init,
            dtype,
            orig_beta_dtype,
            orig_la_dtype,
        )

        out = out_c.reshape(B, G, T_pad, V)[:, :, :T, :].contiguous()
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (
            A_c,
            Gqk_c,
            idx_w_c,
            gamma_w_c,
            k_loc_c,
            idx_r_c,
            gamma_r_c,
            q_loc_c,
            kw_pre,
            qr_pre,
            kw_end,
            d_pre_w,
            d_end_w,
            d_read,
            first_hit,
            first_hit_r,
            v_c,
            beta_c,
            la_c,
            seg_id_c,
            init_c,
            S_final_saved,
            gen_final_saved,
            S_undo,
            undo_gen,
            H_write,
            V_new,
            sorted_keys,
            run_start,
            run_end,
        ) = ctx.saved_tensors
        (
            B,
            G,
            T,
            T_pad,
            NT,
            BT,
            N_slots,
            W,
            R_mat,
            R_dim,
            V,
            BV,
            NV,
            R_PAD,
            BT_SUB_W,
            P_W,
            BT_SUB_R,
            P_R,
            use_decay,
            use_init,
            dtype,
            orig_beta_dtype,
            orig_la_dtype,
        ) = ctx.meta
        BG = B * G
        device = dout.device

        if T_pad == T:
            dO_c = dout.reshape(BG, NT, BT, V).contiguous()
        else:
            pad = torch.zeros((B, G, T_pad - T, V), device=device, dtype=dout.dtype)
            dO_c = torch.cat([dout, pad], dim=2).reshape(BG, NT, BT, V).contiguous()

        # Restore working FP32 state & reusable dS workspace
        S_work, _, dS_work, dslot_gen = _WORKSPACE_CACHE.get(device, BG, NV, N_slots, R_dim, V)
        S_work.copy_(S_final_saved.float())
        slot_gen_bwd = gen_final_saved.clone()
        dS_work.zero_()
        dslot_gen.fill_(-1)

        dV_c = torch.empty((BG, NT, BT, V), device=device, dtype=dtype)
        d_beta_c = torch.zeros((BG, NT, BT), device=device, dtype=torch.float32)
        dA_c = torch.zeros((BG, NT, BT, BT), device=device, dtype=torch.float32)
        dGqk_c = torch.zeros((BG, NT, BT, BT), device=device, dtype=torch.float32)
        d_kw_pre = torch.zeros((BG, NT, BT, W, R_dim), device=device, dtype=torch.float32)
        d_qr_pre = torch.zeros((BG, NT, BT, R_mat, R_dim), device=device, dtype=torch.float32)
        d_kw_end = torch.zeros((BG, NT, BT, W, R_dim), device=device, dtype=torch.float32)
        d_dend = torch.zeros((BG, NT, BT, W), device=device, dtype=torch.float32)
        d_init = (
            torch.zeros((G, N_slots, R_dim, V), device=device, dtype=torch.float32)
            if use_init
            else d_dend
        )

        _chunk_sparse_wy_bwd_kernel[(NV, BG)](
            A_c,
            Gqk_c,
            idx_w_c,
            idx_r_c,
            kw_pre,
            qr_pre,
            kw_end,
            d_end_w,
            first_hit,
            first_hit_r,
            v_c,
            beta_c,
            seg_id_c,
            init_c,
            S_work,
            slot_gen_bwd,
            S_undo,
            undo_gen,
            H_write,
            V_new,
            dO_c,
            dS_work,
            dslot_gen,
            dV_c,
            d_beta_c,
            dA_c,
            dGqk_c,
            d_kw_pre,
            d_qr_pre,
            d_kw_end,
            d_dend,
            d_init,
            BG,
            G,
            NT,
            N_slots,
            BT=BT,
            W=W,
            R_mat=R_mat,
            R_dim=R_dim,
            R_PAD=R_PAD,
            V=V,
            BV=BV,
            BT_SUB_W=BT_SUB_W,
            P_W=P_W,
            BT_SUB_R=BT_SUB_R,
            P_R=P_R,
            USE_INIT=use_init,
            USE_DECAY=use_decay,
            num_warps=8,
        )

        # Parallel full-GPU epilogue flush of remaining live dS_work entries into d_init
        if use_init:
            live_mask = (dslot_gen[0, :BG, :N_slots] >= 0).view(B, G, N_slots, 1, 1)
            d_init = d_init + torch.where(
                live_mask, dS_work[:BG, :N_slots].view(B, G, N_slots, R_dim, V), 0.0
            ).sum(dim=0)

        dk_loc_c = torch.empty_like(k_loc_c)
        dq_loc_c = torch.empty_like(q_loc_c)

        R_DOT_PAD = max(16, R_PAD)
        if max(W, R_mat) > 8:
            C_chunks = BG * NT
            NE = BT * (W + R_mat)
            BLOCK_E = 256
            grid_e = (triton.cdiv(NE, BLOCK_E), C_chunks)

            dgamma_w_c = torch.zeros_like(gamma_w_c)
            dgamma_r_c = torch.zeros_like(gamma_r_c)
            dla_c = (
                torch.zeros((BG, NT, BT), device=device, dtype=torch.float32)
                if use_decay
                else d_beta_c
            )
            dL_buf = torch.empty((BG, NT, BT, BT), device=device, dtype=torch.float32)
            dL_kdot_buf = torch.empty((BG, NT, BT, BT), device=device, dtype=torch.float32)
            d_Okk_buf = torch.empty((BG, NT, BT, BT), device=device, dtype=torch.float32)
            d_Oqk_buf = torch.empty((BG, NT, BT, BT), device=device, dtype=torch.float32)
            dGqk_clean_buf = torch.empty((BG, NT, BT, BT), device=device, dtype=torch.float32)
            _intra_bwd_p1_prep_kernel[(NT, BG)](
                A_c,
                dA_c,
                dGqk_c,
                k_loc_c,
                q_loc_c,
                beta_c,
                seg_id_c,
                d_beta_c,
                dk_loc_c,
                dq_loc_c,
                dL_buf,
                dL_kdot_buf,
                d_Okk_buf,
                d_Oqk_buf,
                dGqk_clean_buf,
                BG,
                NT,
                BT=BT,
                R_dim=R_dim,
                R_DOT_PAD=R_DOT_PAD,
                num_warps=4,
            )
            if R_dim > 1:
                dk_buf = torch.zeros((BG, NT, BT, R_dim), device=device, dtype=torch.float32)
                dq_buf = torch.zeros((BG, NT, BT, R_dim), device=device, dtype=torch.float32)
            else:
                dk_buf = d_beta_c
                dq_buf = d_beta_c
            if use_decay:
                dlog_pre_buf = torch.zeros((C_chunks, NE), device=device, dtype=torch.float32)
                dlog_end_buf = torch.zeros((C_chunks, NE), device=device, dtype=torch.float32)
            else:
                dlog_pre_buf = d_beta_c
                dlog_end_buf = d_beta_c

            _intra_bwd_sorted_s1_kernel[grid_e](
                sorted_keys,
                run_start,
                run_end,
                dL_buf,
                dL_kdot_buf,
                d_Okk_buf,
                d_Oqk_buf,
                dGqk_clean_buf,
                gamma_w_c,
                k_loc_c,
                gamma_r_c,
                q_loc_c,
                beta_c,
                d_pre_w,
                d_end_w,
                d_read,
                first_hit,
                d_kw_pre,
                d_qr_pre,
                d_kw_end,
                d_dend,
                dk_buf,
                dq_buf,
                dgamma_w_c,
                dgamma_r_c,
                d_beta_c,
                dlog_pre_buf,
                dlog_end_buf,
                C_chunks,
                NE,
                W,
                R_mat,
                BT=BT,
                R_dim=R_dim,
                BLOCK_E=BLOCK_E,
                USE_DECAY=use_decay,
                num_warps=8,
            )
            if use_decay:
                _intra_bwd_sorted_s2_dla_kernel[grid_e](
                    sorted_keys,
                    run_start,
                    run_end,
                    dlog_pre_buf,
                    dlog_end_buf,
                    dla_c,
                    C_chunks,
                    NE,
                    BT=BT,
                    BLOCK_E=BLOCK_E,
                    num_warps=8,
                )
            if R_dim > 1:
                dk_loc_c.copy_(dk_buf.to(dk_loc_c.dtype))
                dq_loc_c.copy_(dq_buf.to(dq_loc_c.dtype))
        else:
            dgamma_w_c = torch.empty_like(gamma_w_c)
            dgamma_r_c = torch.empty_like(gamma_r_c)
            dla_c = (
                torch.empty((BG, NT, BT), device=device, dtype=torch.float32)
                if use_decay
                else d_beta_c
            )
            _intra_chunk_bwd_kernel[(NT, BG)](
                A_c,
                dA_c,
                dGqk_c,
                idx_w_c,
                gamma_w_c,
                k_loc_c,
                idx_r_c,
                gamma_r_c,
                q_loc_c,
                beta_c,
                la_c,
                seg_id_c,
                d_pre_w,
                d_end_w,
                d_read,
                first_hit,
                d_kw_pre,
                d_qr_pre,
                d_kw_end,
                d_dend,
                dk_loc_c,
                dq_loc_c,
                dgamma_w_c,
                dgamma_r_c,
                d_beta_c,
                dla_c,
                BG,
                NT,
                W,
                R_mat,
                BT=BT,
                R_dim=R_dim,
                R_PAD=R_PAD,
                R_DOT_PAD=R_DOT_PAD,
                USE_DECAY=use_decay,
                num_warps=4,
            )

        def _unpad(x: torch.Tensor, target_dtype: torch.dtype):
            return x.reshape(B, G, T_pad, *x.shape[3:])[:, :, :T].to(target_dtype).contiguous()

        dk_loc = _unpad(dk_loc_c, k_loc_c.dtype)
        dq_loc = _unpad(dq_loc_c, q_loc_c.dtype)
        dgamma_w = _unpad(dgamma_w_c, gamma_w_c.dtype)
        dgamma_r = _unpad(dgamma_r_c, gamma_r_c.dtype)
        dV = _unpad(dV_c, v_c.dtype)
        d_beta = _unpad(d_beta_c, orig_beta_dtype)
        d_la = _unpad(dla_c, orig_la_dtype) if use_decay else None
        d_init_out = d_init.to(init_c.dtype) if use_init else None

        return (
            dk_loc,
            dq_loc,
            None,
            dgamma_w,
            None,
            dgamma_r,
            dV,
            d_beta,
            d_la,
            d_init_out,
            None,
            None,
            None,
            None,
        )


@torch.compiler.disable
def chunk_micro_matrix_sdm(
    k_loc: torch.Tensor,
    q_loc: torch.Tensor,
    idx_w: torch.Tensor,
    gamma_w: torch.Tensor,
    idx_r: torch.Tensor,
    gamma_r: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    N_slots: int,
    log_alpha: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    doc_ids: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    undo_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Chunkwise Block-Sparse Micro-Matrix WY Delta Memory forward+backward."""
    if undo_dtype is None:
        undo_dtype = torch.float32 if v.dtype == torch.float32 else torch.bfloat16
    return _ChunkMicroMatrixSDMFunction.apply(
        k_loc,
        q_loc,
        idx_w,
        gamma_w,
        idx_r,
        gamma_r,
        v,
        beta,
        log_alpha,
        initial_state,
        doc_ids,
        N_slots,
        chunk_size,
        undo_dtype,
    )


# ============================================================================
# 4. Pure PyTorch FP64 Token-by-Token Reference (for unit testing & gradcheck)
# ============================================================================


def naive_micro_matrix_sdm_ref(
    k_loc: torch.Tensor,
    q_loc: torch.Tensor,
    idx_w: torch.Tensor,
    gamma_w: torch.Tensor,
    idx_r: torch.Tensor,
    gamma_r: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    N_slots: int,
    log_alpha: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    doc_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact token-by-token reference recurrence (supports autograd in FP64)."""
    B, G, T, R_dim = k_loc.shape
    W = idx_w.shape[-1]
    R_mat = idx_r.shape[-1]
    V = v.shape[-1]
    dtype = k_loc.dtype
    device = k_loc.device

    outs = []
    for b in range(B):
        outs_g = []
        for g in range(G):

            def _reset_slots():
                if initial_state is not None:
                    return [initial_state[g, i] for i in range(N_slots)]
                return [torch.zeros((R_dim, V), device=device, dtype=dtype) for _ in range(N_slots)]

            S_list = _reset_slots()
            prev_doc = None
            outs_t = []
            for t in range(T):
                if doc_ids is not None:
                    d_cur = int(doc_ids[b, t].item())
                    if d_cur < 0:
                        outs_t.append(torch.zeros((V,), device=device, dtype=dtype))
                        continue
                    if prev_doc is not None and d_cur != prev_doc:
                        S_list = _reset_slots()
                    prev_doc = d_cur

                # 1. Decay ONLY selected write slots (out-of-place per slot for autograd)
                if log_alpha is not None:
                    a_t = torch.exp(log_alpha[b, g, t])
                    for m in range(W):
                        sl = int(idx_w[b, g, t, m].item())
                        S_list[sl] = S_list[sl] * a_t

                # 2. Joint read v_old across all W selected slots
                v_old = torch.zeros((V,), device=device, dtype=dtype)
                for m in range(W):
                    sl = int(idx_w[b, g, t, m].item())
                    v_old = v_old + gamma_w[b, g, t, m] * (k_loc[b, g, t] @ S_list[sl])

                # 3. Joint Delta update on all W selected slots
                err = beta[b, g, t] * (v[b, g, t] - v_old)
                for m in range(W):
                    sl = int(idx_w[b, g, t, m].item())
                    S_list[sl] = S_list[sl] + gamma_w[b, g, t, m] * torch.outer(k_loc[b, g, t], err)

                # 4. Read across R_mat selected read slots
                y_t = torch.zeros((V,), device=device, dtype=dtype)
                for n in range(R_mat):
                    sl = int(idx_r[b, g, t, n].item())
                    y_t = y_t + gamma_r[b, g, t, n] * (q_loc[b, g, t] @ S_list[sl])
                outs_t.append(y_t)
            outs_g.append(torch.stack(outs_t, dim=0))
        outs.append(torch.stack(outs_g, dim=0))
    return torch.stack(outs, dim=0)
