"""Document-parallel WY, grouped reads and time-ordered slot scans."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .sparse_wy import (
    _solve_unit_lower_tril,
    chunk_micro_matrix_sdm,
    readonly_pkm_memory_read,
)

# ============================================================================
# Helper Triton Kernels (Zero-Loop GPU Descriptor Builders)
# ============================================================================


@triton.jit
def _build_tile_desc_kernel(
    nz_gs_ptr,  # [N_nz] int32
    nz_off_ptr,  # [N_nz] int32
    nz_cnt_ptr,  # [N_nz] int32
    nz_tstart_ptr,  # [N_nz] int32
    nz_ntiles_ptr,  # [N_nz] int32
    tile_gs_ptr,  # [N_tiles] int32
    tile_start_ptr,  # [N_tiles] int32
    tile_len_ptr,  # [N_tiles] int32
    tile_split_ptr,  # [N_tiles] int8 (1 if ntiles > 1 else 0)
    N_nz,
    TILE_SZ: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N_nz:
        return
    gs = tl.load(nz_gs_ptr + pid)
    off = tl.load(nz_off_ptr + pid)
    cnt = tl.load(nz_cnt_ptr + pid)
    ts = tl.load(nz_tstart_ptr + pid)
    nt = tl.load(nz_ntiles_ptr + pid)
    is_split = tl.where(nt > 1, 1, 0).to(tl.int8)
    for k in range(nt):
        pos = ts + k
        st = off + k * TILE_SZ
        rem = cnt - k * TILE_SZ
        ln = tl.minimum(rem, TILE_SZ)
        tl.store(tile_gs_ptr + pos, gs)
        tl.store(tile_start_ptr + pos, st)
        tl.store(tile_len_ptr + pos, ln)
        tl.store(tile_split_ptr + pos, is_split)


@triton.jit
def _fill_chunk_act_idx_kernel(
    s_act_start_ptr,  # [N_streams] int32
    s_counts_ptr,  # [N_streams] int32
    s_chunk_start_ptr,  # [N_streams] int32
    s_nchunks_ptr,  # [N_streams] int32
    chunk_act_idx_ptr,  # [N_act_chunks, BA] int32
    N_streams,
    BA: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N_streams:
        return
    a0 = tl.load(s_act_start_ptr + pid)
    cnt = tl.load(s_counts_ptr + pid)
    c0 = tl.load(s_chunk_start_ptr + pid)
    nc = tl.load(s_nchunks_ptr + pid)
    o_a = tl.arange(0, BA)
    for lc in range(nc):
        rel = lc * BA + o_a
        val = tl.where(rel < cnt, a0 + rel, -1)
        tl.store(chunk_act_idx_ptr + (c0 + lc).to(tl.int64) * BA + o_a, val)


# ============================================================================
# 1. Tier 2: Slot-Sorted Tensor-Core Grouped GEMM for Read-Only M0
# ============================================================================


@triton.jit
def _m0_grouped_fwd_kernel(
    M0_ptr,  # [GS, R_dim, V]
    q_g_ptr,  # [G*B*T, R_dim]
    gam_flat_ptr,  # [P_total]
    perm_ptr,  # [P_total] int64
    tile_gs_ptr,  # [N_tiles] int32
    tile_start_ptr,  # [N_tiles] int32
    tile_len_ptr,  # [N_tiles] int32
    y_sorted_ptr,  # [P_total, V] fp32
    N_tiles,
    R_mat: tl.constexpr,
    R_dim: tl.constexpr,
    V: tl.constexpr,
    BM: tl.constexpr,
    R_DOT_PAD: tl.constexpr,
    V_PAD: tl.constexpr,
):
    tid = tl.program_id(0)
    if tid >= N_tiles:
        return
    gs = tl.load(tile_gs_ptr + tid).to(tl.int64)
    st = tl.load(tile_start_ptr + tid)
    ln = tl.load(tile_len_ptr + tid)

    o_m = tl.arange(0, BM)
    m_m = o_m < ln
    o_r = tl.arange(0, R_DOT_PAD)
    m_r = o_r < R_dim
    o_v = tl.arange(0, V_PAD)
    m_v = o_v < V

    p_idx = tl.load(perm_ptr + (st + o_m).to(tl.int64), mask=m_m, other=0)
    tok_idx = p_idx // R_mat
    gam = tl.load(gam_flat_ptr + p_idx, mask=m_m, other=0.0).to(tl.float32)
    q_tile = tl.load(
        q_g_ptr + tok_idx[:, None] * R_dim + o_r[None, :],
        mask=m_m[:, None] & m_r[None, :],
        other=0.0,
    ).to(tl.float32)
    q_scaled = q_tile * gam[:, None]

    m0_tile = tl.load(
        M0_ptr + gs * (R_dim * V) + o_r[:, None] * V + o_v[None, :],
        mask=m_r[:, None] & m_v[None, :],
        other=0.0,
    ).to(tl.float32)

    y_tile = tl.dot(q_scaled, m0_tile, input_precision="ieee")
    tl.store(
        y_sorted_ptr + (st + o_m).to(tl.int64)[:, None] * V + o_v[None, :],
        y_tile,
        mask=m_m[:, None] & m_v[None, :],
    )


@triton.jit
def _m0_grouped_bwd_q_kernel(
    M0_ptr,  # [GS, R_dim, V]
    q_g_ptr,  # [G*B*T, R_dim]
    dy_g_ptr,  # [G*B*T, V]
    perm_ptr,  # [P_total] int64
    tile_gs_ptr,  # [N_tiles] int32
    tile_start_ptr,  # [N_tiles] int32
    tile_len_ptr,  # [N_tiles] int32
    proj_sorted_ptr,  # [P_total, R_dim] fp32
    dgam_sorted_ptr,  # [P_total] fp32
    N_tiles,
    R_mat: tl.constexpr,
    R_dim: tl.constexpr,
    V: tl.constexpr,
    BM: tl.constexpr,
    R_DOT_PAD: tl.constexpr,
    V_PAD: tl.constexpr,
):
    tid = tl.program_id(0)
    if tid >= N_tiles:
        return
    gs = tl.load(tile_gs_ptr + tid).to(tl.int64)
    st = tl.load(tile_start_ptr + tid)
    ln = tl.load(tile_len_ptr + tid)

    o_m = tl.arange(0, BM)
    m_m = o_m < ln
    o_r = tl.arange(0, R_DOT_PAD)
    m_r = o_r < R_dim
    o_v = tl.arange(0, V_PAD)
    m_v = o_v < V

    p_idx = tl.load(perm_ptr + (st + o_m).to(tl.int64), mask=m_m, other=0)
    tok_idx = p_idx // R_mat

    dy_tile = tl.load(
        dy_g_ptr + tok_idx[:, None] * V + o_v[None, :],
        mask=m_m[:, None] & m_v[None, :],
        other=0.0,
    ).to(tl.float32)
    q_tile = tl.load(
        q_g_ptr + tok_idx[:, None] * R_dim + o_r[None, :],
        mask=m_m[:, None] & m_r[None, :],
        other=0.0,
    ).to(tl.float32)
    m0_tile = tl.load(
        M0_ptr + gs * (R_dim * V) + o_r[:, None] * V + o_v[None, :],
        mask=m_r[:, None] & m_v[None, :],
        other=0.0,
    ).to(tl.float32)

    proj_tile = tl.dot(dy_tile, tl.trans(m0_tile), input_precision="ieee")
    dgam = tl.sum(proj_tile * q_tile, axis=1)

    tl.store(
        proj_sorted_ptr + (st + o_m).to(tl.int64)[:, None] * R_dim + o_r[None, :],
        proj_tile,
        mask=m_m[:, None] & m_r[None, :],
    )
    tl.store(dgam_sorted_ptr + (st + o_m).to(tl.int64), dgam, mask=m_m)


@triton.jit
def _m0_grouped_bwd_dm0_kernel(
    q_g_ptr,  # [G*B*T, R_dim]
    gam_flat_ptr,  # [P_total]
    dy_g_ptr,  # [G*B*T, V]
    perm_ptr,  # [P_total] int64
    tile_gs_ptr,  # [N_k_tiles] int32
    tile_start_ptr,  # [N_k_tiles] int32
    tile_len_ptr,  # [N_k_tiles] int32
    tile_split_ptr,  # [N_k_tiles] int8
    dM0_ptr,  # [GS, R_dim, V] fp32
    N_k_tiles,
    R_mat: tl.constexpr,
    R_dim: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    R_DOT_PAD: tl.constexpr,
    V_PAD: tl.constexpr,
):
    tid = tl.program_id(0)
    if tid >= N_k_tiles:
        return
    gs = tl.load(tile_gs_ptr + tid).to(tl.int64)
    st = tl.load(tile_start_ptr + tid)
    ln = tl.load(tile_len_ptr + tid)
    is_split = tl.load(tile_split_ptr + tid)

    o_k = tl.arange(0, BK)
    o_r = tl.arange(0, R_DOT_PAD)
    m_r = o_r < R_dim
    o_v = tl.arange(0, V_PAD)
    m_v = o_v < V

    acc = tl.zeros([R_DOT_PAD, V_PAD], dtype=tl.float32)
    k0 = 0
    while k0 < ln:
        m_k = (k0 + o_k) < ln
        p_idx = tl.load(perm_ptr + (st + k0 + o_k).to(tl.int64), mask=m_k, other=0)
        tok_idx = p_idx // R_mat
        gam = tl.load(gam_flat_ptr + p_idx, mask=m_k, other=0.0).to(tl.float32)
        q_blk = tl.load(
            q_g_ptr + tok_idx[:, None] * R_dim + o_r[None, :],
            mask=m_k[:, None] & m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        q_scaled = q_blk * gam[:, None]
        dy_blk = tl.load(
            dy_g_ptr + tok_idx[:, None] * V + o_v[None, :],
            mask=m_k[:, None] & m_v[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.dot(tl.trans(q_scaled), dy_blk, input_precision="ieee")
        k0 += BK

    out_ptrs = dM0_ptr + gs * (R_dim * V) + o_r[:, None] * V + o_v[None, :]
    out_mask = m_r[:, None] & m_v[None, :]
    if is_split == 0:
        tl.store(out_ptrs, acc, mask=out_mask)
    else:
        tl.atomic_add(out_ptrs, acc, mask=out_mask)


def _build_m0_tile_schedule(
    counts: torch.Tensor,
    offsets: torch.Tensor,
    tile_sz: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    device = counts.device
    nz_gs = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1).to(torch.int32)
    n_nz = int(nz_gs.numel())
    if n_nz == 0:
        e32 = torch.empty(0, device=device, dtype=torch.int32)
        e8 = torch.empty(0, device=device, dtype=torch.int8)
        return e32, e32, e32, e8, 0
    nz_cnt = counts.index_select(0, nz_gs)
    nz_off = offsets.index_select(0, nz_gs)
    nz_nt = ((nz_cnt + tile_sz - 1) // tile_sz).to(torch.int32)
    nz_toff = torch.cumsum(nz_nt, dim=0, dtype=torch.int32)
    n_tiles = int(nz_toff[-1].item())
    nz_tstart = nz_toff - nz_nt
    tile_gs = torch.empty(n_tiles, device=device, dtype=torch.int32)
    tile_start = torch.empty(n_tiles, device=device, dtype=torch.int32)
    tile_len = torch.empty(n_tiles, device=device, dtype=torch.int32)
    tile_split = torch.empty(n_tiles, device=device, dtype=torch.int8)
    _build_tile_desc_kernel[(n_nz,)](
        nz_gs,
        nz_off,
        nz_cnt,
        nz_tstart,
        nz_nt,
        tile_gs,
        tile_start,
        tile_len,
        tile_split,
        n_nz,
        TILE_SZ=tile_sz,
        num_warps=1,
    )
    return tile_gs, tile_start, tile_len, tile_split, n_tiles


class _ReadOnlyPKMReadUltraFastFunction(torch.autograd.Function):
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
        device = M0.device
        GS = G * N_slots
        P_total = G * B * T * R_mat

        q_g = q_loc.permute(1, 0, 2, 3).reshape(G * B * T, R_dim).contiguous()
        gam_flat = gamma_r.permute(1, 0, 2, 3).reshape(P_total).contiguous()
        idx_g = idx_r.permute(1, 0, 2, 3).reshape(G, B * T * R_mat).to(torch.int32)
        g_base = (torch.arange(G, device=device, dtype=torch.int32) * N_slots).view(G, 1)
        gs_key = (g_base + idx_g).reshape(P_total)

        perm = torch.argsort(gs_key)
        gs_sorted = gs_key.index_select(0, perm)
        counts = torch.bincount(gs_sorted, minlength=GS).to(torch.int32)
        offsets = torch.empty(GS + 1, device=device, dtype=torch.int32)
        offsets[0] = 0
        torch.cumsum(counts, dim=0, out=offsets[1:])

        BM = 32
        tile_gs, tile_start, tile_len, _, n_tiles = _build_m0_tile_schedule(counts, offsets, BM)

        R_DOT_PAD = max(16, triton.next_power_of_2(R_dim))
        V_PAD = max(16, triton.next_power_of_2(V))

        y_sorted = torch.empty((P_total, V), device=device, dtype=torch.float32)
        if n_tiles > 0:
            _m0_grouped_fwd_kernel[(n_tiles,)](
                M0,
                q_g,
                gam_flat,
                perm,
                tile_gs,
                tile_start,
                tile_len,
                y_sorted,
                n_tiles,
                R_mat=R_mat,
                R_dim=R_dim,
                V=V,
                BM=BM,
                R_DOT_PAD=R_DOT_PAD,
                V_PAD=V_PAD,
                num_warps=4,
            )

        y_unsorted = torch.empty_like(y_sorted)
        y_unsorted.index_copy_(0, perm, y_sorted)
        out = (
            y_unsorted.view(G, B, T, R_mat, V)
            .sum(dim=3)
            .to(q_loc.dtype)
            .permute(1, 0, 2, 3)
            .contiguous()
        )

        ctx.save_for_backward(
            M0, q_g, gam_flat, perm, counts, offsets, tile_gs, tile_start, tile_len
        )
        ctx.meta = (
            B,
            G,
            T,
            N_slots,
            R_mat,
            R_dim,
            V,
            BM,
            R_DOT_PAD,
            V_PAD,
            n_tiles,
            q_loc.dtype,
            gamma_r.dtype,
        )
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        M0, q_g, gam_flat, perm, counts, offsets, tile_gs, tile_start, tile_len = ctx.saved_tensors
        B, G, T, N_slots, R_mat, R_dim, V, BM, R_DOT_PAD, V_PAD, n_tiles, q_dtype, gam_dtype = (
            ctx.meta
        )
        device = dout.device
        P_total = G * B * T * R_mat

        dy_g = dout.permute(1, 0, 2, 3).reshape(G * B * T, V).contiguous()

        proj_sorted = torch.empty((P_total, R_dim), device=device, dtype=torch.float32)
        dgam_sorted = torch.empty((P_total,), device=device, dtype=torch.float32)
        if n_tiles > 0:
            _m0_grouped_bwd_q_kernel[(n_tiles,)](
                M0,
                q_g,
                dy_g,
                perm,
                tile_gs,
                tile_start,
                tile_len,
                proj_sorted,
                dgam_sorted,
                n_tiles,
                R_mat=R_mat,
                R_dim=R_dim,
                V=V,
                BM=BM,
                R_DOT_PAD=R_DOT_PAD,
                V_PAD=V_PAD,
                num_warps=4,
            )

        proj_unsorted = torch.empty_like(proj_sorted)
        proj_unsorted.index_copy_(0, perm, proj_sorted)
        dgam_unsorted = torch.empty_like(dgam_sorted)
        dgam_unsorted.index_copy_(0, perm, dgam_sorted)

        dgamma_r = dgam_unsorted.view(G, B, T, R_mat).to(gam_dtype).permute(1, 0, 2, 3).contiguous()
        dq_loc = (
            (proj_unsorted.view(G, B, T, R_mat, R_dim) * gam_flat.float().view(G, B, T, R_mat, 1))
            .sum(dim=3)
            .to(q_dtype)
            .permute(1, 0, 2, 3)
            .contiguous()
        )

        # Split-K Tensor-Core GEMM for dM0 (0 atomics for slots with <=256 hits!)
        SPLIT_K_CHUNK = 256
        BK = 32
        k_gs, k_start, k_len, k_split, n_k_tiles = _build_m0_tile_schedule(
            counts, offsets, SPLIT_K_CHUNK
        )
        dM0_fp32 = torch.zeros((G, N_slots, R_dim, V), device=device, dtype=torch.float32)
        if n_k_tiles > 0:
            _m0_grouped_bwd_dm0_kernel[(n_k_tiles,)](
                q_g,
                gam_flat,
                dy_g,
                perm,
                k_gs,
                k_start,
                k_len,
                k_split,
                dM0_fp32,
                n_k_tiles,
                R_mat=R_mat,
                R_dim=R_dim,
                V=V,
                BK=BK,
                R_DOT_PAD=R_DOT_PAD,
                V_PAD=V_PAD,
                num_warps=4,
            )

        return dM0_fp32.to(M0.dtype), dq_loc, None, dgamma_r


@torch.compiler.disable
def readonly_pkm_memory_read_ultrafast(
    M0: torch.Tensor,
    q_loc: torch.Tensor,
    idx_r: torch.Tensor,
    gamma_r: torch.Tensor,
) -> torch.Tensor:
    """Slot-sorted grouped GEMM forward and backward for static `M0`."""
    if not M0.is_cuda:
        return readonly_pkm_memory_read(M0, q_loc, idx_r, gamma_r)
    return _ReadOnlyPKMReadUltraFastFunction.apply(M0, q_loc, idx_r, gamma_r)


# ============================================================================
# 2. Tier 3A: Stage A — Document-Parallel Dense-Active-Only WY Kernels
# ============================================================================


@triton.jit
def _stage_a_prep_kernel(
    chunk_act_idx_ptr,  # [N_act_chunks, BA] int32 (-1 for tail pad)
    page_w_act_ptr,  # [N_act, W] int32
    gw_act_ptr,  # [N_act, W]
    k_act_ptr,  # [N_act, R_dim]
    beta_act_ptr,  # [N_act] fp32
    L_act_ptr,  # [N_act_chunks, BA, BA] fp32
    first_hit_ptr,  # [N_act_chunks, BA, W] int8
    N_act_chunks,
    W_rt,
    BA: tl.constexpr,
    R_dim: tl.constexpr,
    R_DOT_PAD: tl.constexpr,
):
    i_c = tl.program_id(0)
    if i_c >= N_act_chunks:
        return

    o_a = tl.arange(0, BA)
    o_r = tl.arange(0, R_DOT_PAD)
    m_r = o_r < R_dim

    c_off = i_c.to(tl.int64)
    a_idx = tl.load(chunk_act_idx_ptr + c_off * BA + o_a)
    valid = a_idx >= 0
    a_safe = tl.where(valid, a_idx, 0).to(tl.int64)
    strict_lower = (o_a[:, None] > o_a[None, :]) & valid[:, None] & valid[None, :]

    # first_hit[c, i, m]: 1 on first occurrence of page_w in active chunk c
    for m in range(W_rt):
        pw_m = tl.load(page_w_act_ptr + a_safe * W_rt + m, mask=valid, other=-1)
        has_earlier = tl.zeros([BA], dtype=tl.int32)
        for n in range(W_rt):
            pw_n = tl.load(page_w_act_ptr + a_safe * W_rt + n, mask=valid, other=-2)
            match = (pw_m[:, None] == pw_n[None, :]) & valid[:, None] & valid[None, :]
            earlier = match & (
                (o_a[None, :] < o_a[:, None]) | ((o_a[None, :] == o_a[:, None]) & (n < m))
            )
            has_earlier += tl.sum(earlier.to(tl.int32), axis=1)
        fh = tl.where(valid & (has_earlier == 0), 1, 0).to(tl.int8)
        tl.store(first_hit_ptr + c_off * (BA * W_rt) + o_a * W_rt + m, fh)

    if R_dim == 1:
        k_dot = tl.full([BA, BA], 1.0, dtype=tl.float32)
    else:
        k_blk = tl.load(
            k_act_ptr + a_safe[:, None] * R_dim + o_r[None, :],
            mask=valid[:, None] & m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        k_dot = tl.dot(k_blk, tl.trans(k_blk), input_precision="ieee")

    beta_c = tl.load(beta_act_ptr + a_safe, mask=valid, other=0.0).to(tl.float32)
    O_kk = tl.zeros([BA, BA], dtype=tl.float32)
    for m in range(W_rt):
        pw_m = tl.load(page_w_act_ptr + a_safe * W_rt + m, mask=valid, other=-1)
        gw_m = tl.load(gw_act_ptr + a_safe * W_rt + m, mask=valid, other=0.0).to(tl.float32)
        for n in range(W_rt):
            pw_n = tl.load(page_w_act_ptr + a_safe * W_rt + n, mask=valid, other=-2)
            gw_n = tl.load(gw_act_ptr + a_safe * W_rt + n, mask=valid, other=0.0).to(tl.float32)
            match_kk = (pw_m[:, None] == pw_n[None, :]) & strict_lower
            O_kk += tl.where(match_kk, gw_m[:, None] * gw_n[None, :], 0.0)

    L_mat = tl.where(strict_lower, O_kk * k_dot * beta_c[:, None], 0.0)
    tl.store(L_act_ptr + c_off * (BA * BA) + o_a[:, None] * BA + o_a[None, :], L_mat)


@triton.jit
def _stage_a_wy_fwd_kernel(
    s_chunk_start_ptr,  # [N_act_streams] int32
    s_nchunks_ptr,  # [N_act_streams] int32
    chunk_act_idx_ptr,  # [N_act_chunks, BA] int32
    A_act_ptr,  # [N_act_chunks, BA, BA] fp32
    first_hit_ptr,  # [N_act_chunks, BA, W] int8
    undo_idx_ptr,  # [N_act_chunks, BA, W] int32
    page_w_act_ptr,  # [N_act, W] int32
    gw_act_ptr,  # [N_act, W]
    k_act_ptr,  # [N_act, R_dim]
    v_act_ptr,  # [N_act, V]
    beta_act_ptr,  # [N_act] fp32
    S_compact_ptr,  # [N_act_pages, R_dim, V] fp32 (zero-initialized!)
    S_undo_ptr,  # [n_undo, R_dim, V] undo_dtype
    H_write_ptr,  # [N_act, V] fp32
    V_new_ptr,  # [N_act, V] fp32
    N_act_streams,
    BA: tl.constexpr,
    W: tl.constexpr,
    R_dim: tl.constexpr,
    R_PAD: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BT_SUB_W: tl.constexpr,
    P_W: tl.constexpr,
    SAVE_UNDO: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_s = tl.program_id(1)
    if i_s >= N_act_streams:
        return

    c_start = tl.load(s_chunk_start_ptr + i_s)
    n_chunks = tl.load(s_nchunks_ptr + i_s)

    o_r = tl.arange(0, R_PAD)
    m_r = o_r < R_dim
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_a = tl.arange(0, BA)
    o_pw = tl.arange(0, P_W)
    o_ts = tl.arange(0, BT_SUB_W)

    for lc in range(n_chunks):
        c = (c_start + lc).to(tl.int64)

        # --- F1: Gather H_write from S_compact & save S_undo on first_hit ---
        t_base = 0
        while t_base < BA:
            pos_sub = t_base + o_ts
            a_sub = tl.load(chunk_act_idx_ptr + c * BA + pos_sub)
            m_sub = a_sub >= 0
            a_sub_s = tl.where(m_sub, a_sub, 0).to(tl.int64)

            pos_pw = t_base + (o_pw // W)
            w_idx = o_pw % W
            a_pw = tl.load(chunk_act_idx_ptr + c * BA + pos_pw)
            m_pw = a_pw >= 0
            a_pw_s = tl.where(m_pw, a_pw, 0).to(tl.int64)

            pages = tl.load(page_w_act_ptr + a_pw_s * W + w_idx, mask=m_pw, other=0).to(tl.int64)
            s_ptrs = (
                S_compact_ptr
                + pages[:, None, None] * (R_dim * V)
                + o_r[None, :, None] * V
                + o_v[None, None, :]
            )
            tiles = tl.load(
                s_ptrs,
                mask=m_pw[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                other=0.0,
            ).to(tl.float32)

            if SAVE_UNDO:
                fh_off = (c * BA + pos_pw) * W + w_idx
                fh = tl.load(first_hit_ptr + fh_off, mask=m_pw, other=0)
                fh_m = m_pw & (fh != 0)
                u_idx = tl.load(undo_idx_ptr + fh_off, mask=fh_m, other=0).to(tl.int64)
                u_ptrs = (
                    S_undo_ptr
                    + u_idx[:, None, None] * (R_dim * V)
                    + o_r[None, :, None] * V
                    + o_v[None, None, :]
                )
                tl.store(
                    u_ptrs,
                    tiles.to(S_undo_ptr.dtype.element_ty),
                    mask=fh_m[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                )

            gw = tl.load(gw_act_ptr + a_pw_s * W + w_idx, mask=m_pw, other=0.0).to(tl.float32)
            k_vec = tl.load(
                k_act_ptr + a_pw_s[:, None] * R_dim + o_r[None, :],
                mask=m_pw[:, None] & m_r[None, :],
                other=0.0,
            ).to(tl.float32)
            kw = gw[:, None] * k_vec
            hw_pw = tl.sum(tiles * kw[:, :, None], axis=1)
            hw_sub = tl.sum(tl.reshape(hw_pw, [BT_SUB_W, W, BV]), axis=1)
            tl.store(
                H_write_ptr + a_sub_s[:, None] * V + o_v[None, :],
                hw_sub,
                mask=m_sub[:, None] & m_v[None, :],
            )
            t_base += BT_SUB_W
        tl.debug_barrier()

        # --- F3: Exact WY V_new = A_act @ (beta * (V - H_write)) ---
        a_all = tl.load(chunk_act_idx_ptr + c * BA + o_a)
        valid = a_all >= 0
        a_all_s = tl.where(valid, a_all, 0).to(tl.int64)
        b_beta = tl.load(beta_act_ptr + a_all_s, mask=valid, other=0.0).to(tl.float32)
        b_v = tl.load(
            v_act_ptr + a_all_s[:, None] * V + o_v[None, :],
            mask=valid[:, None] & m_v[None, :],
            other=0.0,
        ).to(tl.float32)
        b_hw = tl.load(
            H_write_ptr + a_all_s[:, None] * V + o_v[None, :],
            mask=valid[:, None] & m_v[None, :],
            other=0.0,
        ).to(tl.float32)
        b_rhs = tl.where(valid[:, None], b_beta[:, None] * (b_v - b_hw), 0.0)
        b_A = tl.load(A_act_ptr + c * (BA * BA) + o_a[:, None] * BA + o_a[None, :]).to(tl.float32)
        b_vnew = tl.dot(b_A, b_rhs, input_precision="ieee")
        tl.store(
            V_new_ptr + a_all_s[:, None] * V + o_v[None, :],
            b_vnew,
            mask=valid[:, None] & m_v[None, :],
        )
        tl.debug_barrier()

        # --- F4b: FP32 atomic_add into S_compact (0 slot_gen, 0 zero-memset!) ---
        t_base = 0
        while t_base < BA:
            pos_pw = t_base + (o_pw // W)
            w_idx = o_pw % W
            a_pw = tl.load(chunk_act_idx_ptr + c * BA + pos_pw)
            m_pw = a_pw >= 0
            a_pw_s = tl.where(m_pw, a_pw, 0).to(tl.int64)

            pages = tl.load(page_w_act_ptr + a_pw_s * W + w_idx, mask=m_pw, other=0).to(tl.int64)
            gw = tl.load(gw_act_ptr + a_pw_s * W + w_idx, mask=m_pw, other=0.0).to(tl.float32)
            k_vec = tl.load(
                k_act_ptr + a_pw_s[:, None] * R_dim + o_r[None, :],
                mask=m_pw[:, None] & m_r[None, :],
                other=0.0,
            ).to(tl.float32)
            vnew = tl.load(
                V_new_ptr + a_pw_s[:, None] * V + o_v[None, :],
                mask=m_pw[:, None] & m_v[None, :],
                other=0.0,
            ).to(tl.float32)
            delta_tiles = (gw[:, None] * k_vec)[:, :, None] * vnew[:, None, :]
            s_ptrs = (
                S_compact_ptr
                + pages[:, None, None] * (R_dim * V)
                + o_r[None, :, None] * V
                + o_v[None, None, :]
            )
            tl.atomic_add(
                s_ptrs,
                delta_tiles,
                mask=m_pw[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
            )
            t_base += BT_SUB_W
        tl.debug_barrier()


@triton.jit
def _stage_a_wy_bwd_kernel(
    s_chunk_start_ptr,  # [N_act_streams] int32
    s_nchunks_ptr,  # [N_act_streams] int32
    chunk_act_idx_ptr,  # [N_act_chunks, BA] int32
    A_act_ptr,  # [N_act_chunks, BA, BA] fp32
    first_hit_ptr,  # [N_act_chunks, BA, W] int8
    undo_idx_ptr,  # [N_act_chunks, BA, W] int32
    page_w_act_ptr,  # [N_act, W] int32
    gw_act_ptr,  # [N_act, W]
    k_act_ptr,  # [N_act, R_dim]
    v_act_ptr,  # [N_act, V]
    beta_act_ptr,  # [N_act] fp32
    S_compact_ptr,  # [N_act_pages, R_dim, V] fp32 (starts at exact post-fwd state!)
    S_undo_ptr,  # [n_undo, R_dim, V] undo_dtype
    H_write_ptr,  # [N_act, V] fp32
    V_new_ptr,  # [N_act, V] fp32
    dV_new_in_ptr,  # [N_act, V] fp32 (upstream gradient from Stage B!)
    dS_compact_ptr,  # [N_act_pages, R_dim, V] fp32 (zero-initialized!)
    # Outputs
    dV_act_ptr,  # [N_act, V] fp32
    d_beta_act_ptr,  # [N_act] fp32 (zero-initialized!)
    dA_act_ptr,  # [N_act_chunks, BA, BA] fp32 (zero-initialized!)
    d_kw_a_ptr,  # [N_act, W, R_dim] fp32 (zero-initialized!)
    N_act_streams,
    BA: tl.constexpr,
    W: tl.constexpr,
    R_dim: tl.constexpr,
    R_PAD: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BT_SUB_W: tl.constexpr,
    P_W: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_s = tl.program_id(1)
    if i_s >= N_act_streams:
        return

    c_start = tl.load(s_chunk_start_ptr + i_s)
    n_chunks = tl.load(s_nchunks_ptr + i_s)

    o_r = tl.arange(0, R_PAD)
    m_r = o_r < R_dim
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_a = tl.arange(0, BA)
    o_pw = tl.arange(0, P_W)
    o_ts = tl.arange(0, BT_SUB_W)

    for rev_c in range(n_chunks):
        c = (c_start + n_chunks - 1 - rev_c).to(tl.int64)

        # --- B1: Undo S_compact to pre-chunk state ---
        t_base = 0
        while t_base < BA:
            pos_pw = t_base + (o_pw // W)
            w_idx = o_pw % W
            a_pw = tl.load(chunk_act_idx_ptr + c * BA + pos_pw)
            m_pw = a_pw >= 0
            a_pw_s = tl.where(m_pw, a_pw, 0).to(tl.int64)

            fh_off = (c * BA + pos_pw) * W + w_idx
            fh = tl.load(first_hit_ptr + fh_off, mask=m_pw, other=0)
            fh_m = m_pw & (fh != 0)
            pages = tl.load(page_w_act_ptr + a_pw_s * W + w_idx, mask=fh_m, other=0).to(tl.int64)
            u_idx = tl.load(undo_idx_ptr + fh_off, mask=fh_m, other=0).to(tl.int64)
            u_ptrs = (
                S_undo_ptr
                + u_idx[:, None, None] * (R_dim * V)
                + o_r[None, :, None] * V
                + o_v[None, None, :]
            )
            u_tiles = tl.load(
                u_ptrs,
                mask=fh_m[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                other=0.0,
            ).to(tl.float32)
            s_ptrs = (
                S_compact_ptr
                + pages[:, None, None] * (R_dim * V)
                + o_r[None, :, None] * V
                + o_v[None, None, :]
            )
            tl.store(
                s_ptrs, u_tiles, mask=fh_m[:, None, None] & m_r[None, :, None] & m_v[None, None, :]
            )
            t_base += BT_SUB_W
        tl.debug_barrier()

        # --- B2_act: Add inter-chunk dS_compact contributions to dV_new and d_kw_a ---
        t_base = 0
        while t_base < BA:
            pos_sub = t_base + o_ts
            a_sub = tl.load(chunk_act_idx_ptr + c * BA + pos_sub)
            m_sub = a_sub >= 0
            a_sub_s = tl.where(m_sub, a_sub, 0).to(tl.int64)

            pos_pw = t_base + (o_pw // W)
            w_idx = o_pw % W
            a_pw = tl.load(chunk_act_idx_ptr + c * BA + pos_pw)
            m_pw = a_pw >= 0
            a_pw_s = tl.where(m_pw, a_pw, 0).to(tl.int64)

            pages = tl.load(page_w_act_ptr + a_pw_s * W + w_idx, mask=m_pw, other=0).to(tl.int64)
            ds_ptrs = (
                dS_compact_ptr
                + pages[:, None, None] * (R_dim * V)
                + o_r[None, :, None] * V
                + o_v[None, None, :]
            )
            ds_tiles = tl.load(
                ds_ptrs,
                mask=m_pw[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                other=0.0,
            ).to(tl.float32)

            gw = tl.load(gw_act_ptr + a_pw_s * W + w_idx, mask=m_pw, other=0.0).to(tl.float32)
            k_vec = tl.load(
                k_act_ptr + a_pw_s[:, None] * R_dim + o_r[None, :],
                mask=m_pw[:, None] & m_r[None, :],
                other=0.0,
            ).to(tl.float32)
            kw = gw[:, None] * k_vec
            vnew = tl.load(
                V_new_ptr + a_pw_s[:, None] * V + o_v[None, :],
                mask=m_pw[:, None] & m_v[None, :],
                other=0.0,
            ).to(tl.float32)

            dv_add = tl.sum(
                tl.reshape(tl.sum(ds_tiles * kw[:, :, None], axis=1), [BT_SUB_W, W, BV]), axis=1
            )
            dv_base = tl.load(
                dV_new_in_ptr + a_sub_s[:, None] * V + o_v[None, :],
                mask=m_sub[:, None] & m_v[None, :],
                other=0.0,
            ).to(tl.float32)
            tl.store(
                dV_act_ptr + a_sub_s[:, None] * V + o_v[None, :],
                dv_base + dv_add,
                mask=m_sub[:, None] & m_v[None, :],
            )

            dkw_e = tl.sum(ds_tiles * vnew[:, None, :], axis=2)
            tl.atomic_add(
                d_kw_a_ptr + (a_pw_s * W + w_idx)[:, None] * R_dim + o_r[None, :],
                dkw_e,
                mask=m_pw[:, None] & m_r[None, :],
            )
            t_base += BT_SUB_W
        tl.debug_barrier()

        # --- B3: Backprop through V_new = A_act @ (beta * (V - H_write)) ---
        a_all = tl.load(chunk_act_idx_ptr + c * BA + o_a)
        valid = a_all >= 0
        a_all_s = tl.where(valid, a_all, 0).to(tl.int64)
        b_beta = tl.load(beta_act_ptr + a_all_s, mask=valid, other=0.0).to(tl.float32)
        b_dVnew = tl.load(
            dV_act_ptr + a_all_s[:, None] * V + o_v[None, :],
            mask=valid[:, None] & m_v[None, :],
            other=0.0,
        ).to(tl.float32)
        b_v = tl.load(
            v_act_ptr + a_all_s[:, None] * V + o_v[None, :],
            mask=valid[:, None] & m_v[None, :],
            other=0.0,
        ).to(tl.float32)
        b_hw = tl.load(
            H_write_ptr + a_all_s[:, None] * V + o_v[None, :],
            mask=valid[:, None] & m_v[None, :],
            other=0.0,
        ).to(tl.float32)
        b_diff = tl.where(valid[:, None], b_v - b_hw, 0.0)
        b_rhs = tl.where(valid[:, None], b_beta[:, None] * b_diff, 0.0)

        b_dA = tl.dot(b_dVnew, tl.trans(b_rhs), input_precision="ieee")
        tl.atomic_add(
            dA_act_ptr + c * (BA * BA) + o_a[:, None] * BA + o_a[None, :],
            b_dA,
            mask=valid[:, None] & valid[None, :],
        )

        b_A = tl.load(A_act_ptr + c * (BA * BA) + o_a[:, None] * BA + o_a[None, :]).to(tl.float32)
        b_dB = tl.dot(tl.trans(b_A), b_dVnew, input_precision="ieee")
        b_dbeta = tl.sum(b_dB * b_diff, axis=1)
        tl.atomic_add(d_beta_act_ptr + a_all_s, b_dbeta, mask=valid)

        b_dV = tl.where(valid[:, None], b_beta[:, None] * b_dB, 0.0)
        tl.store(
            dV_act_ptr + a_all_s[:, None] * V + o_v[None, :],
            b_dV,
            mask=valid[:, None] & m_v[None, :],
        )
        tl.debug_barrier()

        # --- B5w_b: Backprop H_write = sum_m kw^T S_before -> d_kw_a & dS_compact ---
        t_base = 0
        while t_base < BA:
            pos_pw = t_base + (o_pw // W)
            w_idx = o_pw % W
            a_pw = tl.load(chunk_act_idx_ptr + c * BA + pos_pw)
            m_pw = a_pw >= 0
            a_pw_s = tl.where(m_pw, a_pw, 0).to(tl.int64)

            pages = tl.load(page_w_act_ptr + a_pw_s * W + w_idx, mask=m_pw, other=0).to(tl.int64)
            gw = tl.load(gw_act_ptr + a_pw_s * W + w_idx, mask=m_pw, other=0.0).to(tl.float32)
            k_vec = tl.load(
                k_act_ptr + a_pw_s[:, None] * R_dim + o_r[None, :],
                mask=m_pw[:, None] & m_r[None, :],
                other=0.0,
            ).to(tl.float32)
            kw = gw[:, None] * k_vec
            dhw = -tl.load(
                dV_act_ptr + a_pw_s[:, None] * V + o_v[None, :],
                mask=m_pw[:, None] & m_v[None, :],
                other=0.0,
            ).to(tl.float32)

            s_ptrs = (
                S_compact_ptr
                + pages[:, None, None] * (R_dim * V)
                + o_r[None, :, None] * V
                + o_v[None, None, :]
            )
            live_s = tl.load(
                s_ptrs,
                mask=m_pw[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                other=0.0,
            ).to(tl.float32)

            dkw_p = tl.sum(live_s * dhw[:, None, :], axis=2)
            tl.atomic_add(
                d_kw_a_ptr + (a_pw_s * W + w_idx)[:, None] * R_dim + o_r[None, :],
                dkw_p,
                mask=m_pw[:, None] & m_r[None, :],
            )
            ds_ptrs = (
                dS_compact_ptr
                + pages[:, None, None] * (R_dim * V)
                + o_r[None, :, None] * V
                + o_v[None, None, :]
            )
            tl.atomic_add(
                ds_ptrs,
                kw[:, :, None] * dhw[:, None, :],
                mask=m_pw[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
            )
            t_base += BT_SUB_W
        tl.debug_barrier()


@triton.jit
def _stage_a_intra_bwd_kernel(
    chunk_act_idx_ptr,  # [N_act_chunks, BA] int32
    A_act_ptr,  # [N_act_chunks, BA, BA] fp32
    dA_act_ptr,  # [N_act_chunks, BA, BA] fp32
    page_w_act_ptr,  # [N_act, W] int32
    gw_act_ptr,  # [N_act, W]
    k_act_ptr,  # [N_act, R_dim]
    beta_act_ptr,  # [N_act] fp32
    d_kw_tot_ptr,  # [N_act, W, R_dim] fp32 (d_kw_a + d_kw_b)
    dk_act_ptr,  # [N_act, R_dim] fp32
    dgw_act_ptr,  # [N_act, W] fp32
    dbeta_act_ptr,  # [N_act] fp32 (in-place += dbeta_intra)
    N_act_chunks,
    W_rt,
    BA: tl.constexpr,
    R_dim: tl.constexpr,
    R_DOT_PAD: tl.constexpr,
):
    i_c = tl.program_id(0)
    if i_c >= N_act_chunks:
        return

    c = i_c.to(tl.int64)
    o_a = tl.arange(0, BA)
    o_r = tl.arange(0, R_DOT_PAD)
    m_r = o_r < R_dim

    a_idx = tl.load(chunk_act_idx_ptr + c * BA + o_a)
    valid = a_idx >= 0
    a_safe = tl.where(valid, a_idx, 0).to(tl.int64)
    strict_lower = (o_a[:, None] > o_a[None, :]) & valid[:, None] & valid[None, :]

    beta_c = tl.load(beta_act_ptr + a_safe, mask=valid, other=0.0).to(tl.float32)
    k_blk = tl.load(
        k_act_ptr + a_safe[:, None] * R_dim + o_r[None, :],
        mask=valid[:, None] & m_r[None, :],
        other=0.0,
    ).to(tl.float32)
    if R_dim == 1:
        k_dot = tl.full([BA, BA], 1.0, dtype=tl.float32)
    else:
        k_dot = tl.dot(k_blk, tl.trans(k_blk), input_precision="ieee")

    A = tl.load(A_act_ptr + c * (BA * BA) + o_a[:, None] * BA + o_a[None, :]).to(tl.float32)
    dA = tl.load(dA_act_ptr + c * (BA * BA) + o_a[:, None] * BA + o_a[None, :]).to(tl.float32)
    dL = -tl.dot(
        tl.dot(tl.trans(A), dA, input_precision="ieee"), tl.trans(A), input_precision="ieee"
    )
    dL = tl.where(strict_lower, dL, 0.0)

    O_kk = tl.zeros([BA, BA], dtype=tl.float32)
    for m in range(W_rt):
        pw_m = tl.load(page_w_act_ptr + a_safe * W_rt + m, mask=valid, other=-1)
        gw_m = tl.load(gw_act_ptr + a_safe * W_rt + m, mask=valid, other=0.0).to(tl.float32)
        for n in range(W_rt):
            pw_n = tl.load(page_w_act_ptr + a_safe * W_rt + n, mask=valid, other=-2)
            gw_n = tl.load(gw_act_ptr + a_safe * W_rt + n, mask=valid, other=0.0).to(tl.float32)
            match_kk = (pw_m[:, None] == pw_n[None, :]) & strict_lower
            O_kk += tl.where(match_kk, gw_m[:, None] * gw_n[None, :], 0.0)

    dbeta_old = tl.load(dbeta_act_ptr + a_safe, mask=valid, other=0.0).to(tl.float32)
    dbeta_intra = tl.sum(dL * k_dot * O_kk, axis=1)
    tl.store(dbeta_act_ptr + a_safe, dbeta_old + dbeta_intra, mask=valid)

    dk_acc = tl.zeros([BA, R_DOT_PAD], dtype=tl.float32)
    if R_dim > 1:
        d_kdot = dL * beta_c[:, None] * O_kk
        dk_acc += tl.dot(d_kdot + tl.trans(d_kdot), k_blk, input_precision="ieee")

    d_Okk = dL * beta_c[:, None] * k_dot
    for m in range(W_rt):
        pw_m = tl.load(page_w_act_ptr + a_safe * W_rt + m, mask=valid, other=-1)
        gw_m = tl.load(gw_act_ptr + a_safe * W_rt + m, mask=valid, other=0.0).to(tl.float32)
        dkw_m = tl.load(
            d_kw_tot_ptr + (a_safe * W_rt + m)[:, None] * R_dim + o_r[None, :],
            mask=valid[:, None] & m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        if R_dim > 1:
            dk_acc += dkw_m * gw_m[:, None]
        dgw_m = tl.sum(dkw_m * k_blk, axis=1)
        for n in range(W_rt):
            pw_n = tl.load(page_w_act_ptr + a_safe * W_rt + n, mask=valid, other=-2)
            gw_n = tl.load(gw_act_ptr + a_safe * W_rt + n, mask=valid, other=0.0).to(tl.float32)
            match_row = (pw_m[:, None] == pw_n[None, :]) & strict_lower
            match_col = (pw_n[:, None] == pw_m[None, :]) & strict_lower
            dgw_m += tl.sum(tl.where(match_row, d_Okk * gw_n[None, :], 0.0), axis=1)
            dgw_m += tl.sum(tl.where(match_col, d_Okk * gw_n[:, None], 0.0), axis=0)
        tl.store(dgw_act_ptr + a_safe * W_rt + m, dgw_m, mask=valid)

    tl.store(
        dk_act_ptr + a_safe[:, None] * R_dim + o_r[None, :],
        dk_acc,
        mask=valid[:, None] & m_r[None, :],
    )


# ============================================================================
# 3. Tier 3B: Stage B — Slot-Centric Register-Resident Tensor-Core Readout
# ============================================================================


@triton.jit
def _stage_b_fwd_kernel(
    live_pages_ptr,  # [N_live_buckets] int32
    w_offsets_ptr,  # [N_act_pages + 1] int32
    w_counts_ptr,  # [N_act_pages] int32
    r_offsets_ptr,  # [N_act_pages + 1] int32
    r_counts_ptr,  # [N_act_pages] int32
    tw_sorted_ptr,  # [N_act * W] int32
    tr_sorted_ptr,  # [N_live_r] int32
    kw_sorted_ptr,  # [N_act * W, R_dim] fp32
    vnew_sorted_ptr,  # [N_act * W, V] fp32
    qr_sorted_ptr,  # [N_live_r, R_dim] fp32
    y_sorted_ptr,  # [N_live_r, V] fp32
    N_live_buckets,
    R_dim: tl.constexpr,
    V: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    R_DOT_PAD: tl.constexpr,
    V_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N_live_buckets:
        return

    page = tl.load(live_pages_ptr + pid)
    w0 = tl.load(w_offsets_ptr + page)
    K_u = tl.load(w_counts_ptr + page)
    r0 = tl.load(r_offsets_ptr + page)
    Q_u = tl.load(r_counts_ptr + page)

    o_q = tl.arange(0, BQ)
    o_k = tl.arange(0, BK)
    o_r = tl.arange(0, R_DOT_PAD)
    m_r = o_r < R_dim
    o_v = tl.arange(0, V_PAD)
    m_v = o_v < V

    # Fast path (~98% of buckets): single-shot 16x16 Tensor Core matmul, ZERO loop!
    if K_u <= BK and Q_u <= BQ:
        m_q = o_q < Q_u
        m_k = o_k < K_u
        tr = tl.load(tr_sorted_ptr + (r0 + o_q).to(tl.int64), mask=m_q, other=-1)
        tw = tl.load(tw_sorted_ptr + (w0 + o_k).to(tl.int64), mask=m_k, other=2147483647)
        qr = tl.load(
            qr_sorted_ptr + (r0 + o_q).to(tl.int64)[:, None] * R_dim + o_r[None, :],
            mask=m_q[:, None] & m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        kw = tl.load(
            kw_sorted_ptr + (w0 + o_k).to(tl.int64)[:, None] * R_dim + o_r[None, :],
            mask=m_k[:, None] & m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        vn = tl.load(
            vnew_sorted_ptr + (w0 + o_k).to(tl.int64)[:, None] * V + o_v[None, :],
            mask=m_k[:, None] & m_v[None, :],
            other=0.0,
        ).to(tl.float32)

        m_causal = m_q[:, None] & m_k[None, :] & (tr[:, None] >= tw[None, :])
        scores = tl.where(m_causal, tl.dot(qr, tl.trans(kw), input_precision="ieee"), 0.0)
        y = tl.dot(scores, vn, input_precision="ieee")
        tl.store(
            y_sorted_ptr + (r0 + o_q).to(tl.int64)[:, None] * V + o_v[None, :],
            y,
            mask=m_q[:, None] & m_v[None, :],
        )
        return

    # General O(K_u + Q_u) register-resident S_reg scan (strictly linear even for hot slots!)
    S_reg = tl.zeros([R_DOT_PAD, V_PAD], dtype=tl.float32)
    wb_done = 0
    q0 = 0
    while q0 < Q_u:
        q_last_idx = tl.minimum(q0 + BQ - 1, Q_u - 1)
        t_q_min = tl.load(tr_sorted_ptr + (r0 + q0).to(tl.int64))
        t_q_max = tl.load(tr_sorted_ptr + (r0 + q_last_idx).to(tl.int64))

        # Fold all write blocks completely strictly before t_q_min into S_reg ONCE
        advancing = 1
        while wb_done < K_u and advancing == 1:
            w_last_idx = tl.minimum(wb_done + BK - 1, K_u - 1)
            tw_last = tl.load(tw_sorted_ptr + (w0 + w_last_idx).to(tl.int64))
            if tw_last < t_q_min:
                m_k = (wb_done + o_k) < K_u
                kw_b = tl.load(
                    kw_sorted_ptr
                    + (w0 + wb_done + o_k).to(tl.int64)[:, None] * R_dim
                    + o_r[None, :],
                    mask=m_k[:, None] & m_r[None, :],
                    other=0.0,
                ).to(tl.float32)
                vn_b = tl.load(
                    vnew_sorted_ptr + (w0 + wb_done + o_k).to(tl.int64)[:, None] * V + o_v[None, :],
                    mask=m_k[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                S_reg += tl.dot(tl.trans(kw_b), vn_b, input_precision="ieee")
                wb_done += BK
            else:
                advancing = 0

        m_q = (q0 + o_q) < Q_u
        tr_b = tl.load(tr_sorted_ptr + (r0 + q0 + o_q).to(tl.int64), mask=m_q, other=-1)
        qr_b = tl.load(
            qr_sorted_ptr + (r0 + q0 + o_q).to(tl.int64)[:, None] * R_dim + o_r[None, :],
            mask=m_q[:, None] & m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        y_b = tl.dot(qr_b, S_reg, input_precision="ieee")

        # Handle straddling write blocks whose first write <= t_q_max
        wb = wb_done
        scanning = 1
        while wb < K_u and scanning == 1:
            tw_first = tl.load(tw_sorted_ptr + (w0 + wb).to(tl.int64))
            if tw_first > t_q_max:
                scanning = 0
            else:
                m_k = (wb + o_k) < K_u
                tw_b = tl.load(
                    tw_sorted_ptr + (w0 + wb + o_k).to(tl.int64), mask=m_k, other=2147483647
                )
                kw_b = tl.load(
                    kw_sorted_ptr + (w0 + wb + o_k).to(tl.int64)[:, None] * R_dim + o_r[None, :],
                    mask=m_k[:, None] & m_r[None, :],
                    other=0.0,
                ).to(tl.float32)
                vn_b = tl.load(
                    vnew_sorted_ptr + (w0 + wb + o_k).to(tl.int64)[:, None] * V + o_v[None, :],
                    mask=m_k[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                m_causal = m_q[:, None] & m_k[None, :] & (tr_b[:, None] >= tw_b[None, :])
                sc = tl.where(m_causal, tl.dot(qr_b, tl.trans(kw_b), input_precision="ieee"), 0.0)
                y_b += tl.dot(sc, vn_b, input_precision="ieee")
                wb += BK

        tl.store(
            y_sorted_ptr + (r0 + q0 + o_q).to(tl.int64)[:, None] * V + o_v[None, :],
            y_b,
            mask=m_q[:, None] & m_v[None, :],
        )
        q0 += BQ


@triton.jit
def _stage_b_bwd_kernel(
    live_pages_ptr,  # [N_live_buckets] int32
    w_offsets_ptr,  # [N_act_pages + 1] int32
    w_counts_ptr,  # [N_act_pages] int32
    r_offsets_ptr,  # [N_act_pages + 1] int32
    r_counts_ptr,  # [N_act_pages] int32
    tw_sorted_ptr,  # [N_act * W] int32
    tr_sorted_ptr,  # [N_live_r] int32
    kw_sorted_ptr,  # [N_act * W, R_dim] fp32
    vnew_sorted_ptr,  # [N_act * W, V] fp32
    qr_sorted_ptr,  # [N_live_r, R_dim] fp32
    dy_sorted_ptr,  # [N_live_r, V] fp32
    dvnew_sorted_ptr,  # [N_act * W, V] fp32 (zero-initialized!)
    dkw_b_sorted_ptr,  # [N_act * W, R_dim] fp32 (zero-initialized!)
    dqr_sorted_ptr,  # [N_live_r, R_dim] fp32
    N_live_buckets,
    R_dim: tl.constexpr,
    V: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    R_DOT_PAD: tl.constexpr,
    V_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N_live_buckets:
        return

    page = tl.load(live_pages_ptr + pid)
    w0 = tl.load(w_offsets_ptr + page)
    K_u = tl.load(w_counts_ptr + page)
    r0 = tl.load(r_offsets_ptr + page)
    Q_u = tl.load(r_counts_ptr + page)

    o_q = tl.arange(0, BQ)
    o_k = tl.arange(0, BK)
    o_r = tl.arange(0, R_DOT_PAD)
    m_r = o_r < R_dim
    o_v = tl.arange(0, V_PAD)
    m_v = o_v < V

    # Fast path (~98% of buckets): single-shot 16x16 Tensor Core backward, ZERO loop, ZERO atomics!
    if K_u <= BK and Q_u <= BQ:
        m_q = o_q < Q_u
        m_k = o_k < K_u
        tr = tl.load(tr_sorted_ptr + (r0 + o_q).to(tl.int64), mask=m_q, other=-1)
        tw = tl.load(tw_sorted_ptr + (w0 + o_k).to(tl.int64), mask=m_k, other=2147483647)
        qr = tl.load(
            qr_sorted_ptr + (r0 + o_q).to(tl.int64)[:, None] * R_dim + o_r[None, :],
            mask=m_q[:, None] & m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        kw = tl.load(
            kw_sorted_ptr + (w0 + o_k).to(tl.int64)[:, None] * R_dim + o_r[None, :],
            mask=m_k[:, None] & m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        vn = tl.load(
            vnew_sorted_ptr + (w0 + o_k).to(tl.int64)[:, None] * V + o_v[None, :],
            mask=m_k[:, None] & m_v[None, :],
            other=0.0,
        ).to(tl.float32)
        dy = tl.load(
            dy_sorted_ptr + (r0 + o_q).to(tl.int64)[:, None] * V + o_v[None, :],
            mask=m_q[:, None] & m_v[None, :],
            other=0.0,
        ).to(tl.float32)

        m_causal = m_q[:, None] & m_k[None, :] & (tr[:, None] >= tw[None, :])
        C = tl.where(m_causal, tl.dot(qr, tl.trans(kw), input_precision="ieee"), 0.0)
        D = tl.where(m_causal, tl.dot(dy, tl.trans(vn), input_precision="ieee"), 0.0)
        dvnew = tl.dot(tl.trans(C), dy, input_precision="ieee")
        dqr = tl.dot(D, kw, input_precision="ieee")
        dkw = tl.dot(tl.trans(D), qr, input_precision="ieee")

        tl.store(
            dvnew_sorted_ptr + (w0 + o_k).to(tl.int64)[:, None] * V + o_v[None, :],
            dvnew,
            mask=m_k[:, None] & m_v[None, :],
        )
        tl.store(
            dkw_b_sorted_ptr + (w0 + o_k).to(tl.int64)[:, None] * R_dim + o_r[None, :],
            dkw,
            mask=m_k[:, None] & m_r[None, :],
        )
        tl.store(
            dqr_sorted_ptr + (r0 + o_q).to(tl.int64)[:, None] * R_dim + o_r[None, :],
            dqr,
            mask=m_q[:, None] & m_r[None, :],
        )
        return

    # Pass 1 (Forward register scan with S_reg): compute dqr_sorted
    S_reg = tl.zeros([R_DOT_PAD, V_PAD], dtype=tl.float32)
    wb_done = 0
    q0 = 0
    while q0 < Q_u:
        q_last_idx = tl.minimum(q0 + BQ - 1, Q_u - 1)
        t_q_min = tl.load(tr_sorted_ptr + (r0 + q0).to(tl.int64))
        t_q_max = tl.load(tr_sorted_ptr + (r0 + q_last_idx).to(tl.int64))

        advancing = 1
        while wb_done < K_u and advancing == 1:
            w_last_idx = tl.minimum(wb_done + BK - 1, K_u - 1)
            tw_last = tl.load(tw_sorted_ptr + (w0 + w_last_idx).to(tl.int64))
            if tw_last < t_q_min:
                m_k = (wb_done + o_k) < K_u
                kw_b = tl.load(
                    kw_sorted_ptr
                    + (w0 + wb_done + o_k).to(tl.int64)[:, None] * R_dim
                    + o_r[None, :],
                    mask=m_k[:, None] & m_r[None, :],
                    other=0.0,
                ).to(tl.float32)
                vn_b = tl.load(
                    vnew_sorted_ptr + (w0 + wb_done + o_k).to(tl.int64)[:, None] * V + o_v[None, :],
                    mask=m_k[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                S_reg += tl.dot(tl.trans(kw_b), vn_b, input_precision="ieee")
                wb_done += BK
            else:
                advancing = 0

        m_q = (q0 + o_q) < Q_u
        tr_b = tl.load(tr_sorted_ptr + (r0 + q0 + o_q).to(tl.int64), mask=m_q, other=-1)
        dy_b = tl.load(
            dy_sorted_ptr + (r0 + q0 + o_q).to(tl.int64)[:, None] * V + o_v[None, :],
            mask=m_q[:, None] & m_v[None, :],
            other=0.0,
        ).to(tl.float32)
        dqr_b = tl.dot(dy_b, tl.trans(S_reg), input_precision="ieee")

        wb = wb_done
        scanning = 1
        while wb < K_u and scanning == 1:
            tw_first = tl.load(tw_sorted_ptr + (w0 + wb).to(tl.int64))
            if tw_first > t_q_max:
                scanning = 0
            else:
                m_k = (wb + o_k) < K_u
                tw_b = tl.load(
                    tw_sorted_ptr + (w0 + wb + o_k).to(tl.int64), mask=m_k, other=2147483647
                )
                kw_b = tl.load(
                    kw_sorted_ptr + (w0 + wb + o_k).to(tl.int64)[:, None] * R_dim + o_r[None, :],
                    mask=m_k[:, None] & m_r[None, :],
                    other=0.0,
                ).to(tl.float32)
                vn_b = tl.load(
                    vnew_sorted_ptr + (w0 + wb + o_k).to(tl.int64)[:, None] * V + o_v[None, :],
                    mask=m_k[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                m_causal = m_q[:, None] & m_k[None, :] & (tr_b[:, None] >= tw_b[None, :])
                D_b = tl.where(m_causal, tl.dot(dy_b, tl.trans(vn_b), input_precision="ieee"), 0.0)
                dqr_b += tl.dot(D_b, kw_b, input_precision="ieee")
                wb += BK

        tl.store(
            dqr_sorted_ptr + (r0 + q0 + o_q).to(tl.int64)[:, None] * R_dim + o_r[None, :],
            dqr_b,
            mask=m_q[:, None] & m_r[None, :],
        )
        q0 += BQ

    # Pass 2 (Reverse register scan with dS_reg): compute dvnew_sorted and dkw_b_sorted
    dS_reg = tl.zeros([R_DOT_PAD, V_PAD], dtype=tl.float32)
    qb_done = ((Q_u + BQ - 1) // BQ) * BQ
    wb = ((K_u - 1) // BK) * BK
    while wb >= 0:
        w_last_idx = tl.minimum(wb + BK - 1, K_u - 1)
        tw_min = tl.load(tw_sorted_ptr + (w0 + wb).to(tl.int64))
        tw_max = tl.load(tw_sorted_ptr + (w0 + w_last_idx).to(tl.int64))

        # Fold all read blocks strictly after tw_max into dS_reg ONCE
        retreating = 1
        while qb_done > 0 and retreating == 1:
            qb_prev = qb_done - BQ
            tr_first = tl.load(tr_sorted_ptr + (r0 + qb_prev).to(tl.int64))
            if tr_first > tw_max:
                m_q = (qb_prev + o_q) < Q_u
                qr_b = tl.load(
                    qr_sorted_ptr
                    + (r0 + qb_prev + o_q).to(tl.int64)[:, None] * R_dim
                    + o_r[None, :],
                    mask=m_q[:, None] & m_r[None, :],
                    other=0.0,
                ).to(tl.float32)
                dy_b = tl.load(
                    dy_sorted_ptr + (r0 + qb_prev + o_q).to(tl.int64)[:, None] * V + o_v[None, :],
                    mask=m_q[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                dS_reg += tl.dot(tl.trans(qr_b), dy_b, input_precision="ieee")
                qb_done = qb_prev
            else:
                retreating = 0

        m_k = (wb + o_k) < K_u
        tw_b = tl.load(tw_sorted_ptr + (w0 + wb + o_k).to(tl.int64), mask=m_k, other=2147483647)
        kw_b = tl.load(
            kw_sorted_ptr + (w0 + wb + o_k).to(tl.int64)[:, None] * R_dim + o_r[None, :],
            mask=m_k[:, None] & m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        vn_b = tl.load(
            vnew_sorted_ptr + (w0 + wb + o_k).to(tl.int64)[:, None] * V + o_v[None, :],
            mask=m_k[:, None] & m_v[None, :],
            other=0.0,
        ).to(tl.float32)

        dv_b = tl.dot(kw_b, dS_reg, input_precision="ieee")
        dkw_b = tl.dot(vn_b, tl.trans(dS_reg), input_precision="ieee")

        qb = qb_done - BQ
        scanning = 1
        while qb >= 0 and scanning == 1:
            q_last_idx = tl.minimum(qb + BQ - 1, Q_u - 1)
            tr_last = tl.load(tr_sorted_ptr + (r0 + q_last_idx).to(tl.int64))
            if tr_last < tw_min:
                scanning = 0
            else:
                m_q = (qb + o_q) < Q_u
                tr_b = tl.load(tr_sorted_ptr + (r0 + qb + o_q).to(tl.int64), mask=m_q, other=-1)
                qr_b = tl.load(
                    qr_sorted_ptr + (r0 + qb + o_q).to(tl.int64)[:, None] * R_dim + o_r[None, :],
                    mask=m_q[:, None] & m_r[None, :],
                    other=0.0,
                ).to(tl.float32)
                dy_b = tl.load(
                    dy_sorted_ptr + (r0 + qb + o_q).to(tl.int64)[:, None] * V + o_v[None, :],
                    mask=m_q[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                m_causal = m_q[:, None] & m_k[None, :] & (tr_b[:, None] >= tw_b[None, :])
                C_b = tl.where(m_causal, tl.dot(qr_b, tl.trans(kw_b), input_precision="ieee"), 0.0)
                D_b = tl.where(m_causal, tl.dot(dy_b, tl.trans(vn_b), input_precision="ieee"), 0.0)
                dv_b += tl.dot(tl.trans(C_b), dy_b, input_precision="ieee")
                dkw_b += tl.dot(tl.trans(D_b), qr_b, input_precision="ieee")
                qb -= BQ

        tl.store(
            dvnew_sorted_ptr + (w0 + wb + o_k).to(tl.int64)[:, None] * V + o_v[None, :],
            dv_b,
            mask=m_k[:, None] & m_v[None, :],
        )
        tl.store(
            dkw_b_sorted_ptr + (w0 + wb + o_k).to(tl.int64)[:, None] * R_dim + o_r[None, :],
            dkw_b,
            mask=m_k[:, None] & m_r[None, :],
        )
        wb -= BK


# ============================================================================
# 4. Autograd Wrapper for Tier 3A + Tier 3B (`chunk_micro_matrix_sdm_ultrafast`)
# ============================================================================


def _build_stream_ids(
    doc_ids: Optional[torch.Tensor], B: int, G: int, T: int, device: torch.device
) -> torch.Tensor:
    """Build strictly `(b, g, t)`-monotonic document stream IDs `[B, G, T]` (`-1` on pad)."""
    if doc_ids is None:
        return (
            torch.arange(B * G, device=device, dtype=torch.int32)
            .view(B, G, 1)
            .expand(B, G, T)
            .contiguous()
        )
    is_new = torch.zeros((B, T), device=device, dtype=torch.int32)
    is_new[:, 0] = 1
    if T > 1:
        is_new[:, 1:] = (doc_ids[:, 1:] != doc_ids[:, :-1]).to(torch.int32)
    seg_local = torch.cumsum(is_new, dim=1, dtype=torch.int32) - 1  # [B, T]
    segs_per_b = seg_local[:, -1] + 1  # [B]
    b_seg_off = F.pad(torch.cumsum(segs_per_b, dim=0, dtype=torch.int32)[:-1], (1, 0))  # [B]
    g_idx = torch.arange(G, device=device, dtype=torch.int32).view(1, G, 1)
    stream_id = (
        b_seg_off.view(B, 1, 1) * G + g_idx * segs_per_b.view(B, 1, 1) + seg_local.view(B, 1, T)
    )
    pad_mask = (doc_ids < 0).view(B, 1, T)
    return torch.where(pad_mask, torch.full_like(stream_id, -1), stream_id).contiguous()


class _ChunkMicroMatrixSDMUltFastFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        k_loc: torch.Tensor,
        q_loc: torch.Tensor,
        idx_w: torch.Tensor,
        gamma_w: torch.Tensor,
        idx_r: torch.Tensor,
        gamma_r: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        doc_ids: Optional[torch.Tensor],
        N_slots: int,
        chunk_size: int = 64,
        undo_dtype: torch.dtype = torch.bfloat16,
    ):
        B, G, T, R_dim = k_loc.shape
        W = idx_w.shape[-1]
        R_mat = idx_r.shape[-1]
        V = v.shape[-1]
        BA = chunk_size
        device = v.device
        dtype = v.dtype
        orig_beta_dtype = beta.dtype

        stream_id = _build_stream_ids(doc_ids, B, G, T, device)  # [B, G, T] int32
        act_mask_flat = ((stream_id >= 0) & (beta.float() > 0.0)).reshape(-1)
        act_flat_pos = torch.nonzero(act_mask_flat, as_tuple=False).squeeze(-1)
        n_act = int(act_flat_pos.numel())

        if n_act == 0:
            ctx.empty_case = True
            ctx.meta_empty = (
                B,
                G,
                T,
                R_dim,
                W,
                R_mat,
                V,
                k_loc.dtype,
                q_loc.dtype,
                gamma_w.dtype,
                gamma_r.dtype,
                dtype,
                orig_beta_dtype,
            )
            return torch.zeros((B, G, T, V), device=device, dtype=dtype)

        ctx.empty_case = False
        BGT = B * G * T

        # 1. Compact active write arrays (strictly monotonic in `(stream_id, t)`!)
        act_stream = stream_id.reshape(BGT).index_select(0, act_flat_pos)
        act_t = (act_flat_pos % T).to(torch.int32)
        k_act = k_loc.reshape(BGT, R_dim).index_select(0, act_flat_pos).contiguous()
        iw_act = idx_w.reshape(BGT, W).index_select(0, act_flat_pos).to(torch.int32).contiguous()
        gw_act = gamma_w.reshape(BGT, W).index_select(0, act_flat_pos).contiguous()
        v_act = v.reshape(BGT, V).index_select(0, act_flat_pos).contiguous()
        beta_act = beta.reshape(BGT).index_select(0, act_flat_pos).float().contiguous()

        # 2. Virtual active page table (compact page_id in [0, N_act_pages), 0 N_slots blowup!)
        w_key_flat = (
            act_stream.to(torch.int64)[:, None] * N_slots + iw_act.to(torch.int64)
        ).reshape(-1)
        unique_w_keys, inv_page = torch.unique(w_key_flat, sorted=True, return_inverse=True)
        n_act_pages = int(unique_w_keys.numel())
        page_w_flat = inv_page.to(torch.int32)
        page_w_act = page_w_flat.view(n_act, W).contiguous()

        # 3. Pack active writes per non-empty stream into dense BA=64 chunks
        _, s_counts = torch.unique_consecutive(act_stream, return_counts=True)
        n_act_streams = int(s_counts.numel())
        s_counts_i32 = s_counts.to(torch.int32)
        s_act_start = F.pad(torch.cumsum(s_counts_i32, dim=0, dtype=torch.int32)[:-1], (1, 0))
        s_nchunks = ((s_counts_i32 + BA - 1) // BA).to(torch.int32)
        s_chunk_start = F.pad(torch.cumsum(s_nchunks, dim=0, dtype=torch.int32)[:-1], (1, 0))
        n_act_chunks = int((s_chunk_start[-1] + s_nchunks[-1]).item())

        chunk_act_idx = torch.empty((n_act_chunks, BA), device=device, dtype=torch.int32)
        _fill_chunk_act_idx_kernel[(n_act_streams,)](
            s_act_start,
            s_counts_i32,
            s_chunk_start,
            s_nchunks,
            chunk_act_idx,
            n_act_streams,
            BA=BA,
            num_warps=2,
        )

        # 4. Stage A Forward (Document-Parallel Dense-Active-Only WY -> v_new)
        R_PAD = triton.next_power_of_2(R_dim)
        R_DOT_PAD = max(16, R_PAD)
        V_PAD = max(16, triton.next_power_of_2(V))
        BV = 16 if V >= 16 else triton.next_power_of_2(V)
        NV = (V + BV - 1) // BV

        bt_sub_w = 16
        while bt_sub_w > 1 and (bt_sub_w * W * R_PAD) > 512:
            bt_sub_w //= 2
        P_W = bt_sub_w * W

        L_act = torch.empty((n_act_chunks, BA, BA), device=device, dtype=torch.float32)
        first_hit = torch.empty((n_act_chunks, BA, W), device=device, dtype=torch.int8)
        _stage_a_prep_kernel[(n_act_chunks,)](
            chunk_act_idx,
            page_w_act,
            gw_act,
            k_act,
            beta_act,
            L_act,
            first_hit,
            n_act_chunks,
            W,
            BA=BA,
            R_dim=R_dim,
            R_DOT_PAD=R_DOT_PAD,
            num_warps=4,
        )
        A_act = _solve_unit_lower_tril(L_act.unsqueeze(0)).squeeze(0).contiguous()
        del L_act

        need_grad = (
            ctx.needs_input_grad[0]
            or ctx.needs_input_grad[1]
            or ctx.needs_input_grad[6]
            or ctx.needs_input_grad[7]
        )
        if need_grad:
            fh_csum = torch.cumsum(first_hit.view(-1), dim=0, dtype=torch.int32)
            n_undo = max(1, int(fh_csum[-1].item()))
            undo_idx = (fh_csum - 1).view(n_act_chunks, BA, W).contiguous()
            S_undo = torch.empty((n_undo, R_dim, V), device=device, dtype=undo_dtype)
        else:
            n_undo = 1
            undo_idx = torch.empty((1,), device=device, dtype=torch.int32)
            S_undo = torch.empty((1, R_dim, V), device=device, dtype=undo_dtype)

        S_compact = torch.zeros((n_act_pages, R_dim, V), device=device, dtype=torch.float32)
        H_write = torch.empty((n_act, V), device=device, dtype=torch.float32)
        V_new = torch.empty((n_act, V), device=device, dtype=torch.float32)

        _stage_a_wy_fwd_kernel[(NV, n_act_streams)](
            s_chunk_start,
            s_nchunks,
            chunk_act_idx,
            A_act,
            first_hit,
            undo_idx,
            page_w_act,
            gw_act,
            k_act,
            v_act,
            beta_act,
            S_compact,
            S_undo,
            H_write,
            V_new,
            n_act_streams,
            BA=BA,
            W=W,
            R_dim=R_dim,
            R_PAD=R_PAD,
            V=V,
            BV=BV,
            BT_SUB_W=bt_sub_w,
            P_W=P_W,
            SAVE_UNDO=need_grad,
            num_warps=4,
        )

        # Save compact post-fwd state in undo_dtype (frees FP32 S_compact immediately!)
        S_compact_saved = (
            S_compact.to(undo_dtype)
            if need_grad
            else torch.empty(0, device=device, dtype=undo_dtype)
        )
        del S_compact

        # 5. Stage B Forward (Slot-Centric Register-Resident Tensor-Core Readout)
        r_key_flat = torch.where(
            stream_id.unsqueeze(-1) >= 0,
            stream_id.to(torch.int64).unsqueeze(-1) * N_slots + idx_r.to(torch.int64),
            torch.full_like(idx_r, -1, dtype=torch.int64),
        ).reshape(-1)
        r_pos = torch.searchsorted(unique_w_keys, r_key_flat.clamp_min(0))
        live_r_mask = (
            (r_key_flat >= 0)
            & (r_pos < n_act_pages)
            & (unique_w_keys.index_select(0, r_pos.clamp_max(n_act_pages - 1)) == r_key_flat)
        )
        live_r_flat = torch.nonzero(live_r_mask, as_tuple=False).squeeze(-1)
        n_live_r = int(live_r_flat.numel())

        if n_live_r == 0:
            ctx.zero_live_reads = True
            ctx.meta_empty = (
                B,
                G,
                T,
                R_dim,
                W,
                R_mat,
                V,
                k_loc.dtype,
                q_loc.dtype,
                gamma_w.dtype,
                gamma_r.dtype,
                dtype,
                orig_beta_dtype,
            )
            return torch.zeros((B, G, T, V), device=device, dtype=dtype)

        ctx.zero_live_reads = False
        live_r_page = r_pos.index_select(0, live_r_flat).to(torch.int32)
        r_perm = torch.argsort(live_r_page, stable=True)
        r_sorted_flat = live_r_flat.index_select(0, r_perm)
        r_sorted_tok = r_sorted_flat // R_mat
        r_sorted_t = (r_sorted_tok % T).to(torch.int32)
        r_counts = torch.bincount(live_r_page, minlength=n_act_pages).to(torch.int32)
        r_offsets = F.pad(torch.cumsum(r_counts, dim=0, dtype=torch.int32), (1, 0))

        w_perm = torch.argsort(page_w_flat, stable=True)
        w_sorted_a = (w_perm // W).to(torch.int32)
        tw_sorted = act_t.index_select(0, w_sorted_a).contiguous()
        w_counts = torch.bincount(page_w_flat, minlength=n_act_pages).to(torch.int32)
        w_offsets = F.pad(torch.cumsum(w_counts, dim=0, dtype=torch.int32), (1, 0))

        live_pages = torch.nonzero(r_counts > 0, as_tuple=False).squeeze(-1).to(torch.int32)
        n_live_buckets = int(live_pages.numel())

        kw_act_flat = (gw_act.float().unsqueeze(-1) * k_act.float().unsqueeze(1)).reshape(
            n_act * W, R_dim
        )
        kw_sorted = kw_act_flat.index_select(0, w_perm).contiguous()
        vnew_sorted = V_new.index_select(0, w_sorted_a).contiguous()
        qr_sorted = (
            gamma_r.reshape(-1).index_select(0, r_sorted_flat).float().unsqueeze(-1)
            * q_loc.reshape(BGT, R_dim).index_select(0, r_sorted_tok).float()
        ).contiguous()

        BQ, BK = 16, 16
        y_sorted = torch.empty((n_live_r, V), device=device, dtype=torch.float32)
        _stage_b_fwd_kernel[(n_live_buckets,)](
            live_pages,
            w_offsets,
            w_counts,
            r_offsets,
            r_counts,
            tw_sorted,
            r_sorted_t,
            kw_sorted,
            vnew_sorted,
            qr_sorted,
            y_sorted,
            n_live_buckets,
            R_dim=R_dim,
            V=V,
            BQ=BQ,
            BK=BK,
            R_DOT_PAD=R_DOT_PAD,
            V_PAD=V_PAD,
            num_warps=4,
        )

        out_flat = torch.zeros((BGT, V), device=device, dtype=torch.float32)
        out_flat.index_add_(0, r_sorted_tok, y_sorted)
        out = out_flat.to(dtype).view(B, G, T, V).contiguous()

        if need_grad:
            ctx.save_for_backward(
                act_flat_pos,
                s_chunk_start,
                s_nchunks,
                chunk_act_idx,
                A_act,
                first_hit,
                undo_idx,
                page_w_act,
                gw_act,
                k_act,
                v_act,
                beta_act,
                S_compact_saved,
                S_undo,
                H_write,
                V_new,
                live_pages,
                w_offsets,
                w_counts,
                r_offsets,
                r_counts,
                w_perm,
                r_sorted_flat,
                r_sorted_tok,
                r_sorted_t,
                tw_sorted,
                kw_sorted,
                vnew_sorted,
                qr_sorted,
                q_loc,
                gamma_r,
            )
            ctx.meta = (
                B,
                G,
                T,
                R_dim,
                W,
                R_mat,
                V,
                BA,
                n_act,
                n_act_pages,
                n_act_streams,
                n_act_chunks,
                n_live_r,
                n_live_buckets,
                R_PAD,
                R_DOT_PAD,
                V_PAD,
                BV,
                NV,
                bt_sub_w,
                P_W,
                BQ,
                BK,
                k_loc.dtype,
                q_loc.dtype,
                gamma_w.dtype,
                gamma_r.dtype,
                dtype,
                orig_beta_dtype,
            )
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        if ctx.empty_case or ctx.zero_live_reads:
            B, G, T, R_dim, W, R_mat, V, kd, qd, gwd, grd, vd, bd = ctx.meta_empty
            dev = dout.device
            return (
                torch.zeros((B, G, T, R_dim), device=dev, dtype=kd),
                torch.zeros((B, G, T, R_dim), device=dev, dtype=qd),
                None,
                torch.zeros((B, G, T, W), device=dev, dtype=gwd),
                None,
                torch.zeros((B, G, T, R_mat), device=dev, dtype=grd),
                torch.zeros((B, G, T, V), device=dev, dtype=vd),
                torch.zeros((B, G, T), device=dev, dtype=bd),
                None,
                None,
                None,
                None,
            )

        (
            act_flat_pos,
            s_chunk_start,
            s_nchunks,
            chunk_act_idx,
            A_act,
            first_hit,
            undo_idx,
            page_w_act,
            gw_act,
            k_act,
            v_act,
            beta_act,
            S_compact_saved,
            S_undo,
            H_write,
            V_new,
            live_pages,
            w_offsets,
            w_counts,
            r_offsets,
            r_counts,
            w_perm,
            r_sorted_flat,
            r_sorted_tok,
            r_sorted_t,
            tw_sorted,
            kw_sorted,
            vnew_sorted,
            qr_sorted,
            q_loc,
            gamma_r,
        ) = ctx.saved_tensors
        (
            B,
            G,
            T,
            R_dim,
            W,
            R_mat,
            V,
            BA,
            n_act,
            n_act_pages,
            n_act_streams,
            n_act_chunks,
            n_live_r,
            n_live_buckets,
            R_PAD,
            R_DOT_PAD,
            V_PAD,
            BV,
            NV,
            bt_sub_w,
            P_W,
            BQ,
            BK,
            k_dtype,
            q_dtype,
            gw_dtype,
            gr_dtype,
            v_dtype,
            beta_dtype,
        ) = ctx.meta

        device = dout.device
        BGT = B * G * T

        # 1. Stage B Backward (Slot-Centric Register-Resident Tensor Cores, 0 atomics!)
        dy_sorted = dout.reshape(BGT, V).index_select(0, r_sorted_tok).float().contiguous()
        dvnew_sorted = torch.zeros((n_act * W, V), device=device, dtype=torch.float32)
        dkw_b_sorted = torch.zeros((n_act * W, R_dim), device=device, dtype=torch.float32)
        dqr_sorted = torch.empty((n_live_r, R_dim), device=device, dtype=torch.float32)

        _stage_b_bwd_kernel[(n_live_buckets,)](
            live_pages,
            w_offsets,
            w_counts,
            r_offsets,
            r_counts,
            tw_sorted,
            r_sorted_t,
            kw_sorted,
            vnew_sorted,
            qr_sorted,
            dy_sorted,
            dvnew_sorted,
            dkw_b_sorted,
            dqr_sorted,
            n_live_buckets,
            R_dim=R_dim,
            V=V,
            BQ=BQ,
            BK=BK,
            R_DOT_PAD=R_DOT_PAD,
            V_PAD=V_PAD,
            num_warps=4,
        )

        # Unsort Stage B -> (dv_new, dkw_b, dq_loc, dgamma_r)
        dvnew_slot = torch.empty_like(dvnew_sorted)
        dvnew_slot.index_copy_(0, w_perm, dvnew_sorted)
        dv_new_in = dvnew_slot.view(n_act, W, V).sum(dim=1).contiguous()

        dkw_b_slot = torch.empty_like(dkw_b_sorted)
        dkw_b_slot.index_copy_(0, w_perm, dkw_b_sorted)
        d_kw_b = dkw_b_slot.view(n_act, W, R_dim).contiguous()

        r_q_live = q_loc.reshape(BGT, R_dim).index_select(0, r_sorted_tok).float()
        r_gam_live = gamma_r.reshape(-1).index_select(0, r_sorted_flat).float()
        dgam_live = (dqr_sorted * r_q_live).sum(dim=-1)
        dgamma_r_flat = torch.zeros((BGT * R_mat,), device=device, dtype=torch.float32)
        dgamma_r_flat.index_copy_(0, r_sorted_flat, dgam_live)
        dgamma_r = dgamma_r_flat.view(B, G, T, R_mat).to(gr_dtype).contiguous()

        dq_flat = torch.zeros((BGT, R_dim), device=device, dtype=torch.float32)
        dq_flat.index_add_(0, r_sorted_tok, dqr_sorted * r_gam_live.unsqueeze(-1))
        dq_loc = dq_flat.view(B, G, T, R_dim).to(q_dtype).contiguous()

        # 2. Stage A Backward (Document-Parallel Dense-Active-Only WY)
        S_compact = S_compact_saved.float().contiguous()
        dS_compact = torch.zeros_like(S_compact)
        dV_act = torch.empty((n_act, V), device=device, dtype=torch.float32)
        d_beta_act = torch.zeros((n_act,), device=device, dtype=torch.float32)
        dA_act = torch.zeros((n_act_chunks, BA, BA), device=device, dtype=torch.float32)
        d_kw_a = torch.zeros((n_act, W, R_dim), device=device, dtype=torch.float32)

        _stage_a_wy_bwd_kernel[(NV, n_act_streams)](
            s_chunk_start,
            s_nchunks,
            chunk_act_idx,
            A_act,
            first_hit,
            undo_idx,
            page_w_act,
            gw_act,
            k_act,
            v_act,
            beta_act,
            S_compact,
            S_undo,
            H_write,
            V_new,
            dv_new_in,
            dS_compact,
            dV_act,
            d_beta_act,
            dA_act,
            d_kw_a,
            n_act_streams,
            BA=BA,
            W=W,
            R_dim=R_dim,
            R_PAD=R_PAD,
            V=V,
            BV=BV,
            BT_SUB_W=bt_sub_w,
            P_W=P_W,
            num_warps=4,
        )

        # Merge Stage A + Stage B kw gradients and backprop intra-chunk L_act
        d_kw_tot = (d_kw_a + d_kw_b).contiguous()
        dk_act = torch.empty((n_act, R_dim), device=device, dtype=torch.float32)
        dgw_act = torch.empty((n_act, W), device=device, dtype=torch.float32)

        _stage_a_intra_bwd_kernel[(n_act_chunks,)](
            chunk_act_idx,
            A_act,
            dA_act,
            page_w_act,
            gw_act,
            k_act,
            beta_act,
            d_kw_tot,
            dk_act,
            dgw_act,
            d_beta_act,
            n_act_chunks,
            W,
            BA=BA,
            R_dim=R_dim,
            R_DOT_PAD=R_DOT_PAD,
            num_warps=4,
        )

        # Scatter active write gradients back to full [B, G, T, ...] (0 on skipped tokens)
        dk_flat = torch.zeros((BGT, R_dim), device=device, dtype=torch.float32)
        dk_flat.index_copy_(0, act_flat_pos, dk_act)
        dk_loc = dk_flat.view(B, G, T, R_dim).to(k_dtype).contiguous()

        dgw_flat = torch.zeros((BGT, W), device=device, dtype=torch.float32)
        dgw_flat.index_copy_(0, act_flat_pos, dgw_act)
        dgamma_w = dgw_flat.view(B, G, T, W).to(gw_dtype).contiguous()

        dv_flat = torch.zeros((BGT, V), device=device, dtype=torch.float32)
        dv_flat.index_copy_(0, act_flat_pos, dV_act)
        dV = dv_flat.view(B, G, T, V).to(v_dtype).contiguous()

        db_flat = torch.zeros((BGT,), device=device, dtype=torch.float32)
        db_flat.index_copy_(0, act_flat_pos, d_beta_act)
        dbeta = db_flat.view(B, G, T).to(beta_dtype).contiguous()

        return dk_loc, dq_loc, None, dgamma_w, None, dgamma_r, dV, dbeta, None, None, None, None


@torch.compiler.disable
def chunk_micro_matrix_sdm_ultrafast(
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
    """Tier-3A+3B Document-parallel active WY + Slot-Centric Readout."""
    if (
        (not v.is_cuda)
        or log_alpha is not None
        or initial_state is not None
        or max(idx_w.shape[-1], idx_r.shape[-1]) > 8
    ):
        return chunk_micro_matrix_sdm(
            k_loc=k_loc,
            q_loc=q_loc,
            idx_w=idx_w,
            gamma_w=gamma_w,
            idx_r=idx_r,
            gamma_r=gamma_r,
            v=v,
            beta=beta,
            N_slots=N_slots,
            log_alpha=log_alpha,
            initial_state=initial_state,
            doc_ids=doc_ids,
            chunk_size=chunk_size,
            undo_dtype=undo_dtype,
        )
    if undo_dtype is None:
        undo_dtype = torch.float32 if v.dtype == torch.float32 else torch.bfloat16
    return _ChunkMicroMatrixSDMUltFastFunction.apply(
        k_loc,
        q_loc,
        idx_w,
        gamma_w,
        idx_r,
        gamma_r,
        v,
        beta,
        doc_ids,
        N_slots,
        chunk_size,
        undo_dtype,
    )


# ============================================================================
# 5. Pure-CPU Mathematical Reference Mirror & Exact Autograd Parity Verifier
# ============================================================================


def _sequential_sdm_ref_cpu(
    k_loc: torch.Tensor,
    q_loc: torch.Tensor,
    idx_w: torch.Tensor,
    gamma_w: torch.Tensor,
    idx_r: torch.Tensor,
    gamma_r: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    N_slots: int,
    doc_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Ground-truth brute-force token-by-token sequential micro-matrix recurrence on CPU."""
    B, G, T, R_dim = k_loc.shape
    W = idx_w.shape[-1]
    R_mat = idx_r.shape[-1]
    V = v.shape[-1]
    outs = []
    for b in range(B):
        outs_g = []
        for g in range(G):
            S = {s: torch.zeros((R_dim, V), dtype=torch.float32) for s in range(N_slots)}
            prev_doc = None
            yt_list = []
            for t in range(T):
                d = int(doc_ids[b, t].item()) if doc_ids is not None else 0
                if d < 0:
                    yt_list.append(torch.zeros((V,), dtype=torch.float32))
                    prev_doc = d
                    continue
                if prev_doc is not None and d != prev_doc:
                    S = {s: torch.zeros((R_dim, V), dtype=torch.float32) for s in range(N_slots)}
                prev_doc = d

                bt = beta[b, g, t].float()
                if bt.item() > 0.0:
                    hw = torch.zeros((V,), dtype=torch.float32)
                    for m in range(W):
                        s_id = int(idx_w[b, g, t, m].item())
                        kw = gamma_w[b, g, t, m].float() * k_loc[b, g, t].float()
                        hw = hw + kw @ S[s_id]
                    vnew = bt * (v[b, g, t].float() - hw)
                    for m in range(W):
                        s_id = int(idx_w[b, g, t, m].item())
                        kw = gamma_w[b, g, t, m].float() * k_loc[b, g, t].float()
                        S[s_id] = S[s_id] + kw[:, None] * vnew[None, :]

                yr = torch.zeros((V,), dtype=torch.float32)
                for n in range(R_mat):
                    s_id = int(idx_r[b, g, t, n].item())
                    qr = gamma_r[b, g, t, n].float() * q_loc[b, g, t].float()
                    yr = yr + qr @ S[s_id]
                yt_list.append(yr)
            outs_g.append(torch.stack(yt_list, dim=0))
        outs.append(torch.stack(outs_g, dim=0))
    return torch.stack(outs, dim=0)


def _ultrafast_cpu_mirror(
    k_loc: torch.Tensor,
    q_loc: torch.Tensor,
    idx_w: torch.Tensor,
    gamma_w: torch.Tensor,
    idx_r: torch.Tensor,
    gamma_r: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    N_slots: int,
    doc_ids: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    BQ: int = 16,
    BK: int = 16,
) -> torch.Tensor:
    """Pure-CPU differentiable mirror of Tier-3A (Stage A) + Tier-3B (Stage B) exact equations.

    Mirrors every single indexing array (`stream_id`, `act_flat_pos`, `unique_w_keys`, `page_w_act`,
    `chunk_act_idx`, Stage A `BA`-chunk `A_act` WY, Stage B `searchsorted` live-read filter,
    and Stage B block-16 `wb_done` register-resident scan) + explicit manual backward check!
    """
    B, G, T, R_dim = k_loc.shape
    W = idx_w.shape[-1]
    R_mat = idx_r.shape[-1]
    V = v.shape[-1]
    BA = chunk_size
    BGT = B * G * T

    stream_id = _build_stream_ids(doc_ids, B, G, T, k_loc.device)
    act_mask_flat = ((stream_id >= 0) & (beta.float() > 0.0)).reshape(-1)
    act_flat_pos = torch.nonzero(act_mask_flat, as_tuple=False).squeeze(-1)
    n_act = int(act_flat_pos.numel())
    if n_act == 0:
        return torch.zeros((B, G, T, V), dtype=torch.float32)

    act_stream = stream_id.reshape(BGT).index_select(0, act_flat_pos)
    act_t = (act_flat_pos % T).to(torch.int32)
    k_act = k_loc.reshape(BGT, R_dim).index_select(0, act_flat_pos).float()
    iw_act = idx_w.reshape(BGT, W).index_select(0, act_flat_pos).to(torch.int32)
    gw_act = gamma_w.reshape(BGT, W).index_select(0, act_flat_pos).float()
    v_act = v.reshape(BGT, V).index_select(0, act_flat_pos).float()
    beta_act = beta.reshape(BGT).index_select(0, act_flat_pos).float()

    w_key_flat = (act_stream.to(torch.int64)[:, None] * N_slots + iw_act.to(torch.int64)).reshape(
        -1
    )
    unique_w_keys, inv_page = torch.unique(w_key_flat, sorted=True, return_inverse=True)
    n_act_pages = int(unique_w_keys.numel())
    page_w_flat = inv_page.to(torch.int32)
    page_w_act = page_w_flat.view(n_act, W)

    _, s_counts = torch.unique_consecutive(act_stream, return_counts=True)
    s_act_start = F.pad(torch.cumsum(s_counts, dim=0)[:-1], (1, 0))

    # Stage A: per-stream BA=64 dense active-write WY -> V_new [n_act, V]
    S_compact = [torch.zeros((R_dim, V), dtype=torch.float32) for _ in range(n_act_pages)]
    vnew_chunks_map = {}
    for i_s in range(len(s_counts)):
        a0 = int(s_act_start[i_s].item())
        cnt = int(s_counts[i_s].item())
        for lc in range((cnt + BA - 1) // BA):
            st = a0 + lc * BA
            ed = min(a0 + cnt, st + BA)
            ln = ed - st
            k_c = k_act[st:ed]
            gw_c = gw_act[st:ed]
            pw_c = page_w_act[st:ed]
            v_c = v_act[st:ed]
            b_c = beta_act[st:ed]

            k_dot = k_c @ k_c.T
            O_kk = torch.zeros((ln, ln), dtype=torch.float32)
            idx_i = torch.arange(ln)
            strict_lower = idx_i[:, None] > idx_i[None, :]
            for m in range(W):
                for n in range(W):
                    match = (pw_c[:, m : m + 1] == pw_c[:, n : n + 1].T) & strict_lower
                    O_kk = O_kk + torch.where(
                        match, gw_c[:, m : m + 1] * gw_c[:, n : n + 1].T, torch.zeros_like(O_kk)
                    )
            L_c = torch.where(strict_lower, O_kk * k_dot * b_c[:, None], torch.zeros_like(O_kk))
            A_c = torch.linalg.solve_triangular(torch.eye(ln) + L_c, torch.eye(ln), upper=False)

            hw_rows = []
            for j in range(ln):
                acc = torch.zeros((V,), dtype=torch.float32)
                for m in range(W):
                    p = int(pw_c[j, m].item())
                    acc = acc + (gw_c[j, m] * k_c[j]) @ S_compact[p]
                hw_rows.append(acc)
            hw_c = torch.stack(hw_rows, dim=0)
            vnew_c = A_c @ (b_c[:, None] * (v_c - hw_c))
            for j in range(ln):
                vnew_chunks_map[st + j] = vnew_c[j]
                for m in range(W):
                    p = int(pw_c[j, m].item())
                    S_compact[p] = (
                        S_compact[p] + (gw_c[j, m] * k_c[j])[:, None] * vnew_c[j][None, :]
                    )

    V_new = torch.stack([vnew_chunks_map[a] for a in range(n_act)], dim=0)

    # Stage B: exact live-read filter + block-16 wb_done register-scan mirror
    r_key_flat = torch.where(
        stream_id.unsqueeze(-1) >= 0,
        stream_id.to(torch.int64).unsqueeze(-1) * N_slots + idx_r.to(torch.int64),
        torch.full_like(idx_r, -1, dtype=torch.int64),
    ).reshape(-1)
    r_pos = torch.searchsorted(unique_w_keys, r_key_flat.clamp_min(0))
    live_r_mask = (
        (r_key_flat >= 0)
        & (r_pos < n_act_pages)
        & (unique_w_keys.index_select(0, r_pos.clamp_max(n_act_pages - 1)) == r_key_flat)
    )
    live_r_flat = torch.nonzero(live_r_mask, as_tuple=False).squeeze(-1)
    if live_r_flat.numel() == 0:
        return torch.zeros((B, G, T, V), dtype=torch.float32)

    live_r_page = r_pos.index_select(0, live_r_flat).to(torch.int32)
    r_perm = torch.argsort(live_r_page, stable=True)
    r_sorted_flat = live_r_flat.index_select(0, r_perm)
    r_sorted_tok = r_sorted_flat // R_mat
    r_sorted_t = (r_sorted_tok % T).to(torch.int32)
    r_counts = torch.bincount(live_r_page, minlength=n_act_pages).to(torch.int32)
    r_offsets = F.pad(torch.cumsum(r_counts, dim=0, dtype=torch.int32), (1, 0))

    w_perm = torch.argsort(page_w_flat, stable=True)
    w_sorted_a = (w_perm // W).to(torch.int64)
    tw_sorted = act_t.index_select(0, w_sorted_a)
    w_counts = torch.bincount(page_w_flat, minlength=n_act_pages).to(torch.int32)
    w_offsets = F.pad(torch.cumsum(w_counts, dim=0, dtype=torch.int32), (1, 0))

    kw_sorted = (
        (gw_act.unsqueeze(-1) * k_act.unsqueeze(1))
        .reshape(n_act * W, R_dim)
        .index_select(0, w_perm)
    )
    vnew_sorted = V_new.index_select(0, w_sorted_a)
    qr_sorted = (
        gamma_r.reshape(-1).index_select(0, r_sorted_flat).float().unsqueeze(-1)
        * q_loc.reshape(BGT, R_dim).index_select(0, r_sorted_tok).float()
    )

    y_parts = []
    tok_parts = []
    live_pages = torch.nonzero(r_counts > 0, as_tuple=False).squeeze(-1)
    for p_t in live_pages:
        p = int(p_t.item())
        w0, K_u = int(w_offsets[p].item()), int(w_counts[p].item())
        r0, Q_u = int(r_offsets[p].item()), int(r_counts[p].item())
        S_reg = torch.zeros((R_dim, V), dtype=torch.float32)
        wb_done = 0
        q0 = 0
        while q0 < Q_u:
            q1 = min(q0 + BQ, Q_u)
            t_q_min = int(r_sorted_t[r0 + q0].item())
            t_q_max = int(r_sorted_t[r0 + q1 - 1].item())
            while wb_done < K_u:
                w1 = min(wb_done + BK, K_u)
                if int(tw_sorted[w0 + w1 - 1].item()) < t_q_min:
                    S_reg = (
                        S_reg
                        + kw_sorted[w0 + wb_done : w0 + w1].T @ vnew_sorted[w0 + wb_done : w0 + w1]
                    )
                    wb_done += BK
                else:
                    break
            qr_b = qr_sorted[r0 + q0 : r0 + q1]
            tr_b = r_sorted_t[r0 + q0 : r0 + q1]
            y_b = qr_b @ S_reg
            wb = wb_done
            while wb < K_u:
                if int(tw_sorted[w0 + wb].item()) > t_q_max:
                    break
                w1 = min(wb + BK, K_u)
                tw_b = tw_sorted[w0 + wb : w0 + w1]
                kw_b = kw_sorted[w0 + wb : w0 + w1]
                vn_b = vnew_sorted[w0 + wb : w0 + w1]
                sc = torch.where(
                    tr_b[:, None] >= tw_b[None, :], qr_b @ kw_b.T, torch.zeros((q1 - q0, w1 - wb))
                )
                y_b = y_b + sc @ vn_b
                wb += BK
            y_parts.append(y_b)
            tok_parts.append(r_sorted_tok[r0 + q0 : r0 + q1])
            q0 += BQ

    y_all = torch.cat(y_parts, dim=0)
    tok_all = torch.cat(tok_parts, dim=0)
    out_flat = torch.zeros((BGT, V), dtype=torch.float32)
    out_flat.index_add_(0, tok_all, y_all)
    return out_flat.view(B, G, T, V)


def _m0_grouped_cpu_mirror(
    M0: torch.Tensor, q_loc: torch.Tensor, idx_r: torch.Tensor, gamma_r: torch.Tensor
) -> torch.Tensor:
    """Pure-CPU exact mirror of Tier-2 Slot-Sorted Grouped GEMM forward & backward."""
    G, N_slots, R_dim, V = M0.shape
    B, _, T, R_mat = idx_r.shape
    P_total = G * B * T * R_mat
    q_g = q_loc.permute(1, 0, 2, 3).reshape(G * B * T, R_dim).float()
    gam_flat = gamma_r.permute(1, 0, 2, 3).reshape(P_total).float()
    idx_g = idx_r.permute(1, 0, 2, 3).reshape(G, B * T * R_mat)
    gs_key = (torch.arange(G).view(G, 1) * N_slots + idx_g).reshape(P_total)
    perm = torch.argsort(gs_key)
    gs_sorted = gs_key.index_select(0, perm)
    counts = torch.bincount(gs_sorted, minlength=G * N_slots)
    offsets = F.pad(torch.cumsum(counts, dim=0), (1, 0))
    M0_flat = M0.reshape(G * N_slots, R_dim, V).float()

    y_chunks = []
    for gs in torch.nonzero(counts > 0, as_tuple=False).squeeze(-1):
        s = int(gs.item())
        st, ed = int(offsets[s].item()), int(offsets[s + 1].item())
        p_idx = perm[st:ed]
        tok_idx = p_idx // R_mat
        q_scaled = q_g.index_select(0, tok_idx) * gam_flat.index_select(0, p_idx)[:, None]
        y_chunks.append(q_scaled @ M0_flat[s])
    y_sorted = torch.cat(y_chunks, dim=0)
    y_unsorted = torch.zeros((P_total, V), dtype=torch.float32)
    y_unsorted.index_copy_(0, perm, y_sorted)
    return y_unsorted.view(G, B, T, R_mat, V).sum(dim=3).permute(1, 0, 2, 3).contiguous()


def verify_ultrafast_math_cpu() -> dict:
    """Run strict CPU forward + backward mathematical parity tests (0 GPU allocation)."""
    report = {}

    # 1. Tier-2 M0 Grouped-GEMM Parity Test (fwd + dM0 + dq_loc + dgamma_r)
    torch.manual_seed(7)
    B, G, T, N_slots, R_dim, V, R_mat = 2, 3, 45, 16, 16, 32, 4
    M0_ref = (torch.randn(G, N_slots, R_dim, V) * 0.2).requires_grad_(True)
    q_ref = F.normalize(torch.randn(B, G, T, R_dim), dim=-1).detach().requires_grad_(True)
    gr_ref = F.normalize(torch.rand(B, G, T, R_mat) + 0.1, dim=-1).detach().requires_grad_(True)
    ir = torch.randint(0, N_slots, (B, G, T, R_mat), dtype=torch.int32)
    for n in range(1, R_mat):
        ir[..., n] = (ir[..., 0] + n * 3) % N_slots
    dO_m0 = torch.randn(B, G, T, V) * 0.2

    M0_u, q_u, gr_u = [t.detach().clone().requires_grad_(True) for t in (M0_ref, q_ref, gr_ref)]
    # Reference M0 read
    y_ref_m0 = torch.zeros(B, G, T, V)
    for n in range(R_mat):
        slots = ir[..., n].long()
        # gather [B, G, T, R_dim, V]
        gathered = torch.stack([M0_ref[g, slots[:, g]] for g in range(G)], dim=1)
        y_ref_m0 = y_ref_m0 + gr_ref[..., n : n + 1] * torch.einsum(
            "bgtr,bgtrv->bgtv", q_ref, gathered
        )
    (y_ref_m0 * dO_m0).sum().backward()

    y_u_m0 = _m0_grouped_cpu_mirror(M0_u, q_u, ir, gr_u)
    (y_u_m0 * dO_m0).sum().backward()

    m0_errs = {
        "out": float((y_ref_m0 - y_u_m0).detach().abs().max()),
        "dM0": float((M0_ref.grad - M0_u.grad).abs().max()),
        "dq_loc": float((q_ref.grad - q_u.grad).abs().max()),
        "dgamma_r": float((gr_ref.grad - gr_u.grad).abs().max()),
    }
    report["tier2_m0_cpu"] = m0_errs
    for k, err in m0_errs.items():
        assert err < 1e-5, f"Tier-2 M0 CPU mismatch on {k}: {err}"

    # 2. Tier-3A+3B Case A: Multi-doc + tail pad + 80% skip + non-multiple-of-64 T=190
    # 3. Tier-3A+3B Case B: Hot-slot stress test (N_slots=4, T=260 -> K_u > 35, Q_u > 70, multi-block wb_done/qb_done + multi-chunk Stage A!)
    for case_name, B_c, G_c, T_c, N_c, keep_bias in (
        ("multidoc_skip80_T190", 2, 2, 190, 24, -0.85),
        ("hotslot_multiblock_T260", 2, 2, 260, 4, -0.35),
    ):
        torch.manual_seed(101 if "multidoc" in case_name else 202)
        R_d, V_d, W_d, Rm_d = 16, 32, 4, 4
        k0 = F.normalize(torch.randn(B_c, G_c, T_c, R_d), dim=-1).detach().requires_grad_(True)
        q0 = F.normalize(torch.randn(B_c, G_c, T_c, R_d), dim=-1).detach().requires_grad_(True)
        gw0 = (
            F.normalize(torch.rand(B_c, G_c, T_c, W_d) + 0.1, dim=-1).detach().requires_grad_(True)
        )
        gr0 = (
            F.normalize(torch.rand(B_c, G_c, T_c, Rm_d) + 0.1, dim=-1).detach().requires_grad_(True)
        )
        v0 = (torch.randn(B_c, G_c, T_c, V_d) * 0.25).detach().requires_grad_(True)
        gate0 = F.relu(2.0 * torch.sigmoid((torch.randn(B_c, G_c, T_c) + keep_bias) / 0.25) - 1.0)
        b0 = (1.1 * gate0).detach().requires_grad_(True)
        iw = torch.randint(0, N_c, (B_c, G_c, T_c, W_d), dtype=torch.int32)
        ir = torch.randint(0, N_c, (B_c, G_c, T_c, Rm_d), dtype=torch.int32)
        for m in range(1, W_d):
            iw[..., m] = (iw[..., 0] + m) % N_c
        for n in range(1, Rm_d):
            ir[..., n] = (ir[..., 0] + n) % N_c
        doc_ids = torch.zeros((B_c, T_c), dtype=torch.long)
        doc_ids[:, 65:130] = 1
        doc_ids[:, 130 : T_c - 12] = 2
        doc_ids[:, T_c - 12 :] = -1
        dO = torch.randn(B_c, G_c, T_c, V_d) * 0.15

        k1, q1, gw1, gr1, v1, b1 = [
            t.detach().clone().requires_grad_(True) for t in (k0, q0, gw0, gr0, v0, b0)
        ]
        y_ref = _sequential_sdm_ref_cpu(
            k0, q0, iw, gw0, ir, gr0, v0, b0, N_slots=N_c, doc_ids=doc_ids
        )
        (y_ref * dO).sum().backward()

        y_uf = _ultrafast_cpu_mirror(
            k1,
            q1,
            iw,
            gw1,
            ir,
            gr1,
            v1,
            b1,
            N_slots=N_c,
            doc_ids=doc_ids,
            chunk_size=32,
            BQ=16,
            BK=16,
        )
        (y_uf * dO).sum().backward()

        act_m = ((doc_ids >= 0).unsqueeze(1) & (b0.detach() > 0)).float()
        errs = {
            "out": float((y_ref - y_uf).detach().abs().max()),
            "dk_loc": float((k0.grad - k1.grad).abs().max()),
            "dq_loc": float((q0.grad - q1.grad).abs().max()),
            "dgamma_w": float((gw0.grad - gw1.grad).abs().max()),
            "dgamma_r": float((gr0.grad - gr1.grad).abs().max()),
            "dV": float((v0.grad - v1.grad).abs().max()),
            "dbeta_active": float(((b0.grad - b1.grad) * act_m).abs().max()),
        }
        report[case_name] = errs
        for k, err in errs.items():
            assert err < 1e-5, f"Tier-3A+3B CPU mismatch on {case_name}.{k}: {err}"

    # 4. Also verify explicit Pass-2 reverse dS_reg (qb_done) gradient formula directly on hot-slot case!
    torch.manual_seed(303)
    K_u, Q_u, R_d, V_d = 43, 75, 16, 32
    tw = torch.sort(torch.randint(0, 200, (K_u,), dtype=torch.int32)).values
    tr = torch.sort(torch.randint(0, 200, (Q_u,), dtype=torch.int32)).values
    kw = torch.randn(K_u, R_d, requires_grad=True)
    vn = torch.randn(K_u, V_d, requires_grad=True)
    qr = torch.randn(Q_u, R_d, requires_grad=True)
    dy = torch.randn(Q_u, V_d)

    # Brute-force Stage B autograd reference
    m_c = tr[:, None] >= tw[None, :]
    y_b_ref = torch.where(m_c, qr @ kw.T, torch.zeros(Q_u, K_u)) @ vn
    (y_b_ref * dy).sum().backward()

    # Explicit manual Pass 1 (wb_done) + Pass 2 (qb_done) matching _stage_b_bwd_kernel line-for-line
    BQ, BK = 16, 16
    with torch.no_grad():
        dqr_m = torch.zeros_like(qr)
        S_reg = torch.zeros(R_d, V_d)
        wb_done = 0
        for q0 in range(0, Q_u, BQ):
            q1 = min(q0 + BQ, Q_u)
            t_q_min, t_q_max = int(tr[q0]), int(tr[q1 - 1])
            while wb_done < K_u:
                w1 = min(wb_done + BK, K_u)
                if int(tw[w1 - 1]) < t_q_min:
                    S_reg += kw[wb_done:w1].T @ vn[wb_done:w1]
                    wb_done += BK
                else:
                    break
            dqr_b = dy[q0:q1] @ S_reg.T
            wb = wb_done
            while wb < K_u:
                if int(tw[wb]) > t_q_max:
                    break
                w1 = min(wb + BK, K_u)
                mc = tr[q0:q1, None] >= tw[None, wb:w1]
                D_b = torch.where(mc, dy[q0:q1] @ vn[wb:w1].T, torch.zeros(q1 - q0, w1 - wb))
                dqr_b += D_b @ kw[wb:w1]
                wb += BK
            dqr_m[q0:q1] = dqr_b

        dv_m = torch.zeros_like(vn)
        dkw_m = torch.zeros_like(kw)
        dS_reg = torch.zeros(R_d, V_d)
        qb_done = ((Q_u + BQ - 1) // BQ) * BQ
        wb = ((K_u - 1) // BK) * BK
        while wb >= 0:
            w1 = min(wb + BK, K_u)
            tw_min, tw_max = int(tw[wb]), int(tw[w1 - 1])
            while qb_done > 0:
                qb_prev = qb_done - BQ
                if int(tr[qb_prev]) > tw_max:
                    q1 = min(qb_prev + BQ, Q_u)
                    dS_reg += qr[qb_prev:q1].T @ dy[qb_prev:q1]
                    qb_done = qb_prev
                else:
                    break
            dv_b = kw[wb:w1] @ dS_reg
            dkw_b = vn[wb:w1] @ dS_reg.T
            qb = qb_done - BQ
            while qb >= 0:
                q1 = min(qb + BQ, Q_u)
                if int(tr[q1 - 1]) < tw_min:
                    break
                mc = tr[qb:q1, None] >= tw[None, wb:w1]
                C_b = torch.where(mc, qr[qb:q1] @ kw[wb:w1].T, torch.zeros(q1 - qb, w1 - wb))
                D_b = torch.where(mc, dy[qb:q1] @ vn[wb:w1].T, torch.zeros(q1 - qb, w1 - wb))
                dv_b += C_b.T @ dy[qb:q1]
                dkw_b += D_b.T @ qr[qb:q1]
                qb -= BQ
            dv_m[wb:w1] = dv_b
            dkw_m[wb:w1] = dkw_b
            wb -= BK

    sb_bwd_errs = {
        "dqr": float((qr.grad - dqr_m).abs().max()),
        "dvnew": float((vn.grad - dv_m).abs().max()),
        "dkw": float((kw.grad - dkw_m).abs().max()),
    }
    report["stage_b_manual_bwd_hotslot"] = sb_bwd_errs
    for k, err in sb_bwd_errs.items():
        assert err < 1e-4, f"Stage B manual bwd mismatch on {k}: {err}"

    print("[ALL CPU PARITY TESTS PASSED]", report, flush=True)
    return report
