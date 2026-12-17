"""Active-write compaction and sparse undo for block-sparse WY."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from .sparse_wy import (
    _WORKSPACE_CACHE,
    _build_seg_ids,
    _solve_unit_lower_tril,
    chunk_micro_matrix_sdm,
)

# ============================================================================
# 1. Fast chunk-sparse WY kernels
# ============================================================================


@triton.jit
def _intra_chunk_prep_fast_kernel(
    idx_w_ptr,  # [BG, NT, BT, W] int32
    gamma_w_ptr,  # [BG, NT, BT, W]
    k_loc_ptr,  # [BG, NT, BT, R_dim]
    idx_r_ptr,  # [BG, NT, BT, R_mat] int32
    gamma_r_ptr,  # [BG, NT, BT, R_mat]
    q_loc_ptr,  # [BG, NT, BT, R_dim]
    beta_ptr,  # [BG, NT, BT] fp32
    seg_id_ptr,  # [BG, NT, BT] int32 (-1 for pad)
    L_out_ptr,  # [BG, NT, BT, BT] fp32
    Gqk_out_ptr,  # [BG, NT, BT, BT] fp32
    first_hit_ptr,  # [BG, NT, BT, W] int8 (1 ONLY on first ACTIVE write per slot/seg!)
    first_hit_r_ptr,  # [BG, NT, BT, R_mat] int8
    act_t_list_ptr,  # [BG, NT, BT] int8 (per-segment compacted active write token indices)
    seg_act_cnt_ptr,  # [BG, NT, BT] int32 (active write count K_seg stored at every t in seg)
    BG,
    NT,
    W_rt,
    R_rt,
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
    act_w = valid & (beta > 0.0)

    # Compact active write token indices contiguously at each segment's start offset (zero loops, zero overlap!)
    seg_start_t = tl.min(tl.where(same_seg, o_t[None, :], BT), axis=1)
    seg_total_act = tl.sum((same_seg & act_w[None, :]).to(tl.int32), axis=1)
    rank_in_seg = tl.sum(
        (same_seg & (o_t[None, :] < o_t[:, None]) & act_w[None, :]).to(tl.int32), axis=1
    )
    tl.store(seg_act_cnt_ptr + chunk_off * BT + o_t, tl.where(valid, seg_total_act, 0))
    tl.store(
        act_t_list_ptr + chunk_off * BT + seg_start_t + rank_in_seg, o_t.to(tl.int8), mask=act_w
    )

    # Active-only first_hit[t, m] (strictly 0 on skipped beta==0 tokens!)
    act_same_seg = same_seg & act_w[:, None] & act_w[None, :]
    for m in range(W_rt):
        iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
        has_earlier = tl.zeros([BT], dtype=tl.int32)
        for n in range(W_rt):
            iw_n = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n)
            match = (iw_m[:, None] == iw_n[None, :]) & act_same_seg
            earlier = match & (
                (o_t[None, :] < o_t[:, None]) | ((o_t[None, :] == o_t[:, None]) & (n < m))
            )
            has_earlier = has_earlier + tl.sum(earlier.to(tl.int32), axis=1)
        fh = tl.where(act_w & (has_earlier == 0), 1, 0).to(tl.int8)
        tl.store(first_hit_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m, fh)

    # Read first_hit_r[t, n]
    for n in range(R_rt):
        ir_n = tl.load(idx_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n)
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

    # Fast early-out if zero active writes in entire chunk
    any_act = tl.max(seg_total_act, axis=0)
    if any_act == 0:
        z_mat = tl.zeros([BT, BT], dtype=tl.float32)
        tl.store(Gqk_out_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :], z_mat)
        tl.store(L_out_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :], z_mat)
        return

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

    causal_act = causal_mask & act_w[None, :]
    strict_lower_act = strict_lower & act_w[:, None] & act_w[None, :]

    Gqk_mat = tl.zeros([BT, BT], dtype=tl.float32)
    for n in range(R_rt):
        ir_n = tl.load(idx_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n)
        gr_n = tl.load(gamma_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n).to(tl.float32)
        for m in range(W_rt):
            iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
            gw_m = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m).to(tl.float32)
            match_rk = (ir_n[:, None] == iw_m[None, :]) & causal_act
            Gqk_mat += tl.where(match_rk, gr_n[:, None] * gw_m[None, :], 0.0)
    tl.store(
        Gqk_out_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :], Gqk_mat * qk_dot
    )

    L_mat = tl.zeros([BT, BT], dtype=tl.float32)
    for m in range(W_rt):
        iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
        gw_m = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m).to(tl.float32)
        for n in range(W_rt):
            iw_n = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n)
            gw_n = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n).to(tl.float32)
            match_kk = (iw_m[:, None] == iw_n[None, :]) & strict_lower_act
            L_mat += tl.where(match_kk, gw_m[:, None] * gw_n[None, :], 0.0)
    L_mat = tl.where(strict_lower_act, L_mat * k_dot * beta[:, None], 0.0)
    tl.store(L_out_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :], L_mat)


@triton.jit
def _chunk_sparse_wy_fwd_fast_kernel(
    A_ptr,  # [BG, NT, BT, BT] fp32
    Gqk_ptr,  # [BG, NT, BT, BT] fp32
    idx_w_ptr,  # [BG, NT, BT, W] int32
    gamma_w_ptr,  # [BG, NT, BT, W]
    k_loc_ptr,  # [BG, NT, BT, R_dim]
    idx_r_ptr,  # [BG, NT, BT, R_mat] int32
    gamma_r_ptr,  # [BG, NT, BT, R_mat]
    q_loc_ptr,  # [BG, NT, BT, R_dim]
    first_hit_ptr,  # [BG, NT, BT, W] int8
    undo_idx_ptr,  # [BG, NT, BT, W] int32 (prefix-compacted index into S_undo)
    act_t_list_ptr,  # [BG, NT, BT] int8
    seg_act_cnt_ptr,  # [BG, NT, BT] int32
    v_ptr,  # [BG, NT, BT, V]
    beta_ptr,  # [BG, NT, BT] fp32
    seg_id_ptr,  # [BG, NT, BT] int32
    S_work_ptr,  # [BG, N_slots, R_dim, V] fp32
    slot_gen_ptr,  # [NV, BG, N_slots] int32
    S_undo_ptr,  # [N_undo, R_dim, V] undo_dtype
    undo_gen_ptr,  # [NV, N_undo] int32
    H_write_ptr,  # [BG, NT, BT, V] fp32
    V_new_ptr,  # [BG, NT, BT, V] fp32
    out_ptr,  # [BG, NT, BT, V]
    BG,
    G,
    NT,
    N_slots,
    N_undo,
    GEN_BASE,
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
    SAVE_UNDO: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_bg = tl.program_id(1)
    if i_bg >= BG:
        return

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
    gen_base_ptr = (i_v * BG + i_bg).to(tl.int64) * N_slots
    undo_gen_v_base = i_v.to(tl.int64) * N_undo

    for i_c in range(NT):
        chunk_off = (i_bg * NT + i_c).to(tl.int64)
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
                in_pad = (o_t >= t_cursor) & (o_t < t_end)
                z_blk = tl.zeros([BT, BV], dtype=tl.float32)
                tl.store(
                    out_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    z_blk.to(out_ptr.dtype.element_ty),
                    mask=in_pad[:, None] & m_v[None, :],
                )
            else:
                k_seg = tl.load(seg_act_cnt_ptr + chunk_off * BT + t_cursor)

                # --- Step F2: Vectorized [P_R, R_PAD, BV] H_read gather (short-circuits untouched zero pages!) ---
                t_base = t_cursor
                while t_base < t_end:
                    o_ts = t_base + o_ts_r
                    m_ts = o_ts < t_end
                    ts_idx = t_base + (o_pr // R_mat)
                    r_idx = o_pr % R_mat
                    m_pr = ts_idx < t_end
                    pr_off = (chunk_off * BT + ts_idx).to(tl.int64) * R_mat + r_idx

                    slots = tl.load(idx_r_ptr + pr_off, mask=m_pr, other=0).to(tl.int64)
                    g_cur = tl.load(slot_gen_ptr + gen_base_ptr + slots, mask=m_pr, other=-1)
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
                    ).to(tl.float32)

                    gr = tl.load(gamma_r_ptr + pr_off, mask=hit_live, other=0.0).to(tl.float32)
                    q_vec = tl.load(
                        q_loc_ptr
                        + (chunk_off * BT + ts_idx).to(tl.int64)[:, None] * R_dim
                        + o_r[None, :],
                        mask=hit_live[:, None] & m_r[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    qr = gr[:, None] * q_vec
                    hr_pr = tl.sum(live_tiles * qr[:, :, None], axis=1)
                    hr_sub = tl.sum(tl.reshape(hr_pr, [BT_SUB_R, R_mat, BV]), axis=1)
                    tl.store(
                        out_ptr + (chunk_off * BT + o_ts)[:, None] * V + o_v[None, :],
                        hr_sub.to(out_ptr.dtype.element_ty),
                        mask=m_ts[:, None] & m_v[None, :],
                    )
                    t_base += BT_SUB_R

                if k_seg > 0:
                    tl.debug_barrier()
                    # --- Step F1: Compacted Active-Write H_write gather & Compacted S_undo save ---
                    k_base = 0
                    while k_base < k_seg:
                        k_sub = k_base + o_ts_w
                        m_ts = k_sub < k_seg
                        ts_sub = tl.load(
                            act_t_list_ptr + chunk_off * BT + t_cursor + k_sub, mask=m_ts, other=0
                        ).to(tl.int32)

                        k_pw = k_base + (o_pw // W)
                        w_idx = o_pw % W
                        m_pw = k_pw < k_seg
                        ts_idx = tl.load(
                            act_t_list_ptr + chunk_off * BT + t_cursor + k_pw, mask=m_pw, other=0
                        ).to(tl.int32)
                        pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                        slots = tl.load(idx_w_ptr + pw_off, mask=m_pw, other=0).to(tl.int64)
                        fh = tl.load(first_hit_ptr + pw_off, mask=m_pw, other=0)
                        g_cur = tl.load(slot_gen_ptr + gen_base_ptr + slots, mask=m_pw, other=-1)

                        fh_mask = m_pw & (fh != 0)
                        hit_live = m_pw & (g_cur == cur_seg)
                        if SAVE_UNDO:
                            need_load = hit_live | (fh_mask & (g_cur >= GEN_BASE))
                        else:
                            need_load = hit_live

                        s_ptrs = (
                            S_work_ptr
                            + s_bg_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        raw_tiles = tl.load(
                            s_ptrs,
                            mask=need_load[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                            other=0.0,
                        ).to(tl.float32)

                        if SAVE_UNDO:
                            u_idx = tl.load(undo_idx_ptr + pw_off, mask=fh_mask, other=0).to(
                                tl.int64
                            )
                            save_tile_m = fh_mask & (g_cur >= GEN_BASE)
                            u_ptrs = (
                                S_undo_ptr
                                + u_idx[:, None, None] * (R_dim * V)
                                + o_r[None, :, None] * V
                                + o_v[None, None, :]
                            )
                            tl.store(
                                u_ptrs,
                                raw_tiles.to(S_undo_ptr.dtype.element_ty),
                                mask=save_tile_m[:, None, None]
                                & m_r[None, :, None]
                                & m_v[None, None, :],
                            )
                            tl.store(undo_gen_ptr + undo_gen_v_base + u_idx, g_cur, mask=fh_mask)

                        eff_tiles = tl.where(hit_live[:, None, None], raw_tiles, 0.0)
                        gw = tl.load(gamma_w_ptr + pw_off, mask=m_pw, other=0.0).to(tl.float32)
                        k_vec = tl.load(
                            k_loc_ptr
                            + (chunk_off * BT + ts_idx).to(tl.int64)[:, None] * R_dim
                            + o_r[None, :],
                            mask=m_pw[:, None] & m_r[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        kw = gw[:, None] * k_vec
                        hw_pw = tl.sum(eff_tiles * kw[:, :, None], axis=1)
                        hw_sub = tl.sum(tl.reshape(hw_pw, [BT_SUB_W, W, BV]), axis=1)
                        tl.store(
                            H_write_ptr
                            + (chunk_off * BT + ts_sub).to(tl.int64)[:, None] * V
                            + o_v[None, :],
                            hw_sub,
                            mask=m_ts[:, None] & m_v[None, :],
                        )
                        k_base += BT_SUB_W
                    tl.debug_barrier()

                    # --- Step F3: Exact WY V_new = A @ (beta * (V - H_write)) & O = H_read + Gqk @ V_new ---
                    in_run = (o_t >= t_cursor) & (o_t < t_end)
                    b_beta = tl.load(beta_ptr + chunk_off * BT + o_t, mask=in_run, other=0.0).to(
                        tl.float32
                    )
                    in_act = in_run & (b_beta > 0.0)
                    b_v = tl.load(
                        v_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                        mask=in_act[:, None] & m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    b_hw = tl.load(
                        H_write_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                        mask=in_act[:, None] & m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    b_hr = tl.load(
                        out_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                        mask=in_run[:, None] & m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    b_rhs = tl.where(in_act[:, None], b_beta[:, None] * (b_v - b_hw), 0.0)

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

                    # --- Step F4a: Zero ONLY brand-new active first-hit slots (skip already-live cur_seg slots!) ---
                    k_base = 0
                    while k_base < k_seg:
                        k_pw = k_base + (o_pw // W)
                        w_idx = o_pw % W
                        m_pw = k_pw < k_seg
                        ts_idx = tl.load(
                            act_t_list_ptr + chunk_off * BT + t_cursor + k_pw, mask=m_pw, other=0
                        ).to(tl.int32)
                        pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                        fh = tl.load(first_hit_ptr + pw_off, mask=m_pw, other=0)
                        fh_mask = m_pw & (fh != 0)
                        slots = tl.load(idx_w_ptr + pw_off, mask=fh_mask, other=0).to(tl.int64)
                        g_cur = tl.load(slot_gen_ptr + gen_base_ptr + slots, mask=fh_mask, other=-1)
                        need_zero = fh_mask & (g_cur != cur_seg)
                        s_ptrs = (
                            S_work_ptr
                            + s_bg_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        tl.store(
                            s_ptrs,
                            tl.zeros([P_W, R_PAD, BV], dtype=tl.float32),
                            mask=need_zero[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        )
                        tl.debug_barrier()
                        tl.store(
                            slot_gen_ptr + gen_base_ptr + slots,
                            tl.full([P_W], cur_seg, dtype=tl.int32),
                            mask=need_zero,
                        )
                        k_base += BT_SUB_W
                    tl.debug_barrier()

                    # --- Step F4b: Compacted Active-Only FP32 atomic_add into S_work ---
                    k_base = 0
                    while k_base < k_seg:
                        k_pw = k_base + (o_pw // W)
                        w_idx = o_pw % W
                        m_pw = k_pw < k_seg
                        ts_idx = tl.load(
                            act_t_list_ptr + chunk_off * BT + t_cursor + k_pw, mask=m_pw, other=0
                        ).to(tl.int32)
                        pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                        slots = tl.load(idx_w_ptr + pw_off, mask=m_pw, other=0).to(tl.int64)
                        gw = tl.load(gamma_w_ptr + pw_off, mask=m_pw, other=0.0).to(tl.float32)
                        k_vec = tl.load(
                            k_loc_ptr
                            + (chunk_off * BT + ts_idx).to(tl.int64)[:, None] * R_dim
                            + o_r[None, :],
                            mask=m_pw[:, None] & m_r[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        kw = gw[:, None] * k_vec
                        vnew = tl.load(
                            V_new_ptr
                            + (chunk_off * BT + ts_idx).to(tl.int64)[:, None] * V
                            + o_v[None, :],
                            mask=m_pw[:, None] & m_v[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        delta_tiles = kw[:, :, None] * vnew[:, None, :]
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
                            mask=m_pw[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        )
                        k_base += BT_SUB_W
                    tl.debug_barrier()

            t_cursor = t_end


@triton.jit
def _chunk_sparse_wy_bwd_fast_kernel(
    A_ptr,  # [BG, NT, BT, BT] fp32
    Gqk_ptr,  # [BG, NT, BT, BT] fp32
    idx_w_ptr,  # [BG, NT, BT, W] int32
    gamma_w_ptr,  # [BG, NT, BT, W]
    k_loc_ptr,  # [BG, NT, BT, R_dim]
    idx_r_ptr,  # [BG, NT, BT, R_mat] int32
    gamma_r_ptr,  # [BG, NT, BT, R_mat]
    q_loc_ptr,  # [BG, NT, BT, R_dim]
    first_hit_ptr,  # [BG, NT, BT, W] int8
    first_hit_r_ptr,  # [BG, NT, BT, R_mat] int8
    undo_idx_ptr,  # [BG, NT, BT, W] int32
    act_t_list_ptr,  # [BG, NT, BT] int8
    seg_act_cnt_ptr,  # [BG, NT, BT] int32
    v_ptr,  # [BG, NT, BT, V]
    beta_ptr,  # [BG, NT, BT] fp32
    seg_id_ptr,  # [BG, NT, BT] int32
    S_work_ptr,  # [BG, N_slots, R_dim, V] fp32
    slot_gen_ptr,  # [NV, BG, N_slots] int32
    S_undo_ptr,  # [N_undo, R_dim, V]
    undo_gen_ptr,  # [NV, N_undo] int32
    H_write_ptr,  # [BG, NT, BT, V] fp32
    V_new_ptr,  # [BG, NT, BT, V] fp32
    dO_ptr,  # [BG, NT, BT, V]
    dS_work_ptr,  # [BG, N_slots, R_dim, V] fp32
    dslot_gen_ptr,  # [NV, BG, N_slots] int32
    # Outputs
    dV_ptr,  # [BG, NT, BT, V]
    d_beta_ptr,  # [BG, NT, BT] fp32
    dA_ptr,  # [BG, NT, BT, BT] fp32
    dGqk_ptr,  # [BG, NT, BT, BT] fp32
    d_kw_ptr,  # [BG, NT, BT, W, R_dim] fp32 (merged d_kw_pre + d_kw_end!)
    d_qr_ptr,  # [BG, NT, BT, R_mat, R_dim] fp32
    BG,
    G,
    NT,
    N_slots,
    N_undo,
    GEN_BASE,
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
):
    i_v = tl.program_id(0)
    i_bg = tl.program_id(1)
    if i_bg >= BG:
        return

    o_r = tl.arange(0, R_PAD)
    m_r = o_r < R_dim
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_t = tl.arange(0, BT)
    o_pw = tl.arange(0, P_W)
    o_ts_w = tl.arange(0, BT_SUB_W)
    o_pr = tl.arange(0, P_R)

    s_bg_base = i_bg.to(tl.int64) * N_slots * R_dim * V
    gen_base_ptr = (i_v * BG + i_bg).to(tl.int64) * N_slots
    undo_gen_v_base = i_v.to(tl.int64) * N_undo

    for rev_c in range(NT):
        i_c = NT - 1 - rev_c
        chunk_off = (i_bg * NT + i_c).to(tl.int64)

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

            in_run = (o_t >= t_start) & (o_t < t_end)
            if cur_seg < 0:
                z_blk = tl.zeros([BT, BV], dtype=dV_ptr.dtype.element_ty)
                tl.store(
                    dV_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                    z_blk,
                    mask=in_run[:, None] & m_v[None, :],
                )
            else:
                k_seg = tl.load(seg_act_cnt_ptr + chunk_off * BT + t_start)

                if k_seg == 0:
                    z_blk = tl.zeros([BT, BV], dtype=dV_ptr.dtype.element_ty)
                    tl.store(
                        dV_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                        z_blk,
                        mask=in_run[:, None] & m_v[None, :],
                    )
                else:
                    # --- Step B1: Compacted Active-Only Undo rewind ---
                    k_base = 0
                    while k_base < k_seg:
                        k_pw = k_base + (o_pw // W)
                        w_idx = o_pw % W
                        m_pw = k_pw < k_seg
                        ts_idx = tl.load(
                            act_t_list_ptr + chunk_off * BT + t_start + k_pw, mask=m_pw, other=0
                        ).to(tl.int32)
                        pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                        fh = tl.load(first_hit_ptr + pw_off, mask=m_pw, other=0)
                        fh_mask = m_pw & (fh != 0)
                        slots = tl.load(idx_w_ptr + pw_off, mask=fh_mask, other=0).to(tl.int64)
                        u_idx = tl.load(undo_idx_ptr + pw_off, mask=fh_mask, other=0).to(tl.int64)
                        u_gen = tl.load(
                            undo_gen_ptr + undo_gen_v_base + u_idx, mask=fh_mask, other=-1
                        )

                        restore_tile = fh_mask & (u_gen >= GEN_BASE)
                        u_ptrs = (
                            S_undo_ptr
                            + u_idx[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        u_tiles = tl.load(
                            u_ptrs,
                            mask=restore_tile[:, None, None]
                            & m_r[None, :, None]
                            & m_v[None, None, :],
                            other=0.0,
                        ).to(tl.float32)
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
                            mask=restore_tile[:, None, None]
                            & m_r[None, :, None]
                            & m_v[None, None, :],
                        )
                        tl.debug_barrier()
                        tl.store(
                            slot_gen_ptr + gen_base_ptr + slots,
                            tl.where(u_gen >= GEN_BASE, u_gen, -1),
                            mask=fh_mask,
                        )
                        k_base += BT_SUB_W
                    tl.debug_barrier()

                    # --- Step B2: dO -> dGqk, dV_new (intra + compacted active inter from dS_next), and d_kw_end ---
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

                    k_base = 0
                    while k_base < k_seg:
                        k_sub = k_base + o_ts_w
                        m_ts = k_sub < k_seg
                        ts_sub = tl.load(
                            act_t_list_ptr + chunk_off * BT + t_start + k_sub, mask=m_ts, other=0
                        ).to(tl.int32)

                        k_pw = k_base + (o_pw // W)
                        w_idx = o_pw % W
                        m_pw = k_pw < k_seg
                        ts_idx = tl.load(
                            act_t_list_ptr + chunk_off * BT + t_start + k_pw, mask=m_pw, other=0
                        ).to(tl.int32)
                        pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                        slots = tl.load(idx_w_ptr + pw_off, mask=m_pw, other=0).to(tl.int64)
                        dg_cur = tl.load(dslot_gen_ptr + gen_base_ptr + slots, mask=m_pw, other=-1)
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
                        ).to(tl.float32)

                        gw = tl.load(gamma_w_ptr + pw_off, mask=hit_ds, other=0.0).to(tl.float32)
                        k_vec = tl.load(
                            k_loc_ptr
                            + (chunk_off * BT + ts_idx).to(tl.int64)[:, None] * R_dim
                            + o_r[None, :],
                            mask=hit_ds[:, None] & m_r[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        kw = gw[:, None] * k_vec
                        vnew = tl.load(
                            V_new_ptr
                            + (chunk_off * BT + ts_idx).to(tl.int64)[:, None] * V
                            + o_v[None, :],
                            mask=hit_ds[:, None] & m_v[None, :],
                            other=0.0,
                        ).to(tl.float32)

                        dvnew_pw = tl.sum(ds_tiles * kw[:, :, None], axis=1)
                        dvnew_add = tl.sum(tl.reshape(dvnew_pw, [BT_SUB_W, W, BV]), axis=1)
                        dv_ptrs = (
                            dV_ptr
                            + (chunk_off * BT + ts_sub).to(tl.int64)[:, None] * V
                            + o_v[None, :]
                        )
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
                            d_kw_ptr + pw_off[:, None] * R_dim + o_r[None, :],
                            dkw_e,
                            mask=hit_ds[:, None] & m_r[None, :],
                        )
                        k_base += BT_SUB_W
                    tl.debug_barrier()

                    # --- Step B3: Backprop through V_new = A @ (beta * (V - H_write)) ---
                    b_beta = tl.load(beta_ptr + chunk_off * BT + o_t, mask=in_run, other=0.0).to(
                        tl.float32
                    )
                    in_act = in_run & (b_beta > 0.0)
                    b_dVnew = tl.load(
                        dV_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                        mask=in_run[:, None] & m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    b_v = tl.load(
                        v_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                        mask=in_act[:, None] & m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    b_hw = tl.load(
                        H_write_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                        mask=in_act[:, None] & m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    b_diff = tl.where(in_act[:, None], b_v - b_hw, 0.0)
                    b_rhs = tl.where(in_act[:, None], b_beta[:, None] * b_diff, 0.0)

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
                    tl.atomic_add(d_beta_ptr + chunk_off * BT + o_t, b_dbeta, mask=in_act)

                    b_dV = tl.where(in_act[:, None], b_beta[:, None] * b_dB, 0.0)
                    tl.store(
                        dV_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                        b_dV.to(dV_ptr.dtype.element_ty),
                        mask=in_run[:, None] & m_v[None, :],
                    )
                    tl.debug_barrier()

                    # --- Step B5w_a: Prep active write slots in dS_work ---
                    k_base = 0
                    while k_base < k_seg:
                        k_pw = k_base + (o_pw // W)
                        w_idx = o_pw % W
                        m_pw = k_pw < k_seg
                        ts_idx = tl.load(
                            act_t_list_ptr + chunk_off * BT + t_start + k_pw, mask=m_pw, other=0
                        ).to(tl.int32)
                        pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                        fh = tl.load(first_hit_ptr + pw_off, mask=m_pw, other=0)
                        fh_mask = m_pw & (fh != 0)
                        slots = tl.load(idx_w_ptr + pw_off, mask=fh_mask, other=0).to(tl.int64)
                        dg_cur = tl.load(
                            dslot_gen_ptr + gen_base_ptr + slots, mask=fh_mask, other=-1
                        )
                        prep_w = fh_mask & (dg_cur != cur_seg)
                        ds_ptrs = (
                            dS_work_ptr
                            + s_bg_base
                            + slots[:, None, None] * (R_dim * V)
                            + o_r[None, :, None] * V
                            + o_v[None, None, :]
                        )
                        tl.store(
                            ds_ptrs,
                            tl.zeros([P_W, R_PAD, BV], dtype=tl.float32),
                            mask=prep_w[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        )
                        tl.debug_barrier()
                        tl.store(
                            dslot_gen_ptr + gen_base_ptr + slots,
                            tl.full([P_W], cur_seg, dtype=tl.int32),
                            mask=prep_w,
                        )
                        k_base += BT_SUB_W
                    tl.debug_barrier()

                    # --- Step B5w_b: Compacted Active-Only H_write grads -> merged d_kw + dS_work ---
                    k_base = 0
                    while k_base < k_seg:
                        k_pw = k_base + (o_pw // W)
                        w_idx = o_pw % W
                        m_pw = k_pw < k_seg
                        ts_idx = tl.load(
                            act_t_list_ptr + chunk_off * BT + t_start + k_pw, mask=m_pw, other=0
                        ).to(tl.int32)
                        pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                        slots = tl.load(idx_w_ptr + pw_off, mask=m_pw, other=0).to(tl.int64)
                        gw = tl.load(gamma_w_ptr + pw_off, mask=m_pw, other=0.0).to(tl.float32)
                        k_vec = tl.load(
                            k_loc_ptr
                            + (chunk_off * BT + ts_idx).to(tl.int64)[:, None] * R_dim
                            + o_r[None, :],
                            mask=m_pw[:, None] & m_r[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        kw = gw[:, None] * k_vec
                        dhw = -tl.load(
                            dV_ptr
                            + (chunk_off * BT + ts_idx).to(tl.int64)[:, None] * V
                            + o_v[None, :],
                            mask=m_pw[:, None] & m_v[None, :],
                            other=0.0,
                        ).to(tl.float32)

                        g_cur = tl.load(slot_gen_ptr + gen_base_ptr + slots, mask=m_pw, other=-1)
                        hit_s = m_pw & (g_cur == cur_seg)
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
                        ).to(tl.float32)

                        dkw_p = tl.sum(live_s * dhw[:, None, :], axis=2)
                        tl.atomic_add(
                            d_kw_ptr + pw_off[:, None] * R_dim + o_r[None, :],
                            dkw_p,
                            mask=hit_s[:, None] & m_r[None, :],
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
                            kw[:, :, None] * dhw[:, None, :],
                            mask=m_pw[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        )
                        k_base += BT_SUB_W
                    tl.debug_barrier()

                # --- Step B5r_a: Prep unique read slots in dS_work ---
                t_base = t_start
                while t_base < t_end:
                    ts_idx = t_base + (o_pr // R_mat)
                    r_idx = o_pr % R_mat
                    m_pr = ts_idx < t_end
                    pr_off = (chunk_off * BT + ts_idx).to(tl.int64) * R_mat + r_idx

                    fhr = tl.load(first_hit_r_ptr + pr_off, mask=m_pr, other=0)
                    fhr_mask = m_pr & (fhr != 0)
                    slots = tl.load(idx_r_ptr + pr_off, mask=fhr_mask, other=0).to(tl.int64)
                    dg_cur = tl.load(dslot_gen_ptr + gen_base_ptr + slots, mask=fhr_mask, other=-1)
                    prep_r = fhr_mask & (dg_cur != cur_seg)
                    ds_ptrs = (
                        dS_work_ptr
                        + s_bg_base
                        + slots[:, None, None] * (R_dim * V)
                        + o_r[None, :, None] * V
                        + o_v[None, None, :]
                    )
                    tl.store(
                        ds_ptrs,
                        tl.zeros([P_R, R_PAD, BV], dtype=tl.float32),
                        mask=prep_r[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                    )
                    tl.debug_barrier()
                    tl.store(
                        dslot_gen_ptr + gen_base_ptr + slots,
                        tl.full([P_R], cur_seg, dtype=tl.int32),
                        mask=prep_r,
                    )
                    t_base += BT_SUB_R
                tl.debug_barrier()

                # --- Step B5r_b: Vectorized H_read grads -> d_qr + dS_work ---
                t_base = t_start
                while t_base < t_end:
                    ts_idx = t_base + (o_pr // R_mat)
                    r_idx = o_pr % R_mat
                    m_pr = ts_idx < t_end
                    pr_off = (chunk_off * BT + ts_idx).to(tl.int64) * R_mat + r_idx

                    slots = tl.load(idx_r_ptr + pr_off, mask=m_pr, other=0).to(tl.int64)
                    gr = tl.load(gamma_r_ptr + pr_off, mask=m_pr, other=0.0).to(tl.float32)
                    q_vec = tl.load(
                        q_loc_ptr
                        + (chunk_off * BT + ts_idx).to(tl.int64)[:, None] * R_dim
                        + o_r[None, :],
                        mask=m_pr[:, None] & m_r[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    qr = gr[:, None] * q_vec
                    dhr = tl.load(
                        dO_ptr + (chunk_off * BT + ts_idx).to(tl.int64)[:, None] * V + o_v[None, :],
                        mask=m_pr[:, None] & m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)

                    g_cur = tl.load(slot_gen_ptr + gen_base_ptr + slots, mask=m_pr, other=-1)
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
                    ).to(tl.float32)

                    dqr_p = tl.sum(live_s * dhr[:, None, :], axis=2)
                    tl.atomic_add(
                        d_qr_ptr + pr_off[:, None] * R_dim + o_r[None, :],
                        dqr_p,
                        mask=hit_s[:, None] & m_r[None, :],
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
                        qr[:, :, None] * dhr[:, None, :],
                        mask=m_pr[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                    )
                    t_base += BT_SUB_R
                tl.debug_barrier()

            t_end = t_start


@triton.jit
def _intra_chunk_bwd_fast_kernel(
    A_ptr,  # [BG, NT, BT, BT] fp32
    dA_ptr,  # [BG, NT, BT, BT] fp32
    dGqk_ptr,  # [BG, NT, BT, BT] fp32
    idx_w_ptr,  # [BG, NT, BT, W] int32
    gamma_w_ptr,  # [BG, NT, BT, W]
    k_loc_ptr,  # [BG, NT, BT, R_dim]
    idx_r_ptr,  # [BG, NT, BT, R_mat] int32
    gamma_r_ptr,  # [BG, NT, BT, R_mat]
    q_loc_ptr,  # [BG, NT, BT, R_dim]
    beta_ptr,  # [BG, NT, BT] fp32
    seg_id_ptr,  # [BG, NT, BT] int32
    seg_act_cnt_ptr,  # [BG, NT, BT] int32
    d_kw_ptr,  # [BG, NT, BT, W, R_dim] fp32
    d_qr_ptr,  # [BG, NT, BT, R_mat, R_dim] fp32
    dk_loc_ptr,  # [BG, NT, BT, R_dim]
    dq_loc_ptr,  # [BG, NT, BT, R_dim]
    dgamma_w_ptr,  # [BG, NT, BT, W]
    dgamma_r_ptr,  # [BG, NT, BT, R_mat]
    dbeta_ptr,  # [BG, NT, BT] fp32
    BG,
    NT,
    W_rt,
    R_rt,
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
    beta = tl.where(valid, tl.load(beta_ptr + chunk_off * BT + o_t).to(tl.float32), 0.0)
    act_w = valid & (beta > 0.0)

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

    dk_acc = tl.zeros([BT, R_DOT_PAD], dtype=tl.float32)
    dq_acc = tl.zeros([BT, R_DOT_PAD], dtype=tl.float32)

    any_act = tl.max(tl.load(seg_act_cnt_ptr + chunk_off * BT + o_t), axis=0)
    if any_act == 0:
        # Pure read-only chunk: dL = 0, dGqk = 0, d_kw = 0! Only propagate d_qr -> (dq_loc, dgamma_r)
        for m in range(W_rt):
            tl.store(
                dgamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m,
                tl.zeros([BT], dtype=dgamma_w_ptr.dtype.element_ty),
            )
        for n in range(R_rt):
            gr_n = tl.load(gamma_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n).to(tl.float32)
            dqr_n = tl.load(
                d_qr_ptr
                + (chunk_off * BT + o_t)[:, None] * (R_rt * R_dim)
                + n * R_dim
                + o_r[None, :],
                mask=m_r[None, :],
                other=0.0,
            ).to(tl.float32)
            if R_dim > 1:
                dq_acc += dqr_n * gr_n[:, None]
            dgr_n = tl.sum(dqr_n * q_loc, axis=1)
            tl.store(
                dgamma_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n,
                tl.where(valid, dgr_n, 0.0).to(dgamma_r_ptr.dtype.element_ty),
            )
        tl.store(
            dk_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            tl.zeros([BT, R_DOT_PAD], dtype=dk_loc_ptr.dtype.element_ty),
            mask=m_r[None, :],
        )
        tl.store(
            dq_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            tl.where(valid[:, None], dq_acc, 0.0).to(dq_loc_ptr.dtype.element_ty),
            mask=m_r[None, :],
        )
        tl.store(dbeta_ptr + chunk_off * BT + o_t, tl.zeros([BT], dtype=tl.float32))
        return

    strict_lower_act = (o_t[:, None] > o_t[None, :]) & same_seg & act_w[:, None] & act_w[None, :]
    causal_act = (o_t[:, None] >= o_t[None, :]) & same_seg & act_w[None, :]

    if R_dim == 1:
        k_dot = tl.full([BT, BT], 1.0, dtype=tl.float32)
        qk_dot = tl.full([BT, BT], 1.0, dtype=tl.float32)
    else:
        k_dot = tl.dot(k_loc, tl.trans(k_loc), input_precision="ieee")
        qk_dot = tl.dot(q_loc, tl.trans(k_loc), input_precision="ieee")

    A = tl.load(A_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :]).to(tl.float32)
    dA = tl.load(dA_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :]).to(tl.float32)
    dL = -tl.dot(
        tl.dot(tl.trans(A), dA, input_precision="ieee"), tl.trans(A), input_precision="ieee"
    )
    dL = tl.where(strict_lower_act, dL, 0.0)

    dGqk = tl.where(
        causal_act,
        tl.load(dGqk_ptr + chunk_off * (BT * BT) + o_t[:, None] * BT + o_t[None, :]).to(tl.float32),
        0.0,
    )

    O_kk = tl.zeros([BT, BT], dtype=tl.float32)
    O_qk = tl.zeros([BT, BT], dtype=tl.float32)
    for m in range(W_rt):
        iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
        gw_m = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m).to(tl.float32)
        for n in range(W_rt):
            iw_n = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n)
            gw_n = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n).to(tl.float32)
            match_kk = (iw_m[:, None] == iw_n[None, :]) & strict_lower_act
            O_kk += tl.where(match_kk, gw_m[:, None] * gw_n[None, :], 0.0)

    for n in range(R_rt):
        ir_n = tl.load(idx_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n)
        gr_n = tl.load(gamma_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n).to(tl.float32)
        for m in range(W_rt):
            iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
            gw_m = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m).to(tl.float32)
            match_rk = (ir_n[:, None] == iw_m[None, :]) & causal_act
            O_qk += tl.where(match_rk, gr_n[:, None] * gw_m[None, :], 0.0)

    dbeta_old = tl.load(dbeta_ptr + chunk_off * BT + o_t).to(tl.float32)
    dbeta_intra = tl.sum(dL * k_dot * O_kk, axis=1)
    tl.store(dbeta_ptr + chunk_off * BT + o_t, tl.where(act_w, dbeta_old + dbeta_intra, 0.0))

    d_kdot = dL * beta[:, None] * O_kk
    d_qkdot = dGqk * O_qk
    if R_dim > 1:
        dk_acc += tl.dot(d_kdot + tl.trans(d_kdot), k_loc, input_precision="ieee")
        dk_acc += tl.dot(tl.trans(d_qkdot), q_loc, input_precision="ieee")
        dq_acc += tl.dot(d_qkdot, k_loc, input_precision="ieee")

    d_Okk = dL * beta[:, None] * k_dot
    d_Oqk = dGqk * qk_dot

    for m in range(W_rt):
        iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
        gw_m = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m).to(tl.float32)
        dkw_m = tl.load(
            d_kw_ptr + (chunk_off * BT + o_t)[:, None] * (W_rt * R_dim) + m * R_dim + o_r[None, :],
            mask=m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        if R_dim > 1:
            dk_acc += dkw_m * gw_m[:, None]
        dgw_m = tl.sum(dkw_m * k_loc, axis=1)

        for n in range(W_rt):
            iw_n = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n)
            gw_n = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + n).to(tl.float32)
            match_row = (iw_m[:, None] == iw_n[None, :]) & strict_lower_act
            match_col = (iw_n[:, None] == iw_m[None, :]) & strict_lower_act
            dgw_m += tl.sum(tl.where(match_row, d_Okk * gw_n[None, :], 0.0), axis=1)
            dgw_m += tl.sum(tl.where(match_col, d_Okk * gw_n[:, None], 0.0), axis=0)

        for n in range(R_rt):
            ir_n = tl.load(idx_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n)
            gr_n = tl.load(gamma_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n).to(tl.float32)
            match_rk = (ir_n[:, None] == iw_m[None, :]) & causal_act
            dgw_m += tl.sum(tl.where(match_rk, d_Oqk * gr_n[:, None], 0.0), axis=0)

        tl.store(
            dgamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m,
            tl.where(act_w, dgw_m, 0.0).to(dgamma_w_ptr.dtype.element_ty),
        )

    for n in range(R_rt):
        ir_n = tl.load(idx_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n)
        gr_n = tl.load(gamma_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n).to(tl.float32)
        dqr_n = tl.load(
            d_qr_ptr + (chunk_off * BT + o_t)[:, None] * (R_rt * R_dim) + n * R_dim + o_r[None, :],
            mask=m_r[None, :],
            other=0.0,
        ).to(tl.float32)
        if R_dim > 1:
            dq_acc += dqr_n * gr_n[:, None]
        dgr_n = tl.sum(dqr_n * q_loc, axis=1)
        for m in range(W_rt):
            iw_m = tl.load(idx_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m)
            gw_m = tl.load(gamma_w_ptr + chunk_off * (BT * W_rt) + o_t * W_rt + m).to(tl.float32)
            match_rk = (ir_n[:, None] == iw_m[None, :]) & causal_act
            dgr_n += tl.sum(tl.where(match_rk, d_Oqk * gw_m[None, :], 0.0), axis=1)
        tl.store(
            dgamma_r_ptr + chunk_off * (BT * R_rt) + o_t * R_rt + n,
            tl.where(valid, dgr_n, 0.0).to(dgamma_r_ptr.dtype.element_ty),
        )

    if R_dim > 1:
        tl.store(
            dk_loc_ptr + chunk_off * (BT * R_dim) + o_t[:, None] * R_dim + o_r[None, :],
            tl.where(act_w[:, None], dk_acc, 0.0).to(dk_loc_ptr.dtype.element_ty),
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


class _ChunkMicroMatrixSDMFastFunction(torch.autograd.Function):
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

        L_c = torch.empty((BG, NT, BT, BT), device=device, dtype=torch.float32)
        Gqk_c = torch.empty((BG, NT, BT, BT), device=device, dtype=torch.float32)
        first_hit = torch.empty((BG, NT, BT, W), device=device, dtype=torch.int8)
        first_hit_r = torch.empty((BG, NT, BT, R_mat), device=device, dtype=torch.int8)
        act_t_list = torch.empty((BG, NT, BT), device=device, dtype=torch.int8)
        seg_act_cnt = torch.empty((BG, NT, BT), device=device, dtype=torch.int32)

        _intra_chunk_prep_fast_kernel[(NT, BG)](
            idx_w_c,
            gamma_w_c,
            k_loc_c,
            idx_r_c,
            gamma_r_c,
            q_loc_c,
            beta_c,
            seg_id_c,
            L_c,
            Gqk_c,
            first_hit,
            first_hit_r,
            act_t_list,
            seg_act_cnt,
            BG,
            NT,
            W,
            R_mat,
            BT=BT,
            R_dim=R_dim,
            R_DOT_PAD=R_DOT_PAD,
            num_warps=4,
        )
        A_c = _solve_unit_lower_tril(L_c)
        del L_c

        need_grad = (
            ctx.needs_input_grad[0]
            or ctx.needs_input_grad[1]
            or ctx.needs_input_grad[6]
            or ctx.needs_input_grad[7]
        )
        if need_grad:
            csum = torch.cumsum(first_hit.view(-1), dim=0, dtype=torch.int32)
            n_undo = max(1, int(csum[-1].item()))
            undo_idx = (csum - 1).view(BG, NT, BT, W)
            S_undo = torch.empty((n_undo, R_dim, V), device=device, dtype=undo_dtype)
            undo_gen = torch.empty((NV, n_undo), device=device, dtype=torch.int32)
        else:
            n_undo = 1
            undo_idx = first_hit.to(torch.int32)
            S_undo = torch.empty((1, R_dim, V), device=device, dtype=undo_dtype)
            undo_gen = torch.empty((NV, 1), device=device, dtype=torch.int32)

        H_write = torch.empty((BG, NT, BT, V), device=device, dtype=torch.float32)
        V_new = torch.empty((BG, NT, BT, V), device=device, dtype=torch.float32)
        out_c = torch.empty((BG, NT, BT, V), device=device, dtype=dtype)

        _chunk_sparse_wy_fwd_fast_kernel[(NV, BG)](
            A_c,
            Gqk_c,
            idx_w_c,
            gamma_w_c,
            k_loc_c,
            idx_r_c,
            gamma_r_c,
            q_loc_c,
            first_hit,
            undo_idx,
            act_t_list,
            seg_act_cnt,
            v_c,
            beta_c,
            seg_id_c,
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
            n_undo,
            gen_base,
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
            SAVE_UNDO=need_grad,
            num_warps=8,
        )

        if need_grad:
            # Compact Dirty-Only Snapshot: only save (bg, slot) pages touched by this layer [gen_base .. gen_base + T_pad)
            gen0_flat = slot_gen[0, :BG, :N_slots].reshape(-1)
            dirty_idx = torch.nonzero(
                (gen0_flat >= gen_base) & (gen0_flat < gen_base + T_pad + 2), as_tuple=False
            ).squeeze(-1)
            if dirty_idx.numel() > 0:
                S_dirty_saved = (
                    S_work[:BG, :N_slots]
                    .reshape(-1, R_dim, V)
                    .index_select(0, dirty_idx)
                    .to(dtype=undo_dtype, copy=True)
                )
                gen_dirty_saved = (
                    slot_gen[:, :BG, :N_slots].reshape(NV, -1).index_select(1, dirty_idx).clone()
                )
            else:
                S_dirty_saved = torch.empty((0, R_dim, V), device=device, dtype=undo_dtype)
                gen_dirty_saved = torch.empty((NV, 0), device=device, dtype=torch.int32)
            ctx.save_for_backward(
                A_c,
                Gqk_c,
                idx_w_c,
                gamma_w_c,
                k_loc_c,
                idx_r_c,
                gamma_r_c,
                q_loc_c,
                first_hit,
                first_hit_r,
                undo_idx,
                act_t_list,
                seg_act_cnt,
                v_c,
                beta_c,
                seg_id_c,
                dirty_idx,
                S_dirty_saved,
                gen_dirty_saved,
                S_undo,
                undo_gen,
                H_write,
                V_new,
            )
            ctx.meta = (
                B,
                G,
                T,
                T_pad,
                NT,
                BT,
                N_slots,
                n_undo,
                gen_base,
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
                dtype,
                orig_beta_dtype,
            )

        return out_c.reshape(B, G, T_pad, V)[:, :, :T, :].contiguous()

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
            first_hit,
            first_hit_r,
            undo_idx,
            act_t_list,
            seg_act_cnt,
            v_c,
            beta_c,
            seg_id_c,
            dirty_idx,
            S_dirty_saved,
            gen_dirty_saved,
            S_undo,
            undo_gen,
            H_write,
            V_new,
        ) = ctx.saved_tensors
        (
            B,
            G,
            T,
            T_pad,
            NT,
            BT,
            N_slots,
            n_undo,
            gen_base,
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
            dtype,
            orig_beta_dtype,
        ) = ctx.meta
        BG = B * G
        device = dout.device

        if T_pad == T:
            dO_c = dout.reshape(BG, NT, BT, V).contiguous()
        else:
            pad = torch.zeros((B, G, T_pad - T, V), device=device, dtype=dout.dtype)
            dO_c = torch.cat([dout, pad], dim=2).reshape(BG, NT, BT, V).contiguous()

        # Zero-Memset Monotonic Workspace Restore: ONLY scatter dirty_idx back into S_work / slot_gen!
        # dS_work and dslot_gen require ZERO memset because every layer's cur_seg in [gen_base, gen_base+T_pad) is unique!
        S_work, slot_gen, dS_work, dslot_gen = _WORKSPACE_CACHE.get(
            device, BG, NV, N_slots, R_dim, V
        )
        if dirty_idx.numel() > 0:
            S_work[:BG, :N_slots].reshape(-1, R_dim, V).index_copy_(
                0, dirty_idx, S_dirty_saved.float()
            )
            slot_gen[:, :BG, :N_slots].reshape(NV, -1).index_copy_(1, dirty_idx, gen_dirty_saved)

        dV_c = torch.empty((BG, NT, BT, V), device=device, dtype=dtype)
        d_beta_c = torch.zeros((BG, NT, BT), device=device, dtype=torch.float32)
        dA_c = torch.zeros((BG, NT, BT, BT), device=device, dtype=torch.float32)
        dGqk_c = torch.zeros((BG, NT, BT, BT), device=device, dtype=torch.float32)
        d_kw = torch.zeros((BG, NT, BT, W, R_dim), device=device, dtype=torch.float32)
        d_qr = torch.zeros((BG, NT, BT, R_mat, R_dim), device=device, dtype=torch.float32)

        _chunk_sparse_wy_bwd_fast_kernel[(NV, BG)](
            A_c,
            Gqk_c,
            idx_w_c,
            gamma_w_c,
            k_loc_c,
            idx_r_c,
            gamma_r_c,
            q_loc_c,
            first_hit,
            first_hit_r,
            undo_idx,
            act_t_list,
            seg_act_cnt,
            v_c,
            beta_c,
            seg_id_c,
            S_work,
            slot_gen,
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
            d_kw,
            d_qr,
            BG,
            G,
            NT,
            N_slots,
            n_undo,
            gen_base,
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
            num_warps=8,
        )

        dk_loc_c = torch.empty_like(k_loc_c)
        dq_loc_c = torch.empty_like(q_loc_c)
        dgamma_w_c = torch.empty_like(gamma_w_c)
        dgamma_r_c = torch.empty_like(gamma_r_c)
        R_DOT_PAD = max(16, R_PAD)

        _intra_chunk_bwd_fast_kernel[(NT, BG)](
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
            seg_id_c,
            seg_act_cnt,
            d_kw,
            d_qr,
            dk_loc_c,
            dq_loc_c,
            dgamma_w_c,
            dgamma_r_c,
            d_beta_c,
            BG,
            NT,
            W,
            R_mat,
            BT=BT,
            R_dim=R_dim,
            R_DOT_PAD=R_DOT_PAD,
            num_warps=4,
        )

        def _unpad(x: torch.Tensor, target_dtype: torch.dtype):
            return x.reshape(B, G, T_pad, *x.shape[3:])[:, :, :T].to(target_dtype).contiguous()

        return (
            _unpad(dk_loc_c, k_loc_c.dtype),
            _unpad(dq_loc_c, q_loc_c.dtype),
            None,
            _unpad(dgamma_w_c, gamma_w_c.dtype),
            None,
            _unpad(dgamma_r_c, gamma_r_c.dtype),
            _unpad(dV_c, v_c.dtype),
            _unpad(d_beta_c, orig_beta_dtype),
            None,
            None,
            None,
            None,
        )


@torch.compiler.disable
def chunk_micro_matrix_sdm_fast(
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
    """Active-write WY for NSD (`USE_DECAY=False, USE_INIT=False, W,R<=8`)."""
    if (
        log_alpha is not None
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
    return _ChunkMicroMatrixSDMFastFunction.apply(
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
