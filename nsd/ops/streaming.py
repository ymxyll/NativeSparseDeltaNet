"""Stateful CUDA prefill for long prompts."""

from typing import Optional, Any
import torch
import triton
import triton.language as tl


@triton.jit
def _streaming_wy_inplace_fwd_kernel(
    A_ptr,  # [BG, NT, BT, BT] fp32
    Gqk_ptr,  # [BG, NT, BT, BT] fp32
    idx_w_ptr,  # [BG, NT, BT, W] int32
    gamma_w_ptr,  # [BG, NT, BT, W]
    k_loc_ptr,  # [BG, NT, BT, R_dim]
    idx_r_ptr,  # [BG, NT, BT, R_mat] int32
    gamma_r_ptr,  # [BG, NT, BT, R_mat]
    q_loc_ptr,  # [BG, NT, BT, R_dim]
    act_t_list_ptr,  # [BG, NT, BT] int8
    seg_act_cnt_ptr,  # [BG, NT, BT] int32
    v_ptr,  # [BG, NT, BT, V]
    beta_ptr,  # [BG, NT, BT] fp32
    seg_id_ptr,  # [BG, NT, BT] int32 (0 on valid, -1 on tail pad)
    S_state_ptr,  # [BG, N_slots, R_dim, V] fp32 (UPDATED IN-PLACE!)
    H_write_ptr,  # [BG, NT, BT, V] fp32
    V_new_ptr,  # [BG, NT, BT, V] fp32
    out_ptr,  # [BG, NT, BT, V]
    BG,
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

    for i_c in range(NT):
        chunk_off = (i_bg * NT + i_c).to(tl.int64)
        seg_first = tl.load(seg_id_ptr + chunk_off * BT)
        if seg_first < 0:
            z_blk = tl.zeros([BT, BV], dtype=out_ptr.dtype.element_ty)
            tl.store(
                out_ptr + chunk_off * (BT * V) + o_t[:, None] * V + o_v[None, :],
                z_blk,
                mask=m_v[None, :],
            )
        else:
            # Find valid length in this chunk (BT for all blocks except possible padded last chunk)
            seg_last = tl.load(seg_id_ptr + chunk_off * BT + (BT - 1))
            if seg_last >= 0:
                t_end = BT
            else:
                seg_vec = tl.load(seg_id_ptr + chunk_off * BT + o_t)
                t_end = tl.sum((seg_vec >= 0).to(tl.int32), axis=0)

            k_seg = tl.load(seg_act_cnt_ptr + chunk_off * BT)

            # --- F2: Vectorized H_read gather directly from persistent FP32 S_state ---
            t_base = 0
            while t_base < t_end:
                o_ts = t_base + o_ts_r
                m_ts = o_ts < t_end
                ts_idx = t_base + (o_pr // R_mat)
                r_idx = o_pr % R_mat
                m_pr = ts_idx < t_end
                pr_off = (chunk_off * BT + ts_idx).to(tl.int64) * R_mat + r_idx

                slots = tl.load(idx_r_ptr + pr_off, mask=m_pr, other=0).to(tl.int64)
                s_ptrs = (
                    S_state_ptr
                    + s_bg_base
                    + slots[:, None, None] * (R_dim * V)
                    + o_r[None, :, None] * V
                    + o_v[None, None, :]
                )
                live_tiles = tl.load(
                    s_ptrs,
                    mask=m_pr[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                    other=0.0,
                ).to(tl.float32)

                gr = tl.load(gamma_r_ptr + pr_off, mask=m_pr, other=0.0).to(tl.float32)
                q_vec = tl.load(
                    q_loc_ptr
                    + (chunk_off * BT + ts_idx).to(tl.int64)[:, None] * R_dim
                    + o_r[None, :],
                    mask=m_pr[:, None] & m_r[None, :],
                    other=0.0,
                ).to(tl.float32)
                hr_pr = tl.sum(live_tiles * (gr[:, None] * q_vec)[:, :, None], axis=1)
                hr_sub = tl.sum(tl.reshape(hr_pr, [BT_SUB_R, R_mat, BV]), axis=1)
                tl.store(
                    out_ptr + (chunk_off * BT + o_ts)[:, None] * V + o_v[None, :],
                    hr_sub.to(out_ptr.dtype.element_ty),
                    mask=m_ts[:, None] & m_v[None, :],
                )
                t_base += BT_SUB_R

            # Skip write/WY completely if zero active writes in chunk (huge win at keep=2-5%!)
            if k_seg > 0:
                tl.debug_barrier()
                # --- F1: Compacted Active-Only H_write gather ---
                k_base = 0
                while k_base < k_seg:
                    k_sub = k_base + o_ts_w
                    m_ts = k_sub < k_seg
                    ts_sub = tl.load(
                        act_t_list_ptr + chunk_off * BT + k_sub, mask=m_ts, other=0
                    ).to(tl.int32)

                    k_pw = k_base + (o_pw // W)
                    w_idx = o_pw % W
                    m_pw = k_pw < k_seg
                    ts_idx = tl.load(act_t_list_ptr + chunk_off * BT + k_pw, mask=m_pw, other=0).to(
                        tl.int32
                    )
                    pw_off = (chunk_off * BT + ts_idx).to(tl.int64) * W + w_idx

                    slots = tl.load(idx_w_ptr + pw_off, mask=m_pw, other=0).to(tl.int64)
                    s_ptrs = (
                        S_state_ptr
                        + s_bg_base
                        + slots[:, None, None] * (R_dim * V)
                        + o_r[None, :, None] * V
                        + o_v[None, None, :]
                    )
                    tiles = tl.load(
                        s_ptrs,
                        mask=m_pw[:, None, None] & m_r[None, :, None] & m_v[None, None, :],
                        other=0.0,
                    ).to(tl.float32)

                    gw = tl.load(gamma_w_ptr + pw_off, mask=m_pw, other=0.0).to(tl.float32)
                    k_vec = tl.load(
                        k_loc_ptr
                        + (chunk_off * BT + ts_idx).to(tl.int64)[:, None] * R_dim
                        + o_r[None, :],
                        mask=m_pw[:, None] & m_r[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    hw_pw = tl.sum(tiles * (gw[:, None] * k_vec)[:, :, None], axis=1)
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

                # --- F3: Exact WY V_new = A @ (beta * (V - H_write)) & O = H_read + Gqk @ V_new ---
                in_run = o_t < t_end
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

                # --- F4b: Compacted Active-Only In-Place FP32 atomic_add into S_state ---
                k_base = 0
                while k_base < k_seg:
                    k_pw = k_base + (o_pw // W)
                    w_idx = o_pw % W
                    m_pw = k_pw < k_seg
                    ts_idx = tl.load(act_t_list_ptr + chunk_off * BT + k_pw, mask=m_pw, other=0).to(
                        tl.int32
                    )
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
                    vnew = tl.load(
                        V_new_ptr
                        + (chunk_off * BT + ts_idx).to(tl.int64)[:, None] * V
                        + o_v[None, :],
                        mask=m_pw[:, None] & m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    delta_tiles = (gw[:, None] * k_vec)[:, :, None] * vnew[:, None, :]
                    s_ptrs = (
                        S_state_ptr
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


@torch.no_grad()
def run_streaming_wy_inplace(
    k_loc: torch.Tensor,
    q_loc: torch.Tensor,
    idx_w: torch.Tensor,
    gamma_w: torch.Tensor,
    idx_r: torch.Tensor,
    gamma_r: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    N_slots: int,
    S_state: torch.Tensor,  # [B, G, N_slots, R_dim, V] fp32 — UPDATED IN-PLACE!
    state_dtype: str = "fp32",
    chunk_size: int = 64,
    on_update: Optional[Any] = None,
) -> torch.Tensor:
    """WY prefill into a persistent FP32 table."""
    from .sparse_wy import _build_seg_ids, _solve_unit_lower_tril
    from .sparse_wy_fast import _intra_chunk_prep_fast_kernel

    B, G, T, R_dim = k_loc.shape
    V = v.shape[-1]
    W = idx_w.shape[-1]
    R_mat = idx_r.shape[-1]
    BG = B * G
    BT = chunk_size
    NT = (T + BT - 1) // BT
    T_pad = NT * BT
    device = k_loc.device
    dtype = k_loc.dtype

    def _pad(x: torch.Tensor, fill: int = 0) -> torch.Tensor:
        if T_pad == T:
            return x.reshape(BG, NT, BT, *x.shape[3:]).contiguous()
        ps = list(x.shape)
        ps[2] = T_pad - T
        return (
            torch.cat([x, torch.full(ps, fill, device=device, dtype=x.dtype)], dim=2)
            .reshape(BG, NT, BT, *x.shape[3:])
            .contiguous()
        )

    k_c, q_c = _pad(k_loc), _pad(q_loc)
    iw_c, gw_c = _pad(idx_w.to(torch.int32)), _pad(gamma_w)
    ir_c, gr_c = _pad(idx_r.to(torch.int32)), _pad(gamma_r)
    v_c, b_c = _pad(v), _pad(beta.float())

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

    seg_id_c = _build_seg_ids(None, B, G, T_pad, T, device, 0).reshape(BG, NT, BT).contiguous()
    L_c = torch.empty((BG, NT, BT, BT), device=device, dtype=torch.float32)
    Gqk_c = torch.empty((BG, NT, BT, BT), device=device, dtype=torch.float32)
    first_hit = torch.empty((BG, NT, BT, W), device=device, dtype=torch.int8)
    first_hit_r = torch.empty((BG, NT, BT, R_mat), device=device, dtype=torch.int8)
    act_t_list = torch.empty((BG, NT, BT), device=device, dtype=torch.int8)
    seg_act_cnt = torch.empty((BG, NT, BT), device=device, dtype=torch.int32)

    _intra_chunk_prep_fast_kernel[(NT, BG)](
        iw_c,
        gw_c,
        k_c,
        ir_c,
        gr_c,
        q_c,
        b_c,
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
    # The streaming kernel uses row-major pointer arithmetic. The torch
    # triangular-solve fallback may return column-major storage.
    A_c = _solve_unit_lower_tril(L_c).contiguous()
    del L_c, first_hit, first_hit_r

    H_write = torch.empty((BG, NT, BT, V), device=device, dtype=torch.float32)
    V_new = torch.empty((BG, NT, BT, V), device=device, dtype=torch.float32)
    out_c = torch.empty((BG, NT, BT, V), device=device, dtype=dtype)

    _streaming_wy_inplace_fwd_kernel[(NV, BG)](
        A_c,
        Gqk_c,
        iw_c,
        gw_c,
        k_c,
        ir_c,
        gr_c,
        q_c,
        act_t_list,
        seg_act_cnt,
        v_c,
        b_c,
        seg_id_c,
        S_state.view(BG, N_slots, R_dim, V),
        H_write,
        V_new,
        out_c,
        BG,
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
        num_warps=8,
    )
    if state_dtype == "bf16":
        # Simulate BF16 cross-block state truncation for FP32-vs-BF16 drift ablation
        S_state.copy_(S_state.bfloat16().float())

    if on_update is not None:
        # V_new is the actual beta-scaled Delta correction after the WY solve.
        # Chunks with no active writes never initialize V_new.
        updates = V_new.reshape(B, G, T_pad, V)[:, :, :T]
        on_update(torch.where((beta > 0).unsqueeze(-1), updates, 0.0))
    return out_c.reshape(B, G, T_pad, V)[:, :, :T, :].contiguous()
