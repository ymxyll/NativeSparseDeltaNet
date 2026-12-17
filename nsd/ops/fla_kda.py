"""FLA adapter exposing the damped pre-write KDA residual."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.kda.chunk_bwd import chunk_kda_bwd
from fla.ops.kda.chunk_fwd import chunk_kda_fwd
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


class ChunkKDAWithVNewFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: Optional[torch.Tensor],
        dt_bias: Optional[torch.Tensor],
        scale: float,
        initial_state: Optional[torch.Tensor],
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = True,
        use_gate_in_kernel: bool = True,
        cu_seqlens: Optional[torch.LongTensor] = None,
        safe_gate: bool = False,
        lower_bound: Optional[float] = None,
        disable_recompute: bool = False,
    ):
        chunk_size = 64
        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, chunk_size) if cu_seqlens is not None else None
        )
        g_org = g if use_gate_in_kernel else None

        (
            o,
            final_state,
            g_cum,
            Aqk,
            Akk,
            w,
            u,
            qg,
            kg,
            v_new,
            h,
            initial_state_saved,
        ) = chunk_kda_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            disable_recompute=disable_recompute,
        )

        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_cum,
            g_org,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w,
            u,
            qg,
            kg,
            v_new,
            h,
            initial_state_saved,
            cu_seqlens,
            chunk_indices,
        )
        ctx.chunk_size = chunk_size
        ctx.safe_gate = safe_gate
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.disable_recompute = disable_recompute

        v_new_out = v_new.detach().type_as(v)
        ctx.mark_non_differentiable(v_new_out)
        return o.type_as(q), final_state, v_new_out

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht: Optional[torch.Tensor], _dv_new=None):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_cum,
            g_org,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w,
            u,
            qg,
            kg,
            v_new,
            h,
            initial_state,
            cu_seqlens,
            chunk_indices,
        ) = ctx.saved_tensors

        dq, dk, dv, db, dg, dh0, dA, dbias = chunk_kda_bwd(
            q=q,
            k=k,
            v=v,
            g=g_cum,
            beta=beta,
            Aqk=Aqk,
            Akk=Akk,
            scale=ctx.scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=ctx.chunk_size,
            safe_gate=ctx.safe_gate,
            g_org=g_org,
            lower_bound=ctx.lower_bound,
            use_gate_in_kernel=ctx.use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            disable_recompute=ctx.disable_recompute,
            w=w,
            u=u,
            qg=qg,
            kg=kg,
            v_new=v_new,
            h=h,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)

        return (
            dq.to(q),
            dk.to(k),
            dv.to(v),
            dg.to(g_org if g_org is not None else g_cum),
            db.to(beta),
            dA,
            dbias,
            None,
            dh0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@torch.compiler.disable
def chunk_kda_with_surprise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None,
    safe_gate: bool = True,
    lower_bound: Optional[float] = -5.0,
    disable_recompute: bool = True,
    beta_eps: float = 4e-4,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Run official `chunk_kda` and return `(o, final_state, surprise_residual)`.

    `surprise_residual` is a damped estimate of `v - S_prev_decayed^T @ k_norm`
    and exact gradient `d(surprise_residual)/dv = I`.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    o, final_state, v_new_det = ChunkKDAWithVNewFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        cu_seqlens,
        safe_gate,
        lower_bound,
        disable_recompute,
    )
    with torch.no_grad():
        b_f = beta.float().unsqueeze(-1)
        res_det = (v_new_det.float() * (b_f / (b_f * b_f + beta_eps))).to(v.dtype)
    surprise_residual = v + (res_det - v.detach())
    return o, final_state, surprise_residual
