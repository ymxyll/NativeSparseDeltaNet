"""Causal convolution and KDA. State is local to one generation session."""

import torch
import torch.nn.functional as F


def causal_conv(module, x, state, name):
    n = module.kernel_size[0] - 1
    u = x.transpose(1, 2)
    history = state.get(name)
    u = F.pad(u, (n, 0)) if history is None else torch.cat((history, u), -1)
    if n:
        state[name] = u[:, :, -n:].clone()
    return F.silu(module(u).transpose(1, 2))


def recurrent_kda(q, k, v, g, beta, A_log, dt_bias, cfg, state):
    """Reference recurrence with FP32 accumulation and a straight-through residual."""

    def normalize(x):
        return (
            (x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6))
            .to(x.dtype)
            .float()
        )

    q, k = normalize(q), normalize(k)
    rate = A_log.float().exp()[None, None, :, None]
    decay = (
        cfg.min_log_decay * torch.sigmoid(rate * (g.float() + dt_bias.float().view(g.shape[-2:])))
    ).exp()
    S = state.get("kda")
    if S is None:
        S = v.new_zeros(v.shape[0], v.shape[2], k.shape[-1], v.shape[-1], dtype=torch.float32)
    outputs, residuals = [], []
    for i in range(v.shape[1]):
        S = S * decay[:, i, ..., None]
        key = k[:, i, :, :, None]
        b = beta[:, i, :, None].float()
        error = v[:, i].float() - (S * key).sum(-2)
        correction = b * error
        S = S + key * correction.unsqueeze(-2)
        outputs.append((q[:, i, :, :, None] * S).sum(-2) * q.shape[-1] ** -0.5)
        residuals.append(
            correction.detach().to(v.dtype).float()
            * b.detach()
            / (b.detach().square() + cfg.residual_damping)
        )
    state["kda"] = S
    r = torch.stack(residuals, 1).to(v.dtype)
    return torch.stack(outputs, 1).to(v.dtype), v + (r - v.detach())


def local_attention(q, k, v, g, beta, A_log, dt_bias, cfg, state, backend):
    if backend == "torch":
        return recurrent_kda(q, k, v, g, beta, A_log, dt_bias, cfg, state)
    from .fla_kda import chunk_kda_with_surprise

    out, final, r = chunk_kda_with_surprise(
        q,
        k,
        v,
        g,
        beta,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=state.get("kda"),
        output_final_state=backend == "stream",
        lower_bound=cfg.min_log_decay,
        beta_eps=cfg.residual_damping,
    )
    if backend == "stream":
        state["kda"] = final
    return out, r
