"""Local KDA and the two-table Native Sparse DeltaNet mixer."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from .ops.kda import causal_conv, local_attention
from .ops.memory_read import memory
from .router import PKMRouter


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        return (
            y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps) * self.weight.float()
        ).to(x.dtype)


class KDAMixer(nn.Module):
    def __init__(self, cfg, *, sparse=False):
        super().__init__()
        self.cfg = cfg
        D, H, V = cfg.d_model, cfg.n_heads, cfg.head_dim

        def conv():
            return nn.Conv1d(D, D, cfg.conv_size, groups=D, bias=False)

        self.q_proj = nn.Linear(D, D, bias=False)
        self.k_proj = nn.Linear(D, D, bias=False)
        self.v_proj = nn.Linear(D, D, bias=False)
        self.f_proj = nn.Sequential(nn.Linear(D, V, bias=False), nn.Linear(V, D, bias=False))
        self.b_proj = nn.Linear(D, H, bias=False)
        self.A_log = nn.Parameter(torch.empty(H).uniform_(1.0, 16.0).log())
        self.dt_bias = nn.Parameter(torch.zeros(D))
        self.q_conv1d, self.k_conv1d, self.v_conv1d = conv(), conv(), conv()
        gate = nn.Sequential(nn.Linear(D, V, bias=False), nn.Linear(V, D))
        if sparse:
            self.g_out_proj = gate
        else:
            self.g_proj = gate
        self.o_norm = RMSNorm(V, cfg.norm_eps)
        self.o_proj = nn.Linear(D, D, bias=False)

    def local(self, x, state, backend):
        c = self.cfg

        def heads(t):
            return t.unflatten(-1, (c.n_heads, c.head_dim)).contiguous()

        q = heads(causal_conv(self.q_conv1d, self.q_proj(x), state, "q"))
        k = heads(causal_conv(self.k_conv1d, self.k_proj(x), state, "k"))
        v = heads(causal_conv(self.v_conv1d, self.v_proj(x), state, "v"))
        beta = 2.0 * self.b_proj(x).sigmoid()
        return local_attention(
            q, k, v, heads(self.f_proj(x)), beta, self.A_log, self.dt_bias, c, state, backend
        )

    def output(self, y, gate):
        return self.o_proj(self.o_norm(y).flatten(-2) * gate.sigmoid())

    def forward(self, x, state, backend):
        y, _ = self.local(x, state, backend)
        return self.output(y, self.g_proj(x)), x.new_zeros((), dtype=torch.float32)


class NSDMixer(KDAMixer):
    def __init__(self, cfg):
        super().__init__(cfg, sparse=True)
        D, G, H, V = cfg.d_model, cfg.num_mem_groups, cfg.n_heads, cfg.head_dim
        self.mem_conv = nn.Conv1d(D, D, cfg.conv_size, groups=D, bias=False)
        self.ctx_norm = RMSNorm(D, cfg.memory_eps)
        self.key_self_mix = nn.Parameter(torch.zeros(1, 1, D))
        self.M0 = nn.Parameter(torch.empty(G, cfg.pages, cfg.r_dim, V))
        nn.init.normal_(self.M0, std=0.08 / math.sqrt(cfg.r_dim))
        self.tag_dyn_proj = nn.Linear(D, G * cfg.tag_dim, bias=False)
        self.pkm_dyn = PKMRouter(
            G,
            cfg.k1,
            cfg.k2,
            cfg.tag_dim,
            cfg.W_mat,
            temperature=cfg.router_temperature,
            candidate_floor=cfg.candidate_floor,
            aux_loss_weight=cfg.balance_weight,
        )
        self.loc_dyn_proj = nn.Linear(D, G * cfg.r_dim, bias=False)
        self.q_loc_dyn_delta = nn.Linear(D, G * cfg.r_dim, bias=False)
        self.r_to_slow = nn.Linear(D, G * V, bias=False)
        self.v_slow_proj = nn.Linear(D, G * V, bias=False)
        self.beta_s_proj = nn.Linear(D, G)
        self.w_surp = nn.Parameter(torch.full((1, G, 1), 0.5413))
        self.sem_surp_proj = nn.Linear(D, G, bias=False)
        self.register_buffer("surp_tau", torch.zeros(G))
        self.register_buffer("surp_mag_mean", torch.zeros(G))
        self.register_buffer("surp_mag_std", torch.ones(G))
        self.register_buffer("surp_tau_inited", torch.zeros(1, dtype=torch.uint8))
        self._stats = None
        self.param_norm = RMSNorm(G * V, cfg.memory_eps)
        self.sparse_norm = RMSNorm(G * V, cfg.memory_eps)
        self.param_up = nn.Linear(G * V, D, bias=False)
        self.sparse_up = nn.Linear(G * V, D, bias=False)
        self.g_param_proj = nn.Linear(D, H)
        self.g_sparse_proj = nn.Linear(D, H)
        self.shadow_raw = nn.Parameter(torch.full((1, 1, H), 0.5413))

    def route(self, x, state):
        cfg = self.cfg
        xc = causal_conv(self.mem_conv, x, state, "mem")
        first = state.get("prev", 0.5 * xc[:, :1].detach())
        previous = torch.cat([first, xc[:, :-1]], dim=1)
        state["prev"] = xc[:, -1:].clone()
        key = self.ctx_norm(previous + self.key_self_mix.tanh().to(x.dtype) * xc)
        query = self.ctx_norm(xc)

        def group(z):
            return z.unflatten(-1, (cfg.num_mem_groups, -1))

        def direction(z):
            return F.normalize(group(z).float(), dim=-1, eps=1e-3).to(x.dtype).transpose(1, 2)

        iw, gw, aux = self.pkm_dyn(group(self.tag_dyn_proj(key)), topk=cfg.W_mat)
        ir, gr, _ = self.pkm_dyn(group(self.tag_dyn_proj(query)), topk=cfg.R_mat, return_aux=False)
        k = direction(self.loc_dyn_proj(key))
        q = direction(self.loc_dyn_proj(query) + cfg.query_delta * self.q_loc_dyn_delta(query))
        return (
            k,
            q,
            iw.transpose(1, 2),
            gw.transpose(1, 2),
            ir.transpose(1, 2),
            gr.transpose(1, 2),
        ), aux

    def target(self, x, residual):
        c = self.cfg
        part = self.r_to_slow(residual.flatten(-2))

        def group(t):
            return t.unflatten(-1, (c.num_mem_groups, c.head_dim)).transpose(1, 2)

        mag = (group(part.detach()).float().square().sum(-1) + 1e-8).sqrt() / math.sqrt(c.head_dim)
        z = (mag - self.surp_mag_mean[:, None]) / self.surp_mag_std[:, None].clamp_min(1e-5)
        score = F.softplus(self.w_surp.float()).clamp_max(8) * z.clamp(-6, 12)
        score = score + 2 * torch.tanh(0.5 * self.sem_surp_proj(x).transpose(1, 2).float())
        gate = F.relu(2 * ((score - self.surp_tau[:, None]) / c.surp_gate_temp).sigmoid() - 1)
        if c.keep_ratio == 1:
            gate = score.sigmoid()
        if self.training and torch.is_grad_enabled():
            self.collect_stats(mag, gate)
        beta = c.write_scale * self.beta_s_proj(x).transpose(1, 2).float().sigmoid() * gate
        return group(part + self.v_slow_proj(x)), beta.to(x.dtype)

    @torch.no_grad()
    def collect_stats(self, mag, gate):
        values = mag.transpose(0, 1).flatten(1)
        count = values.new_full((values.shape[0],), values.size(1))
        quantile = torch.zeros_like(count)
        if not self.surp_tau_inited.item():
            quantile = torch.quantile(values, 1 - self.cfg.keep_ratio, dim=-1)
        stats = torch.stack(
            [values.sum(1), values.square().sum(1), (gate > 0).sum((0, 2)), count, quantile * count]
        )
        self._stats = stats if self._stats is None else self._stats + stats

    @torch.no_grad()
    def update_gate(self):
        if self._stats is None:
            return
        stats, self._stats = self._stats, None
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(stats)
        mean, sq, rate, _, quantile = stats / stats[3]
        std = (sq - mean.square()).clamp_min(1e-10).sqrt()
        if not self.surp_tau_inited.item():
            self.surp_mag_mean.copy_(mean)
            self.surp_mag_std.copy_(std)
            weight = F.softplus(self.w_surp.float()).flatten().clamp_max(8)
            self.surp_tau.copy_((weight * (quantile - mean) / std).clamp(-10, 10))
            self.surp_tau_inited.fill_(1)
        else:
            self.surp_mag_mean.lerp_(mean, self.cfg.stats_rate)
            self.surp_mag_std.lerp_(std, self.cfg.stats_rate)
            self.surp_tau.add_(self.cfg.surp_tau_lr * (rate - self.cfg.keep_ratio)).clamp_(-10, 10)

    def forward(self, x, state, backend):
        local, residual = self.local(x, state, backend)
        route, aux = self.route(x, state)
        v, beta = self.target(x, residual)
        dynamic, static = memory(self.M0, *route, v, beta, state, backend)

        def up(y, norm, proj):
            return proj(norm(y.transpose(1, 2).flatten(-2))).view_as(local)

        num = ((dynamic.detach().float().square().sum((1, 3)) + 1e-8).sqrt() - 1e-4).clamp_min(0)
        den = (static.detach().float().square().sum((1, 3)) + 1e-6).sqrt() + 0.1
        bias = F.softplus(self.shadow_raw.float()) * (num / den).unsqueeze(-1)
        g1 = (self.g_param_proj(x).float() - bias).sigmoid().to(x.dtype).unsqueeze(-1)
        g2 = self.g_sparse_proj(x).sigmoid().unsqueeze(-1)
        y = (
            local
            + g1 * up(static, self.param_norm, self.param_up)
            + g2 * up(dynamic, self.sparse_norm, self.sparse_up)
        )
        return self.output(y, self.g_out_proj(x)), aux
