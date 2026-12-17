"""Decoder-only language model with explicit, request-local state."""

from dataclasses import dataclass
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn

from .configuration import NSDConfig
from .layers import KDAMixer, NSDMixer, RMSNorm


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_up = nn.Linear(cfg.d_model, 2 * cfg.inter_dim, bias=False)
        self.down = nn.Linear(cfg.inter_dim, cfg.d_model, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, -1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        cls = NSDMixer if (index + 1) % cfg.nsd_every == 0 else KDAMixer
        self.mixer = cls(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x, state, backend):
        y, aux = self.mixer(self.norm1(x), state, backend)
        x = x + y
        return x + self.mlp(self.norm2(x)), aux


@dataclass
class Session:
    owner: object
    layers: list[dict]
    batch_size: int
    length: int = 0


class NSDModel(nn.Module):
    def __init__(self, cfg: NSDConfig, backend="torch"):
        super().__init__()
        if backend not in ("torch", "wy", "fast", "ultrafast"):
            raise ValueError(f"Unknown backend: {backend}")
        self.cfg = cfg
        self.backend = backend
        self._owner = object()
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed.weight
        self.reset_weights()

    def reset_weights(self):
        c = self.cfg
        biases = {"g_param_proj": -1.0, "g_sparse_proj": -0.5}
        for name, mod in self.named_modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                std = c.init_std
                if name.endswith((".o_proj", ".down")):
                    std /= (2 * c.n_layers) ** 0.5
                elif name.endswith((".param_up", ".sparse_up")):
                    std = c.readout_std
                if name.endswith(("_delta", ".sem_surp_proj")):
                    nn.init.zeros_(mod.weight)
                else:
                    nn.init.normal_(mod.weight, std=std)
                if getattr(mod, "bias", None) is not None:
                    nn.init.constant_(mod.bias, biases.get(name.split(".")[-1], 0.0))

    def new_session(self, batch_size, placement="sparse"):
        if placement not in ("sparse", "host", "device") or batch_size <= 0:
            raise ValueError("Select sparse, host or device storage and a positive batch size")
        if placement != "sparse" and not self.embed.weight.is_cuda:
            raise ValueError("Mapped host and device tables require CUDA")
        return Session(self._owner, [dict(placement=placement) for _ in self.layers], batch_size)

    def update_gates(self):
        for block in self.layers:
            if isinstance(block.mixer, NSDMixer):
                block.mixer.update_gate()

    def forward(self, input_ids, *, state=None, labels=None, last_only=False):
        if input_ids.ndim != 2 or input_ids.numel() == 0:
            raise ValueError("input_ids must be nonempty [batch, time]")
        if labels is not None and (
            last_only or input_ids.shape != labels.shape or state is not None
        ):
            raise ValueError("Provide one shifted label per token in stateless mode")
        backend = self.backend
        if state is not None:
            if self.training or torch.is_grad_enabled():
                raise RuntimeError("Streaming requires eval() and torch.no_grad()")
            if state.owner is not self._owner or state.batch_size != len(input_ids):
                raise ValueError("Session belongs to a different model or batch size")
            backend = (
                "stream"
                if (
                    self.backend != "torch"
                    and state.layers[0]["placement"] == "device"
                    and input_ids.shape[1] > 1
                )
                else "torch"
            )
        if backend != "torch":
            c = self.cfg
            if not input_ids.is_cuda or self.embed.weight.dtype != torch.bfloat16:
                raise ValueError("Fused backends require CUDA and bfloat16 weights")
            if (c.head_dim, c.r_dim, c.W_mat, c.R_mat) != (128, 16, 4, 4):
                raise ValueError("Use paper head/page dimensions (128,16,4,4) or backend=torch")
        x = self.embed(input_ids)
        aux = x.new_zeros((), dtype=torch.float32)
        for i, block in enumerate(self.layers):
            x, a = block(x, {} if state is None else state.layers[i], backend)
            aux = aux + a
        if state is not None:
            state.length += input_ids.shape[1]
        h = self.final_norm(x[:, -1:] if last_only else x)
        if labels is None:
            return self.lm_head(h)
        if backend == "torch":
            loss = F.cross_entropy(self.lm_head(h).flatten(0, 1).float(), labels.flatten())
        else:
            from fla.modules import FusedLinearCrossEntropyLoss

            loss = FusedLinearCrossEntropyLoss()(
                h.flatten(0, 1), labels.flatten(), self.lm_head.weight
            )
        return loss, aux / len(self.layers)

    def set_precision(self, dtype):
        """Preserve sensitive gate parameters and statistics at FP32."""
        for name, p in self.named_parameters():
            sensitive = name.endswith(
                ("A_log", "dt_bias", "log_temp", "w_surp", "shadow_raw", "key_self_mix")
            )
            p.data = p.data.to(torch.float32 if sensitive else dtype)
        for buf in self.buffers():
            if buf.is_floating_point():
                buf.data = buf.data.float()
        return self

    @classmethod
    def from_checkpoint(cls, path, device="cpu", dtype=torch.float32, backend="torch"):
        ckpt = torch.load(Path(path), map_location="cpu", mmap=True, weights_only=True)
        cfg = NSDConfig.from_dict(ckpt["config"])
        with torch.device("meta"):
            model = cls(cfg, backend)
        model.load_state_dict(ckpt["model"], strict=True, assign=True)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.embed.weight
        model.set_precision(dtype).to(device)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.embed.weight
        return model.eval()
