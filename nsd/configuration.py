"""Shape and algorithm parameters shared by training, prefill and decoding."""

from dataclasses import dataclass, fields
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class NSDConfig:
    # Defaults are intentionally small enough for a CPU smoke test.
    vocab_size: int = 128
    n_layers: int = 4
    d_model: int = 32
    n_heads: int = 4
    head_dim: int = 8
    inter_dim: int = 64
    nsd_every: int = 4
    num_mem_groups: int = 2
    k1: int = 4
    k2: int = 4
    r_dim: int = 4
    W_mat: int = 2
    R_mat: int = 2
    tag_dim: int = 8
    keep_ratio: float = 0.20
    tie_word_embeddings: bool = True
    norm_eps: float = 1e-5
    memory_eps: float = 1e-2
    surp_tau_lr: float = 0.1
    surp_gate_temp: float = 0.25
    conv_size: int = 4
    min_log_decay: float = -5.0
    residual_damping: float = 4e-4
    write_scale: float = 1.6
    query_delta: float = 0.25
    router_temperature: float = 4.0
    balance_weight: float = 0.02
    candidate_floor: int = 16
    stats_rate: float = 0.10
    init_std: float = 0.02
    readout_std: float = 0.002

    @property
    def pages(self):
        return self.k1 * self.k2

    def __post_init__(self):
        for field in fields(self):
            x = getattr(self, field.name)
            if field.type is int and (type(x) is not int or x <= 0):
                raise ValueError(f"{field.name} must be a positive integer")
            if field.type is bool and type(x) is not bool:
                raise ValueError(f"{field.name} must be boolean")
            if field.type is float and (type(x) not in (int, float) or not math.isfinite(x)):
                raise ValueError(f"{field.name} must be a finite number")
        if min(self.init_std, self.readout_std) < 0:
            raise ValueError("Initialization standard deviations must be nonnegative")
        if self.d_model != self.n_heads * self.head_dim:
            raise ValueError("d_model must equal n_heads * head_dim")
        if self.tag_dim % 2 or max(self.W_mat, self.R_mat) > self.pages:
            raise ValueError("Use an even tag_dim and select at most k1*k2 pages")
        if self.nsd_every > self.n_layers:
            raise ValueError("At least one NSD layer is required")
        if not 0 < self.keep_ratio <= 1 or not 0 < self.stats_rate <= 1:
            raise ValueError("keep_ratio and stats_rate must be in (0, 1]")
        if self.min_log_decay >= 0 or not 0 < self.write_scale < 2:
            raise ValueError("Use negative log decay and write_scale in (0, 2)")
        if (
            min(
                self.surp_gate_temp,
                self.router_temperature,
                self.residual_damping,
                self.memory_eps,
                self.norm_eps,
            )
            <= 0
            or min(self.surp_tau_lr, self.balance_weight) < 0
        ):
            raise ValueError("Invalid gate, router or normalization parameter")

    @classmethod
    def from_dict(cls, obj):
        data = dict(obj.get("model_config", obj.get("model", obj)))
        if data.get("arch") == "ours_v2":
            # Import only the paper architecture, not experimental variants.
            for key, expected in dict(
                fusion_mode="overlay_fs",
                surprise_mode="dual_relu_steep",
                fast_k_dim=data["head_dim"],
            ).items():
                if data.get(key) != expected:
                    raise ValueError(f"Unsupported legacy checkpoint: {key}")
            if any(
                data.get(k)
                for k in (
                    "disable_m0",
                    "pdm_v22",
                    "l1_swa_window",
                    "pre_hub_swa",
                    "hub_swa_window",
                    "full_attn_layers",
                    "l1_evict_delay",
                )
            ):
                raise ValueError("Unsupported legacy ablation")
            data["nsd_every"] = data["sdm_every_n"]
            data = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**data)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))
