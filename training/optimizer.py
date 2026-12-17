import math
import torch
import torch.distributed as dist


def get_lr(
    step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr_ratio: float = 0.1
) -> float:
    if step <= warmup_steps:
        return peak_lr * step / max(warmup_steps, 1)
    frac = min(1.0, max(0.0, (step - warmup_steps) / max(total_steps - warmup_steps, 1)))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * frac)))


class MasterAdamW:
    """FP32 master-weight Fused AdamW over BF16 live model parameters with ZeRO-1 sharding.

    When `sharded=True` and `world > 1`, partitions FP32 masters and Adam (m, v) states
    across ranks by parameter count. Gradients are clipped using a global norm
    before updated weights are gathered in separate BF16 and FP32 buffers.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        peak_lr: float,
        weight_decay: float = 0.1,
        m0_lr_mult: float = 1.5,
        rank: int = 0,
        world: int = 1,
        sharded: bool = True,
    ) -> None:
        self.named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.rank = rank
        self.world = world
        self.sharded = bool(sharded and world > 1)

        # Deterministic greedy bin-packing by numel across ranks (balances large .M0 tensors evenly!)
        if self.sharded:
            shard_numels = [0] * world
            self.owner_of = []
            for _, p in self.named:
                owner = min(range(world), key=lambda r: shard_numels[r])
                self.owner_of.append(owner)
                shard_numels[owner] += p.numel()
        else:
            self.owner_of = [rank] * len(self.named)

        self.local_indices = [i for i, ow in enumerate(self.owner_of) if ow == rank]
        self.local_named = [self.named[i] for i in self.local_indices]
        self.masters = [torch.nn.Parameter(p.detach().float().clone()) for _, p in self.local_named]

        decay_masters = []
        nodecay_masters = []
        m0_masters = []
        for (name, p), m in zip(self.local_named, self.masters):
            if name.endswith(".M0"):
                m0_masters.append(m)
                continue
            is_no_decay = (
                getattr(p, "_no_weight_decay", False)
                or name.endswith(("w_surp", "shadow_raw", "key_self_mix"))
                or p.ndim < 2
                or name.endswith(".bias")
                or "norm" in name.lower()
                or "c_row" in name
                or "c_col" in name
            )
            if is_no_decay:
                nodecay_masters.append(m)
            else:
                decay_masters.append(m)
        groups = []
        if decay_masters:
            groups.append({"params": decay_masters, "weight_decay": weight_decay, "lr_mult": 1.0})
        if nodecay_masters:
            groups.append({"params": nodecay_masters, "weight_decay": 0.0, "lr_mult": 1.0})
        if m0_masters:
            groups.append({"params": m0_masters, "weight_decay": 0.0, "lr_mult": m0_lr_mult})
        self.optimizer = (
            torch.optim.AdamW(
                groups, lr=peak_lr, betas=(0.9, 0.95), eps=1e-8, fused=self.named[0][1].is_cuda
            )
            if groups
            else None
        )

        # Pre-allocate packed flat all_gather buffers per dtype for fast NVLink weight sync
        self._sync_buckets = []
        if self.sharded:
            device = self.named[0][1].device
            for dt in (torch.bfloat16, torch.float32):
                per_rank_ps = [[] for _ in range(world)]
                for idx, (_, p) in enumerate(self.named):
                    if p.dtype == dt:
                        per_rank_ps[self.owner_of[idx]].append(p)
                per_rank_numels = [sum(p.numel() for p in ps) for ps in per_rank_ps]
                max_n = max(per_rank_numels) if per_rank_numels else 0
                if max_n > 0:
                    send_buf = torch.zeros(max_n, device=device, dtype=dt)
                    recv_buf = torch.zeros(world * max_n, device=device, dtype=dt)
                    self._sync_buckets.append(
                        (dt, per_rank_ps, per_rank_numels, max_n, send_buf, recv_buf)
                    )

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, p in self.named:
            p.grad = None
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=set_to_none)

    def step_with_lr(self, lr: float, max_norm: float = 1.0) -> torch.Tensor:
        if self.optimizer is not None:
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr * pg.get("lr_mult", 1.0)

        device = self.named[0][1].device
        local_sq = torch.zeros(1, device=device, dtype=torch.float64)
        for (_, p), m in zip(self.local_named, self.masters):
            if p.grad is not None:
                m.grad = p.grad.float()
                local_sq += torch.linalg.vector_norm(m.grad).double().square()
            else:
                m.grad = torch.zeros_like(m)

        # Free non-owned gradients early
        if self.sharded:
            for i, (_, p) in enumerate(self.named):
                if self.owner_of[i] != self.rank:
                    p.grad = None
            dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)

        total_norm = local_sq.sqrt().float().squeeze(0)
        clip_coef = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
        if self.masters:
            # Apply clip_coef unconditionally (no GPU->CPU sync branch!)
            grads_list = [m.grad for m in self.masters if m.grad is not None]
            if grads_list:
                torch._foreach_mul_(grads_list, clip_coef)

        if self.optimizer is not None:
            self.optimizer.step()

        with torch.no_grad():
            for (_, p), m in zip(self.local_named, self.masters):
                p.copy_(m)

            if self.sharded:
                for (
                    _dt,
                    per_rank_ps,
                    per_rank_numels,
                    max_n,
                    send_buf,
                    recv_buf,
                ) in self._sync_buckets:
                    off = 0
                    for p in per_rank_ps[self.rank]:
                        n = p.numel()
                        send_buf[off : off + n].copy_(p.view(-1))
                        off += n
                    dist.all_gather_into_tensor(recv_buf, send_buf)
                    for r in range(self.world):
                        if r == self.rank or per_rank_numels[r] == 0:
                            continue
                        base = r * max_n
                        off = 0
                        for p in per_rank_ps[r]:
                            n = p.numel()
                            p.view(-1).copy_(recv_buf[base + off : base + off + n])
                            off += n

        return total_norm

    def state_dict(self) -> dict:
        return {
            "sharded": self.sharded,
            "rank": self.rank,
            "world": self.world,
            "names": [n for n, _ in self.local_named],
            "masters": [m.detach().cpu() for m in self.masters],
            "optimizer": self.optimizer.state_dict() if self.optimizer is not None else None,
        }

    def load_state_dict(self, state: dict) -> None:
        assert state["names"] == [
            n for n, _ in self.local_named
        ], "MasterAdamW parameter list mismatch"
        with torch.no_grad():
            for m, src in zip(self.masters, state["masters"]):
                m.copy_(src)
        if self.optimizer is not None and state["optimizer"] is not None:
            self.optimizer.load_state_dict(state["optimizer"])
