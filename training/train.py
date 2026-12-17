"""Single-process or torchrun training on a local, pretokenized stream."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from nsd import NSDConfig, NSDModel
from .data import open_tokens, sample
from .optimizer import MasterAdamW, get_lr


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--tokens", type=Path)
    data.add_argument("--synthetic", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--backend", choices=["torch", "wy", "fast", "ultrafast"], default="torch")
    p.add_argument("--bf16", action="store_true")
    p.add_argument(
        "--save", type=Path, help="Optional local .pt output, including final model parameters"
    )
    p.add_argument("--init-from", type=Path, help="Start from weights with a fresh optimizer")
    p.add_argument("--log-every", type=int, default=1)
    defaults = dict(
        steps=1,
        seq_len=16,
        microbatch=1,
        global_batch=1,
        seed=42,
        warmup_steps=0,
        lr=0.001,
        min_lr_ratio=0.1,
        weight_decay=0.1,
        m0_lr_mult=1.5,
        max_norm=1.0,
    )
    for key, val in defaults.items():
        p.add_argument("--" + key.replace("_", "-"), type=type(val))
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    training = config.get("training", {})
    if extra := training.keys() - defaults.keys():
        p.error(f"Unknown training settings {sorted(extra)}")
    for key, default in defaults.items():
        if getattr(a, key) is None:
            setattr(a, key, training.get(key, default))
        value = getattr(a, key)
        if type(default) is int and type(value) is not int:
            p.error(f"{key} must be an integer")
        if type(value) not in (int, float) or not math.isfinite(value):
            p.error(f"{key} must be a finite number")
    if a.warmup_steps < 0 or not 0 <= a.min_lr_ratio <= 1 or min(a.weight_decay, a.m0_lr_mult) < 0:
        p.error("Invalid optimizer or learning rate schedule settings")
    if min(a.log_every, a.steps, a.seq_len, a.global_batch, a.microbatch, a.lr, a.max_norm) <= 0:
        p.error("Training sizes, learning rate, log interval and max norm must be positive")
    if a.save and (a.save.suffix != ".pt" or a.save.exists()):
        p.error("--save requires a new .pt file")
    return a, NSDConfig.from_dict(config)


def run(a, cfg, device, rank, world):
    if a.global_batch % (world * a.microbatch):
        raise ValueError("global_batch must be divisible by world size * microbatch")
    accum = a.global_batch // (world * a.microbatch)
    tokens = open_tokens(a.tokens) if a.tokens else None
    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed + rank)
    dtype = torch.bfloat16 if a.bf16 else torch.float32
    if a.init_from:
        m = NSDModel.from_checkpoint(a.init_from, device, dtype, a.backend)
        if m.cfg != cfg:
            raise ValueError("Checkpoint and requested architectures differ")
    else:
        m = NSDModel(cfg, a.backend).set_precision(dtype).to(device)
    m.train()
    model = DistributedDataParallel(m, broadcast_buffers=False) if world > 1 else m
    optim = MasterAdamW(m, a.lr, a.weight_decay, a.m0_lr_mult, rank, world)
    for step in range(1, a.steps + 1):
        optim.zero_grad()
        metrics = torch.zeros(2, device=device)
        for i in range(accum):
            x, y = sample(tokens, a.microbatch, a.seq_len, cfg.vocab_size, rng, device)
            with model.no_sync() if world > 1 and i + 1 < accum else nullcontext():
                ce, aux = model(x, labels=y)
                ((ce + aux) / accum).backward()
            metrics += torch.stack((ce.detach(), aux.detach())) / accum
        lr = get_lr(step, a.steps, a.warmup_steps, a.lr, a.min_lr_ratio)
        grad_norm = optim.step_with_lr(lr, a.max_norm)
        m.update_gates()
        if step % a.log_every == 0 or step == a.steps:
            if world > 1:
                dist.all_reduce(metrics)
            if rank == 0:
                print(
                    json.dumps(
                        dict(
                            step=step,
                            ce=float(metrics[0] / world),
                            aux=float(metrics[1] / world),
                            lr=lr,
                            grad_norm=grad_norm.item(),
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
    if rank == 0 and a.save:
        a.save.parent.mkdir(parents=True, exist_ok=True)
        with a.save.open("xb") as f:
            torch.save({"config": asdict(cfg), "model": m.state_dict(), "step": a.steps}, f)


def main():
    a, cfg = args()
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    device = torch.device(a.device)
    if device.type == "cuda":
        if world > 1 or device.index is None:
            device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(a, cfg, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
