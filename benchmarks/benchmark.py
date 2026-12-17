"""Synthetic prefill, steady-state decode, and WY forward/backward timings."""

import argparse
from dataclasses import asdict
import json
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from nsd import NSDModel, NSDConfig
from inference.prefill import prefill


def time_calls(fn, device, warmup, repeats):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        fn()
    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repeats):
        t = perf_counter()
        fn()
        sync()
        times.append(1000 * (perf_counter() - t))
    return median(times)


def wy_step(cfg, a, device):
    if device.type != "cuda" or a.backend == "torch":
        raise ValueError("Use CUDA and wy, fast or ultrafast")
    if (cfg.head_dim, cfg.r_dim, cfg.W_mat, cfg.R_mat) != (128, 16, 4, 4):
        raise ValueError("Choose a paper preset")
    from nsd.ops.sparse_wy import chunk_micro_matrix_sdm
    from nsd.ops.sparse_wy_fast import chunk_micro_matrix_sdm_fast
    from nsd.ops.sparse_wy_ultrafast import chunk_micro_matrix_sdm_ultrafast

    wy = {
        "wy": chunk_micro_matrix_sdm,
        "fast": chunk_micro_matrix_sdm_fast,
        "ultrafast": chunk_micro_matrix_sdm_ultrafast,
    }[a.backend]
    shape = (a.batch, cfg.num_mem_groups, a.length)

    def unit(n):
        return (
            F.normalize(torch.randn(*shape, n, device=device), dim=-1).bfloat16().requires_grad_()
        )

    def ids(n):
        start = torch.randint(cfg.pages, (*shape, 1), device=device)
        return ((start + torch.arange(n, device=device)) % cfg.pages).int()

    gate = torch.rand(*shape, device=device) < cfg.keep_ratio
    beta = (torch.rand(*shape, device=device) * cfg.write_scale * gate).bfloat16().requires_grad_()
    args = (
        unit(cfg.r_dim),
        unit(cfg.r_dim),
        ids(cfg.W_mat),
        unit(cfg.W_mat),
        ids(cfg.R_mat),
        unit(cfg.R_mat),
        unit(cfg.head_dim),
        beta,
    )

    def step():
        for x in args:
            x.grad = None
        wy(*args, N_slots=cfg.pages).float().sum().backward()

    return step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str)
    p.add_argument("--device", default="cpu")
    p.add_argument("--mode", choices=["prefill", "decode", "wy"], default="decode")
    p.add_argument("--backend", choices=["torch", "wy", "fast", "ultrafast"], default="torch")
    p.add_argument("--placement", choices=["sparse", "device", "host"], default="sparse")
    p.add_argument("--length", type=int, default=32)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if min(a.batch, a.length, a.repeats) < 1 or a.warmup < 0:
        p.error("Invalid timing dimensions")
    if a.mode != "decode" and a.placement != "sparse":
        p.error("Placement applies only to decode")
    if a.mode == "decode" and a.backend != "torch":
        p.error("Decode uses recurrent KDA with --placement, not a stateless WY backend")
    cfg = NSDConfig.load(a.config) if a.config else NSDConfig()
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
    torch.manual_seed(a.seed)
    if a.mode == "wy":
        ms = time_calls(wy_step(cfg, a, device), device, a.warmup, a.repeats)
    else:
        with torch.inference_mode():
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
            model = NSDModel(cfg, a.backend).set_precision(dtype).to(device).eval()
            prompt = torch.randint(cfg.vocab_size, (a.batch, a.length), device=device)
            if a.mode == "prefill":

                def step():
                    return model(prompt, last_only=True)

            else:
                logits, state = prefill(model, prompt, placement=a.placement)
                token = logits.argmax(-1, keepdim=True)

                def step():
                    token.copy_(model(token, state=state)[:, 0].argmax(-1, keepdim=True))

            ms = time_calls(step, device, a.warmup, a.repeats)
    tokens = a.batch * (1 if a.mode == "decode" else a.length)
    result = dict(
        mode=a.mode,
        backend=a.backend,
        placement=a.placement,
        batch=a.batch,
        length=a.length,
        median_ms=ms,
        tokens_per_second=tokens * 1000 / ms,
        model=asdict(cfg),
    )
    if device.type == "cuda":
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
