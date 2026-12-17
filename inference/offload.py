"""Direct FP32 session updates on device or CUDA-mapped pinned host memory."""

import ctypes
from ctypes.util import find_library

import torch
import triton
import triton.language as tl


def _device_pointer(pinned):
    if not pinned.is_pinned() or not pinned.is_contiguous():
        raise ValueError("Requires a contiguous pinned allocation")
    names = [
        find_library("cudart"),
        "libcudart.so",
        f"libcudart.so.{torch.version.cuda.split('.')[0]}",
    ]
    for name in filter(None, names):
        try:
            runtime = ctypes.CDLL(name)
            get_ptr = runtime.cudaHostGetDevicePointer
        except (OSError, AttributeError):
            continue
        pointer = ctypes.c_void_p()
        status = get_ptr(
            ctypes.byref(pointer), ctypes.c_void_p(pinned.data_ptr()), ctypes.c_uint(0)
        )
        if status == 0 and pointer.value:
            return pointer.value
    raise RuntimeError(
        "Cannot map host memory. Check CUDA UVA support and the CUDA runtime library."
    )


@triton.jit
def _update(
    P,
    K,
    V,
    B,
    I,
    W,
    N: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    COUNT: tl.constexpr,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    RAW: tl.constexpr,
):
    # One program owns all pages for a group and a disjoint value tile.
    group = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    beta = tl.load(B + group).to(tl.float32)
    if beta > 0:
        row = tl.arange(0, ROWS)
        active = row < COUNT * R
        idx = group * COUNT + row // R
        slot = group.to(tl.int64) * N + tl.load(I + idx, active, 0)
        z = tl.load(K + group * R + row % R).to(tl.float32) * tl.load(W + idx, active, 0.0).to(
            tl.float32
        )
        if RAW:
            page = tl.cast(P, tl.pointer_type(tl.float32))
        else:
            page = P
        ptr = page + (slot * R + row % R)[:, None] * D + col[None, :]
        mask = active[:, None] & (col[None, :] < D)
        old = tl.load(ptr, mask, 0.0).to(tl.float32)
        pred = tl.sum(z[:, None] * old, 0)
        err = tl.load(V + group * D + col, col < D, 0.0).to(tl.float32) - pred
        tl.store(ptr, old + z[:, None] * (beta * err)[None, :], mask)


@triton.jit
def _read(
    P,
    Q,
    I,
    W,
    O,
    N: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    COUNT: tl.constexpr,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    SHARED: tl.constexpr,
    RAW: tl.constexpr,
):
    group = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    row = tl.arange(0, ROWS)
    active = row < COUNT * R
    idx = group * COUNT + row // R
    owner = group % G if SHARED else group
    slot = owner.to(tl.int64) * N + tl.load(I + idx, active, 0)
    z = tl.load(Q + group * R + row % R).to(tl.float32) * tl.load(W + idx, active, 0.0).to(
        tl.float32
    )
    if RAW:
        page = tl.cast(P, tl.pointer_type(tl.float32))
    else:
        page = P
    ptr = page + (slot * R + row % R)[:, None] * D + col[None, :]
    old = tl.load(ptr, active[:, None] & (col[None, :] < D), 0.0).to(tl.float32)
    tl.store(O + group * D + col, tl.sum(old * z[:, None], 0), col < D)


def _step(table, shared, k, q, iw, gw, ir, gr, v, beta, raw=False, tile=16):
    g, n, r, d = shared.shape
    w, u = iw.shape[-1], ir.shape[-1]
    out, static = torch.empty_like(v), torch.empty_like(v)
    grid = (v.shape[0] * g, triton.cdiv(d, tile))
    _update[grid](
        table, k, v, beta, iw, gw, n, r, d, w, triton.next_power_of_2(w * r), tile, raw, num_warps=2
    )
    for source, dest, is_static in ((table, out, False), (shared, static, True)):
        _read[grid](
            source,
            q,
            ir,
            gr,
            dest,
            n,
            r,
            d,
            g,
            u,
            triton.next_power_of_2(u * r),
            tile,
            is_static,
            raw and not is_static,
            num_warps=2,
        )
    return out, static


def mapped_pages(shared, k, q, iw, gw, ir, gr, v, beta, state):
    if torch.is_grad_enabled() or not v.is_cuda:
        raise RuntimeError("Mapped decoding requires CUDA inference mode")
    host = state["placement"] == "host"
    with torch.cuda.device(v.device):
        if "table" not in state:
            shape = (len(v), *shared.shape)
            if host:
                table = torch.zeros(shape, dtype=torch.float32, device="cpu", pin_memory=True)
                state["pointer"] = _device_pointer(table)
            else:
                table = torch.zeros(shape, dtype=torch.float32, device=v.device)
            state["table"] = table
        table = state["pointer"] if host else state["table"]
        out, static = [], []
        try:
            for t in range(v.size(2)):
                args = [z[:, :, t].contiguous() for z in (k, q, iw, gw, ir, gr, v, beta)]
                y, y0 = _step(table, shared, *args, raw=host)
                out.append(y)
                static.append(y0)
        finally:
            # The allocator cannot track a raw UVA address passed to Triton.
            if host:
                torch.cuda.current_stream().synchronize()
        return torch.stack(out, 2), torch.stack(static, 2)
