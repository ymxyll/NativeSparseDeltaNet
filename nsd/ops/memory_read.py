"""Page operations. Indices have shape [batch, groups, time, topk]."""

import torch


def read_shared(table, q, indices, weights):
    """Read a shared table, without copying it for each batch element."""
    group = torch.arange(table.shape[0], device=q.device)[None, :, None, None]
    selected = table[group, indices.long()]
    return torch.einsum("bgtkrv,bgtr,bgtk->bgtv", selected, q, weights)


def correct(selected, local, weights, value, beta):
    """Joint prediction on the old pages followed by one shared correction."""
    z = weights[..., None] * local[..., None, :]
    error = value - (selected * z[..., None]).sum((-3, -2))
    return selected + z[..., None] * (beta[..., None] * error)[..., None, None, :]


def recurrent_pages(k, q, iw, gw, ir, gr, v, beta, state):
    """Differentiable sparse reference. Only touched pages need storage.

    Each batch/group has its own address space. Rebinding a dict entry preserves
    older tensors for backward. Unwritten reads never allocate a page.
    """
    B, G, T, R = k.shape
    dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
    store = state.setdefault("pages", {})
    zero = v.new_zeros(R, v.size(-1), dtype=dtype)
    write_ids = iw.permute(2, 0, 1, 3).tolist()
    read_ids = ir.permute(2, 0, 1, 3).tolist()
    active = beta.permute(2, 0, 1).detach().ne(0).tolist()

    def keys(ids):
        return [(b, g, slot) for b in range(B) for g in range(G) for slot in ids[b][g]]

    def lookup(addresses):
        return torch.stack([store.get(key, zero) for key in addresses]).view(
            B, G, -1, R, v.size(-1)
        )

    outputs = []
    for t in range(T):
        writes = keys(write_ids[t])
        new = correct(
            lookup(writes),
            k[:, :, t].to(dtype),
            gw[:, :, t].to(dtype),
            v[:, :, t].to(dtype),
            beta[:, :, t].to(dtype),
        )
        for address, page in zip(writes, new.flatten(0, 2).unbind()):
            b, g, _ = address
            if active[t][b][g] or torch.is_grad_enabled():
                store[address] = page.clone()
        pages = lookup(keys(read_ids[t]))
        z = gr[:, :, t, :, None].to(dtype) * q[:, :, t, None, :].to(dtype)
        outputs.append((pages * z[..., None]).sum((-3, -2)))
    return torch.stack(outputs, 2).to(v.dtype)


def memory(table, k, q, iw, gw, ir, gr, v, beta, state, backend):
    if backend == "torch":
        if state.get("placement") in ("host", "device"):
            from inference.offload import mapped_pages

            return mapped_pages(table, k, q, iw, gw, ir, gr, v, beta, state)
        return recurrent_pages(k, q, iw, gw, ir, gr, v, beta, state), read_shared(table, q, ir, gr)
    if backend == "stream":
        from .streaming import run_streaming_wy_inplace
        from .sparse_wy import readonly_pkm_memory_read

        if "table" not in state:
            state["table"] = v.new_zeros(len(v), *table.shape, dtype=torch.float32)
        args = [a.contiguous() for a in (k, q, iw, gw, ir, gr, v, beta)]
        y = run_streaming_wy_inplace(*args, table.size(1), state["table"])
        return y, readonly_pkm_memory_read(table, args[1], args[4], args[5])
    if backend == "ultrafast":
        from .sparse_wy_ultrafast import (
            chunk_micro_matrix_sdm_ultrafast as wy,
            readonly_pkm_memory_read_ultrafast as read,
        )
    else:
        from .sparse_wy import readonly_pkm_memory_read as read

        if backend == "fast":
            from .sparse_wy_fast import chunk_micro_matrix_sdm_fast as wy
        else:
            from .sparse_wy import chunk_micro_matrix_sdm as wy
    args = [a.contiguous() for a in (k, q, iw, gw, ir, gr, v, beta)]
    return wy(*args, N_slots=table.size(1)), read(table.contiguous(), args[1], args[4], args[5])
