import os

import pytest
import torch

from nsd.ops.memory_read import recurrent_pages, read_shared


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_page_kernels(device):
    pytest.importorskip("triton")
    if device == "cpu" and os.getenv("TRITON_INTERPRET") != "1":
        pytest.skip("Run separately with TRITON_INTERPRET=1")
    if device == "cuda" and (not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1"):
        pytest.skip("Requires native CUDA")
    from inference.offload import _step

    torch.manual_seed(9)
    B, G, T, P, R, V = 2, 3, 4, 7, 3, 10
    shared = torch.randn(G, P, R, V, device=device)
    table = torch.zeros(B, G, P, R, V, device=device)

    def rand(*shape):
        return torch.randn(B, G, T, *shape, device=device)

    iw = rand(P).topk(2).indices.int()
    ir = torch.cat([iw, rand(P).topk(1).indices.int()], -1)
    k, q, gw, gr, v, beta = rand(R), rand(R), rand(2), rand(3), rand(V), rand().sigmoid()
    beta[0, :, 1] = 0
    args = (k, q, iw, gw, ir, gr, v, beta)
    expected = recurrent_pages(*args, {})
    static = read_shared(shared, q, ir, gr)
    for t in range(T):
        out, y = _step(table, shared, *(a[:, :, t].contiguous() for a in args))
        torch.testing.assert_close(out, expected[:, :, t])
        torch.testing.assert_close(y, static[:, :, t])
