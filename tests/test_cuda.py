"""Hardware checks for users with CUDA, Triton and compatible FLA kernels."""

import os

import pytest
import torch

from nsd import NSDModel, NSDConfig
from inference.prefill import prefill

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1",
    reason="Requires a native CUDA device",
)


def gpu_model(backend):
    torch.manual_seed(7)
    cfg = NSDConfig(
        d_model=256,
        head_dim=128,
        n_heads=2,
        n_layers=1,
        nsd_every=1,
        k1=8,
        k2=8,
        r_dim=16,
        W_mat=4,
        R_mat=4,
        tag_dim=64,
    )
    return NSDModel(cfg, backend).set_precision(torch.bfloat16).cuda()


@pytest.mark.parametrize("backend", ["wy", "fast", "ultrafast"])
def test_cuda_wy_gradient_and_logits(backend):
    pytest.importorskip("fla")
    model = gpu_model(backend)
    ids = torch.randint(128, (1, 65), device="cuda")
    x, y = ids[:, :-1], ids[:, 1:]
    loss, aux = model(x, labels=y)
    (loss + aux).backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    model.eval()
    with torch.no_grad():
        fused = model(x).float()
        model.backend = "torch"
        ref = model(x).float()
        torch.testing.assert_close(fused, ref, rtol=0.05, atol=0.05)


@torch.inference_mode()
def test_host_device_read_after_write():
    pytest.importorskip("triton")
    m = gpu_model("torch").eval()
    ids = torch.randint(128, (2, 13), device="cuda")
    device, state = prefill(m, ids, 5, "device")
    host, hstate = prefill(m, ids, 5, "host")
    torch.testing.assert_close(device, host, atol=0, rtol=0)
    torch.testing.assert_close(
        state.layers[-1]["table"].cpu(), hstate.layers[-1]["table"], rtol=0, atol=0
    )
    ref, _ = prefill(m, ids, 5)
    torch.testing.assert_close(device, ref, atol=0.025, rtol=0.025)


@torch.inference_mode()
def test_wy_streaming():
    pytest.importorskip("fla")
    m = gpu_model("fast").eval()
    x = torch.randint(128, (1, 128), device="cuda")
    one = m(x, last_only=True)
    split, state = prefill(m, x, 64, "device")
    torch.testing.assert_close(one[:, 0], split, atol=0.05, rtol=0.05)
    assert state.length == 128
