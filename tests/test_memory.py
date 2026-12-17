import pytest
import torch
import torch.nn.functional as F
from nsd.ops.memory_read import correct, recurrent_pages
from nsd.ops.kda import recurrent_kda
from nsd import NSDConfig


def test_one_joint_error_and_orthogonal_direction():
    pages = torch.tensor([[[2.0], [8.0]], [[1.0], [9.0]]])
    weights = torch.tensor([0.6, 0.8])
    key = torch.tensor([1.0, 0.0])
    # Joint prediction 2; a perfect match must leave both pages unchanged.
    torch.testing.assert_close(
        correct(pages, key, weights, torch.tensor([2.0]), torch.tensor(1.0)), pages
    )
    updated = correct(pages, key, weights, torch.tensor([7.0]), torch.tensor(1.0))
    torch.testing.assert_close(updated[:, 0, 0], torch.tensor([5.0, 5.0]))
    assert torch.equal(updated[:, 1], pages[:, 1])


@torch.no_grad()
def test_read_after_write_and_zero_gate():
    state = {}
    x = torch.ones(1, 1, 3, 1)
    idx = torch.tensor([[[[2], [2], [0]]]])
    target = torch.tensor([[[[9.0], [1.0], [2.0]]]])
    beta = torch.tensor([[[1.0, 0.0, 0.0]]])
    result = recurrent_pages(x, x, idx, x, idx, x, target, beta, state)
    assert result.flatten().tolist() == [9.0, 9.0, 0.0]
    assert list(state["pages"]) == [(0, 0, 2)]


def test_kda_safe_decay_and_straight_through():
    cfg = NSDConfig()
    q = k = torch.ones(1, 2, 1, 1)
    v = torch.tensor([[[[2.0]], [[0.0]]]], requires_grad=True)
    y, r = recurrent_kda(
        q, k, v, torch.zeros_like(q), torch.ones(1, 2, 1), torch.zeros(1), torch.zeros(1), cfg, {}
    )
    assert y[0, 0].item() == pytest.approx(2.0, abs=1e-5)
    assert r[0, 1].item() == pytest.approx(
        -2 * torch.exp(torch.tensor(-2.5)).item() / (1 + cfg.residual_damping), abs=1e-5
    )
    r.sum().backward()
    torch.testing.assert_close(v.grad, torch.ones_like(v))


def test_matches_original_forward_and_backward():
    pytest.importorskip("triton")
    from nsd.ops.sparse_wy import naive_micro_matrix_sdm_ref

    torch.manual_seed(41)

    def rand(*dims):
        return torch.randn(2, 2, 6, *dims, dtype=torch.float64, requires_grad=True)

    iw = rand(7).topk(3).indices
    ir = rand(7).topk(2).indices
    args = (rand(4), rand(4), iw, rand(3), ir, rand(2), rand(5), rand().sigmoid())
    inputs = [x for x in args if x.requires_grad]
    ref = naive_micro_matrix_sdm_ref(*args, 7)
    actual = recurrent_pages(*args, {})
    torch.testing.assert_close(actual, ref)
    dy = torch.randn_like(ref)
    for g, h in zip(torch.autograd.grad(ref, inputs, dy), torch.autograd.grad(actual, inputs, dy)):
        torch.testing.assert_close(g, h)


def test_grouped_wy_cpu_mirror():
    pytest.importorskip("triton")
    from nsd.ops.sparse_wy_ultrafast import verify_ultrafast_math_cpu

    verify_ultrafast_math_cpu()
