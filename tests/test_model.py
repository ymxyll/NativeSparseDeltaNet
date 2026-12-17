from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from nsd import NSDModel, NSDConfig
from nsd.layers import NSDMixer
from nsd.router import PKMRouter
from inference.decode import generate
from inference.prefill import prefill

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(17)


@pytest.mark.parametrize(
    "name,total,memory",
    [
        ("130m", 334673826, 201326592),
        ("420m", 789723544, 402653184),
        ("1p3b", 2196492008, 805306368),
    ],
)
def test_paper_configs(name, total, memory):
    cfg = NSDConfig.load(ROOT / "configs" / f"nsd_{name}.json")
    with torch.device("meta"):
        model = NSDModel(cfg)
    assert sum(p.numel() for p in model.parameters()) == total
    assert sum(p.numel() for n, p in model.named_parameters() if n.endswith(".M0")) == memory
    assert cfg.r_dim * cfg.head_dim * 2 == 4096
    assert [i for i, m in enumerate(model.layers) if isinstance(m.mixer, NSDMixer)] == list(
        range(3, cfg.n_layers, 4)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tag_dim": 3},
        {"k1": 0},
        {"W_mat": 17},
        {"vocab_size": 0},
        {"write_scale": 2.0},
        {"nsd_every": 0},
        {"n_heads": 3},
        {"surp_gate_temp": 0},
        {"keep_ratio": 1.1},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        NSDConfig(**kwargs)


def test_router_exact_global_topk():
    router = PKMRouter(2, 8, 7, 10, 3, candidate_floor=2)
    tags = torch.randn(2, 5, 2, 10)
    idx, weights, _ = router(tags)

    def scores(x, code):
        return torch.einsum("btgd,gkd->btgk", F.normalize(x, dim=-1), F.normalize(code, dim=-1))

    a, b = tags.chunk(2, -1)
    exhaustive = scores(a, router.c_row).unsqueeze(-1) + scores(b, router.c_col).unsqueeze(-2)
    scores, indices = exhaustive.flatten(-2).topk(3)
    assert torch.equal(idx.long(), indices)
    torch.testing.assert_close(weights, F.normalize((4 * scores).softmax(-1), dim=-1))


@pytest.mark.parametrize("ksize", [1, 4, 7])
@torch.inference_mode()
def test_streaming_causal_and_sessions(ksize):
    cfg = NSDConfig(conv_size=ksize, W_mat=3, R_mat=1)
    m = NSDModel(cfg).eval()
    x = torch.randint(cfg.vocab_size, (2, 11))
    m0 = m.layers[-1].mixer.M0.clone()
    y = m(x)
    state = m.new_session(2)
    streamed = torch.cat([m(chunk, state=state) for chunk in x.split([1, 4, 2, 4], 1)], 1)
    torch.testing.assert_close(streamed, y)
    torch.testing.assert_close(y[:, :5], m(x[:, :5]))
    torch.testing.assert_close(y[:1], m(x[:1]))
    assert state.length == 11
    assert torch.equal(m.layers[-1].mixer.M0, m0)
    assert len(state.layers[-1]["pages"]) > 0
    assert "pages" not in m.new_session(2).layers[-1]
    assert torch.equal(generate(m, x, 4, chunk_size=1), generate(m, x, 4, chunk_size=5))
    with pytest.raises(ValueError):
        m(x, state=m.new_session(1))
    with pytest.raises(ValueError):
        NSDModel(cfg).eval()(x, state=state)


def test_gradient_and_gate_calibration():
    m = NSDModel(NSDConfig())
    x = torch.randint(128, (3, 9))
    ce, aux = m(x, labels=x.roll(-1, 1))
    (ce + aux).backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    layer = m.layers[-1].mixer
    assert layer.M0.grad.abs().sum() > 0
    assert layer.pkm_dyn.c_row.grad.abs().sum() > 0
    assert layer.r_to_slow.weight.grad.abs().sum() > 0
    m.update_gates()
    assert layer.surp_tau_inited.item()
    before = layer.surp_tau.clone()
    m.eval()
    m(x)
    m.update_gates()
    torch.testing.assert_close(layer.surp_tau, before)
    with pytest.raises(RuntimeError):
        m(x, state=m.new_session(3))


def test_invalid_backend():
    with pytest.raises(ValueError):
        NSDModel(NSDConfig(), backend="fast")(torch.tensor([[1]]))


def test_invalid_labels_do_not_mutate_session():
    model = NSDModel(NSDConfig()).eval()
    state = model.new_session(1)
    x = torch.tensor([[2, 3]])
    with torch.inference_mode(), pytest.raises(ValueError, match="stateless"):
        model(x, state=state, labels=x)
    assert state.length == 0
    assert all(list(s) == ["placement"] for s in state.layers)
