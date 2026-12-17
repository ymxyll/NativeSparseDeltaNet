from dataclasses import asdict
import json
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from evaluation.evaluate import answer_accuracy, perplexity, read_examples
from evaluation.needle import virtual_prompt, trial
from inference.decode import generate
from nsd import NSDConfig, NSDModel
from training import train
from training.data import open_tokens, sample
from training.optimizer import get_lr


def test_data_and_schedule(tmp_path):
    token_path = tmp_path / "tokens.npy"
    np.save(token_path, np.arange(17))
    tokens = open_tokens(token_path)
    x, y = sample(tokens, 2, 8, 32, torch.Generator(), "cpu")
    assert torch.equal(x + 1, y)
    with pytest.raises(ValueError):
        sample(tokens, 2, 17, 32, torch.Generator(), "cpu")
    assert get_lr(1, 10, 2, 0.02) == 0.01
    assert get_lr(10, 10, 2, 0.02) == pytest.approx(0.002)


def test_local_training_reload_and_eval(tmp_path, monkeypatch):
    cfg = NSDConfig()
    config = tmp_path / "model.json"
    config.write_text(
        json.dumps(
            {
                "model": asdict(cfg),
                "training": {"steps": 2, "microbatch": 1, "global_batch": 2, "seq_len": 5},
            }
        )
    )
    path = tmp_path / "private.pt"
    data = tmp_path / "tokens.npy"
    tokens = np.arange(23, dtype=np.uint16)
    np.save(data, tokens)
    monkeypatch.setattr(
        sys, "argv", ["train", "--tokens", str(data), "--config", str(config), "--save", str(path)]
    )
    train.main()
    m = NSDModel.from_checkpoint(path)
    assert m.embed.weight is m.lm_head.weight
    assert m.cfg == cfg
    assert m.layers[-1].mixer.surp_tau_inited.item() == 1
    ids = torch.tensor(tokens.astype(np.int64))
    with torch.inference_mode():
        expected = F.cross_entropy(m(ids[:-1][None])[0], ids[1:]).exp().item()
    result = perplexity(m, tokens, chunk_size=5)
    assert result["tokens"] == 22
    assert result["perplexity"] == pytest.approx(expected, rel=2e-6)
    examples = tmp_path / "cases.jsonl"
    prompt = ids[:7].tolist()
    answer = generate(m, ids[None, :7], 4)[0].tolist()
    examples.write_text(json.dumps(dict(prompt=prompt, answer=answer)) + "\n")
    assert answer_accuracy(m, read_examples(examples), 3)["token_accuracy"] == 1
    with pytest.raises(SystemExit):
        train.main()


def test_virtual_needle_wrap_and_scoring():
    m = NSDModel(NSDConfig()).eval()
    data = (np.array([1, 2, 3]), [50, 51], [20], 23, 0.5)
    blocks = list(virtual_prompt(*data, chunk_size=8))
    ids = np.concatenate(blocks)
    assert len(ids) == 23 and ids[10:12].tolist() == [50, 51] and ids[-1] == 20
    assert max(map(len, blocks)) <= 8
    assert ids[12:15].tolist() == [2, 3, 1]
    answer = generate(m, torch.tensor(ids)[None], 3)[0].tolist()
    assert trial(m, blocks, answer) == 1


def test_legacy_config_rejects_other_models():
    with pytest.raises(ValueError, match="legacy"):
        NSDConfig.from_dict(dict(arch="ours_v2", head_dim=8, fusion_mode="dual"))


def test_checkpoint_precision(tmp_path):
    cfg = NSDConfig()
    model = NSDModel(cfg)
    path = tmp_path / "random.pt"
    torch.save({"model": model.state_dict(), "config": asdict(cfg)}, path)
    restored = NSDModel.from_checkpoint(path, dtype=torch.bfloat16)
    assert restored.embed.weight is restored.lm_head.weight
    assert restored.embed.weight.dtype == torch.bfloat16
    layer = restored.layers[-1].mixer
    assert layer.M0.dtype == torch.bfloat16
    assert layer.A_log.dtype == layer.surp_tau.dtype == torch.float32
    assert layer.surp_tau_inited.dtype == torch.uint8
    with torch.inference_mode():
        logits = restored(torch.tensor([[3, 5, 8]]))
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "settings", [{"seq_leng": 8}, {"microbatch": 1.5}, {"lr": float("nan")}, {"min_lr_ratio": -0.1}]
)
def test_bad_training_config(tmp_path, monkeypatch, settings):
    config = tmp_path / "invalid.json"
    config.write_text(json.dumps({"model": {}, "training": settings}))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(config), "--synthetic"])
    with pytest.raises(SystemExit):
        train.args()
