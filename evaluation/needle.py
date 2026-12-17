"""Single-needle teacher forcing over a virtual, repeated token background."""

import argparse
import json

import numpy as np
import torch

from nsd import NSDModel
from training.data import as_ids, open_tokens


def virtual_prompt(background, fact, query, length, depth, chunk_size):
    """Yield bounded blocks, preserving the continuous background across the fact."""
    if not (0 <= depth <= 1) or chunk_size <= 0 or not len(background) or not fact or not query:
        raise ValueError("Invalid depth, chunk size or token lists")
    n = length - len(fact) - len(query)
    if n < 0:
        raise ValueError("Fact and query exceed requested length")
    pos = int(n * depth)

    def stream(start, stop):
        for i in range(start, stop, chunk_size):
            yield background[np.arange(i, min(i + chunk_size, stop)) % len(background)]

    yield from stream(0, pos)
    for i in range(0, len(fact), chunk_size):
        yield np.array(fact[i : i + chunk_size])
    yield from stream(pos, n)
    for i in range(0, len(query), chunk_size):
        yield np.array(query[i : i + chunk_size])


@torch.inference_mode()
def trial(model, blocks, answer, placement="sparse"):
    device = model.embed.weight.device
    state = model.new_session(1, placement)
    correct = 0
    for block in blocks:
        x = as_ids(block, model.cfg.vocab_size, device)
        logits = model(x[None], state=state, last_only=True)
    if not answer or min(answer) < 0 or max(answer) >= model.cfg.vocab_size:
        raise ValueError("Answer must contain valid token IDs")
    for i, token in enumerate(answer):
        correct += int(logits[0, -1].argmax().item() == token)
        if i + 1 < len(answer):
            logits = model(torch.tensor([[token]], device=device), state=state)
    return correct / len(answer)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--background", required=True)
    p.add_argument("--length", required=True, type=int)
    for arg in ("fact", "query", "answer"):
        p.add_argument("--" + arg, required=True, nargs="+", type=int)
    p.add_argument("--depth", type=float, default=0.5)
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--device", default="cpu")
    p.add_argument("--stream-wy", action="store_true", help="CUDA BF16 and a resident FP32 table")
    a = p.parse_args()
    model = NSDModel.from_checkpoint(
        a.checkpoint,
        a.device,
        torch.bfloat16 if a.stream_wy else torch.float32,
        "fast" if a.stream_wy else "torch",
    )
    bg = open_tokens(a.background)
    blocks = virtual_prompt(bg, a.fact, a.query, a.length, a.depth, a.chunk_size)
    score = trial(model, blocks, a.answer, "device" if a.stream_wy else "sparse")
    print(json.dumps(dict(length=a.length, depth=a.depth, answer_token_accuracy=score)))


if __name__ == "__main__":
    main()
