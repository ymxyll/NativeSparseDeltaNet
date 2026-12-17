"""Token-weighted LM perplexity or teacher-forced answer accuracy."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from nsd import NSDModel
from training.data import as_ids, open_tokens
from inference.prefill import prefill


@torch.inference_mode()
def perplexity(model, tokens, chunk_size=64, placement="sparse"):
    if len(tokens) < 2 or chunk_size < 1:
        raise ValueError("Need two or more tokens and a positive chunk size")
    device = model.embed.weight.device
    state = model.new_session(1, placement)
    nll = 0.0
    for start in range(0, len(tokens) - 1, chunk_size):
        row = as_ids(tokens[start : start + chunk_size + 1], model.cfg.vocab_size, device)
        logits = model(row[None, :-1], state=state)
        nll += F.cross_entropy(logits[0].float(), row[1:], reduction="sum").item()
    return dict(tokens=len(tokens) - 1, perplexity=math.exp(nll / (len(tokens) - 1)))


def read_examples(path):
    with Path(path).open() as f:
        for lineno, line in enumerate(f, 1):
            example = json.loads(line)
            for k in ("prompt", "answer"):
                if (
                    not example.get(k)
                    or not isinstance(example[k], list)
                    or any(type(x) != int for x in example[k])
                ):
                    raise ValueError(f"Expected nonempty token ID lists on line {lineno}")
            yield example["prompt"], example["answer"]


@torch.inference_mode()
def answer_accuracy(model, examples, chunk_size=64, placement="sparse"):
    device = model.embed.weight.device
    correct = total = cases = 0
    for prompt, answer in examples:
        if (
            not prompt
            or not answer
            or min(min(prompt), min(answer)) < 0
            or max(max(prompt), max(answer)) >= model.cfg.vocab_size
        ):
            raise ValueError("Invalid prompt or answer")
        logits, state = prefill(model, torch.tensor([prompt], device=device), chunk_size, placement)
        for i, target in enumerate(answer):
            correct += int(logits.argmax(-1).item() == target)
            total += 1
            if i + 1 < len(answer):
                logits = model(torch.tensor([[target]], device=device), state=state)[:, 0]
        cases += 1
        del state
    if not cases:
        raise ValueError("No evaluation examples")
    return dict(examples=cases, answer_tokens=total, token_accuracy=correct / total)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--tokens")
    data.add_argument("--examples")
    p.add_argument("--device", default="cpu")
    p.add_argument("--bf16", action="store_true")
    p.add_argument(
        "--stream-wy",
        action="store_true",
        help="Use fused CUDA prefill with --placement device --bf16",
    )
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--placement", choices=["sparse", "device", "host"], default="sparse")
    a = p.parse_args()
    if a.stream_wy and (not a.bf16 or a.placement != "device"):
        p.error("--stream-wy needs --bf16 --placement device")
    model = NSDModel.from_checkpoint(
        a.checkpoint,
        a.device,
        torch.bfloat16 if a.bf16 else torch.float32,
        backend="fast" if a.stream_wy else "torch",
    )
    if a.tokens:
        result = perplexity(model, open_tokens(a.tokens), a.chunk_size, a.placement)
    else:
        result = answer_accuracy(model, read_examples(a.examples), a.chunk_size, a.placement)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
