"""Greedy generation over tokenizer-independent token IDs."""

import argparse
import torch
from nsd import NSDModel
from .prefill import prefill


@torch.inference_mode()
def generate(model, ids, max_new_tokens, *, chunk_size=64, placement="sparse"):
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if max_new_tokens == 0:
        return ids[:, :0]
    logits, state = prefill(model, ids, chunk_size, placement)
    tokens = [logits.argmax(-1, keepdim=True)]
    for _ in range(max_new_tokens - 1):
        logits = model(tokens[-1], state=state)
        tokens.append(logits[:, 0].argmax(-1, keepdim=True))
    return torch.cat(tokens, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prompt", nargs="+", type=int, required=True)
    p.add_argument("--tokens", type=int, default=16)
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
    ids = torch.tensor([a.prompt], device=a.device)
    print(
        generate(model, ids, a.tokens, chunk_size=a.chunk_size, placement=a.placement)[0].tolist()
    )


if __name__ == "__main__":
    main()
