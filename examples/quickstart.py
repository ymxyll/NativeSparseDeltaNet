"""Small offline demo. No weights or dataset downloads."""

import torch
from nsd import NSDConfig, NSDModel
from inference.decode import generate


def main():
    torch.manual_seed(0)
    cfg = NSDConfig()
    model = NSDModel(cfg).eval()
    prompt = torch.randint(cfg.vocab_size, (1, 12))
    print("Randomly initialized model. Token IDs are illustrative.")
    print("Prompt:", prompt[0].tolist())
    print("Continuation:", generate(model, prompt, 5, chunk_size=4)[0].tolist())


if __name__ == "__main__":
    main()
