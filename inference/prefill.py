"""Process a prompt in bounded chunks and keep only final-token logits."""

import torch


@torch.inference_mode()
def prefill(model, ids, chunk_size=64, placement="sparse"):
    if chunk_size <= 0 or ids.ndim != 2 or not ids.numel():
        raise ValueError("Use nonempty [batch, time] prompts and a positive chunk size")
    state = model.new_session(len(ids), placement)
    for chunk in ids.split(chunk_size, dim=1):
        logits = model(chunk, state=state, last_only=True)
    return logits[:, 0], state
