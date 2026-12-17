"""A flat stream of integer token IDs. A batch row starts a fresh session."""

from pathlib import Path
import numpy as np
import torch


def open_tokens(path):
    arr = np.load(Path(path), mmap_mode="r", allow_pickle=False)
    if arr.ndim != 1 or len(arr) < 2 or arr.dtype.kind not in "iu":
        raise ValueError("Expected a 1-D integer .npy containing at least two tokens")
    return arr


def as_ids(array, vocab_size, device):
    if array.min() < 0 or array.max() >= vocab_size:
        raise ValueError("Token ID outside configured vocabulary")
    return torch.tensor(np.asarray(array, dtype=np.int64), device=device)


def sample(tokens, batch_size, length, vocab_size, generator, device):
    if tokens is None:
        frame = torch.randint(vocab_size, (batch_size, length + 1), generator=generator).to(device)
    else:
        if len(tokens) <= length:
            raise ValueError("Need seq_len + 1 or more tokens")
        starts = torch.randint(len(tokens) - length, (batch_size,), generator=generator)
        frame = as_ids(
            np.stack([tokens[i : i + length + 1] for i in starts.tolist()]), vocab_size, device
        )
    return frame[:, :-1].contiguous(), frame[:, 1:].contiguous()
