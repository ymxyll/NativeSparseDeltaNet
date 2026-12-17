# Native Sparse DeltaNet

**Scaling Recurrent State via Hardware-Aligned Paging**

Native Sparse DeltaNet (NSD) combines local Kimi Delta Attention (KDA) with a learned memory table and a separate table for each session. A product-key router selects pages for each token. The selected write pages jointly predict a value, then share one correction based on the prediction error. Reads see the updated state. Two gates control the contributions from the learned table and the session table.

![NSD architecture](assets/architecture.png)

This repository contains the model, training and inference code, evaluation tools and kernels. **No pretrained weights, tokenizer files or datasets are included or downloaded by the examples.**

## Quick start

Use Python 3.10 or newer. Run the commands from the repository root in a Python environment with a suitable PyTorch build.

```bash
python -m pip install -e ".[test]"
python -m examples.quickstart
python -m training.train --config configs/tiny.json --synthetic
```

The demo runs on CPU with random weights. It prints token IDs to illustrate how to use the model. The training command runs three steps and saves nothing.

### Process a prompt in chunks

```python
import torch
from nsd import NSDConfig, NSDModel
from inference.prefill import prefill

model = NSDModel(NSDConfig.load("configs/tiny.json")).eval()
prompt = torch.tensor([[1, 2, 3, 4, 5]])
with torch.inference_mode():
    logits, state = prefill(model, prompt, chunk_size=3)
    next_id = logits.argmax(-1, keepdim=True)
    next_logits = model(next_id, state=state)
    assert state.length == 6
```

Each call to `prefill` starts a fresh session. Reuse the returned state for that request only. The state includes convolution history, the local KDA state and the dynamic pages. The learned table `M0` stays fixed during inference.

## Model configurations

| Preset | Layers | Width | Pages per group | Parameters excluding M0 | Total parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| [130M](configs/nsd_130m.json) | 12 | 768 | 8,192 | 133,347,234 | 334,673,826 |
| [420M](configs/nsd_420m.json) | 24 | 1,024 | 8,192 | 387,070,360 | 789,723,544 |
| [1.3B](configs/nsd_1p3b.json) | 24 | 2,048 | 16,384 | 1,391,185,640 | 2,196,492,008 |

Preset names follow the paper. The table counts unique parameters, including tied embeddings once. Every fourth layer has four memory groups. Each page has 16 × 128 entries and occupies 4 KiB in BF16. Each group selects four pages for writing and four for reading. Session storage is separate from the trainable parameters.

The JSON files contain model settings and training defaults. See [NSDConfig](nsd/configuration.py) for the full set of model options. Use [tiny.json](configs/tiny.json) for CPU checks.

## Training

Supply a flat, one-dimensional integer NumPy `.npy` array of token IDs in the model vocabulary. The trainer samples contiguous windows of `seq_len + 1` tokens and shifts labels by one token. Each batch row starts a new session. This loader treats the array as a continuous stream, including any document separators you supply.

The following example creates a private temporary directory and runs a small end-to-end check.

```bash
RUN_DIR=$(mktemp -d)
export TOKENS="$RUN_DIR/tokens.npy"
CKPT="$RUN_DIR/tiny.pt"
python -c 'import numpy as np, os; np.save(os.environ["TOKENS"], np.arange(96, dtype=np.uint16))'
python -m training.train --config configs/tiny.json --tokens "$TOKENS" --save "$CKPT"
python -m inference.decode --checkpoint "$CKPT" --prompt 1 2 3 --tokens 5
python -m evaluation.evaluate --checkpoint "$CKPT" --tokens "$TOKENS" --chunk-size 16
```

The reported perplexity in this example is a smoke test on the toy training stream. Use held-out data for evaluation. The optional `--save` takes a new local `.pt` path. The file contains the model configuration, parameters and step count. Use `--init-from` to start from compatible weights with a fresh optimizer.

For multi-GPU training, first install the CUDA dependencies below and set `TRAIN_TOKENS` to your own token stream.

```bash
torchrun --standalone --nproc-per-node=8 -m training.train \
  --config configs/nsd_130m.json --tokens "$TRAIN_TOKENS" \
  --device cuda --bf16 --backend fast
```

CLI flags override the JSON training defaults. The global batch size counts sequences and must be divisible by the number of processes times the per-process microbatch. The trainer accumulates gradients, clips the global norm, updates sharded FP32 AdamW states and calibrates the write gates after each optimizer step.

## Evaluation

Use `--tokens` for token-weighted perplexity over a continuous stream. For teacher-forced token accuracy, use `--examples` with one JSON object per line, such as `{"prompt":[1,2,3],"answer":[4,5]}`. Each example starts a new session.

```bash
python -m evaluation.evaluate --checkpoint "$CKPT" --examples "$EXAMPLES"
python -m evaluation.needle --checkpoint "$CKPT" --background "$TOKENS" \
  --length 128 --depth 0.5 --fact 10 11 12 --query 10 11 --answer 12
```

The needle tool repeats the background in bounded chunks, inserts one fact at the chosen depth and appends the query. Length includes the fact and query. Accuracy is computed on answer tokens using the previous ground-truth tokens. These tools operate on user-supplied token IDs. Reproducing paper scores also requires the original training data, tokenization, trained parameters and evaluation protocols.

![Results reported in the paper](assets/results.png)

### Scaling pretrained memory

Figure 4 shows how the size of the pretrained table `M0` affects validation perplexity on FineWeb-Edu. Lower is better.

![Validation perplexity by pretrained table size for the 0.13B and 0.4B models, and relative change at four training budgets for the 0.4B model](assets/capacity.png)

**Left.** At the full training budget, perplexity decreases as `M0` grows for both models. The default table sizes (1×) are 384 MiB for 0.13B and 768 MiB for 0.4B.

**Right.** Each curve compares the 0.4B model with its `M0 = 0` baseline at the same training budget. After 8.77B training tokens, a 1.5 GiB table lowers perplexity from 14.11 to 13.83 (2.0%).

## Backends and benchmarks

The default `torch` backend runs the recurrence directly. Use it to inspect the algorithm or check small inputs. For fused execution on CUDA, install the optional dependencies in an environment with BF16 support.

```bash
python -m pip install -e ".[cuda]"
```

The [KDA adapter](nsd/ops/fla_kda.py) uses internal Flash Linear Attention (FLA) APIs, including `fla.ops.kda.chunk_fwd` and `chunk_bwd`. Run the CUDA tests to check compatibility with your installed FLA build. The fused model paths require the paper head and page dimensions. The tiny preset uses smaller dimensions.

| Option | Behavior |
| --- | --- |
| `--backend wy`, `fast` or `ultrafast` | Stateless CUDA BF16 training or prefill using a block-sparse WY implementation |
| `--placement sparse` | Default reference implementation, allocating session pages on demand |
| `--placement device` | Full FP32 session table on the GPU, with Triton page reads and updates |
| `--placement host` | Full FP32 session table in pinned host memory, requiring CUDA mapped host memory support |

For fused streaming prefill in `inference.decode` or `evaluation.evaluate`, pass `--device cuda --bf16 --placement device --stream-wy`. Single-token decoding uses the recurrent update. For `evaluation.needle`, use `--device cuda --stream-wy`. Host placement moves only the session table. The learned parameters remain on the GPU.

```bash
python -m benchmarks.benchmark --mode prefill --length 32
python -m benchmarks.benchmark --mode decode --length 32
python -m benchmarks.benchmark --mode wy --config configs/nsd_130m.json \
  --device cuda --backend fast --length 4096
```

The benchmark reports median latency and throughput on synthetic inputs. Prefill measures a stateless forward pass with last-token logits. Decode measures single-token steps after a prompt. WY measures the dynamic memory operator's forward and backward passes.

## Tests and source checks

```bash
python -m pytest -q
python scripts/check_release.py
```

The suite checks routing, joint page updates, gradients, causality, session isolation, checkpoint loading and the training and evaluation workflow. Optional tests skip when the required hardware or packages are unavailable. With Triton installed, run the page kernels through its CPU interpreter separately.

```bash
TRITON_INTERPRET=1 python -m pytest -q tests/test_offload.py -k cpu
python -m pytest -q tests/test_cuda.py tests/test_offload.py -k cuda
```

The source check accepts the project files, configs, paper and three figures. It rejects other files, including local checkpoints and data. Run it on a clean source tree. In a standalone Git checkout, use `python scripts/check_release.py --index` to check the contents of the Git index before committing.
