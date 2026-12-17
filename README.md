<h1 align="center">Native Sparse DeltaNet</h1>

<p align="center"><strong>Scaling Recurrent State via Hardware-Aligned Paging</strong></p>

<p align="center">
  <a href="#quick-start">Quick&nbsp;start</a> &ensp;
  <a href="#results">Results</a> &ensp;
  <a href="#model-configurations">Models</a> &ensp;
  <a href="#training">Training</a> &ensp;
  <a href="#evaluation">Evaluation</a> &ensp;
  <a href="#backends-and-benchmarks">Benchmarks</a> &ensp;
  <a href="#tests-and-source-checks">Tests</a>
</p>

**Native Sparse DeltaNet (NSD)** combines local Kimi Delta Attention with paged memory. Each token reads a fixed number of **4 KiB pages** as memory capacity grows.

![Three KDA layers followed by one NSD layer. The NSD layer combines local attention with shared pretrained memory and private session memory.](assets/architecture.png)

<details>
<summary><strong>How NSD reads and writes memory</strong></summary>

1. **Route.** A product-key router selects pages. The local Kimi Delta Attention (KDA) prediction error helps the write gate decide when to update them.
2. **Update.** The selected session pages jointly predict a value and share the correction computed from the prediction error.
3. **Read.** The layer reads the updated session table and the shared pretrained table `M0`. Two gates blend these readouts with the local KDA output.

See the [router](nsd/router.py) and [layer implementation](nsd/layers.py).

</details>

## Quick start

Run from the repository root on CPU with **Python 3.10+** and **PyTorch 2.5+**.

```bash
python -m pip install -e ".[test]"
python -m examples.quickstart
python -m training.train --config configs/tiny.json --synthetic
```

The [demo](examples/quickstart.py) prints token IDs from a randomly initialized model. The [tiny preset](configs/tiny.json) runs three training steps on synthetic data without saving a checkpoint.

> **Code only.** Pretrained weights, tokenizers and datasets are not included. The examples run without downloading them.

<details>
<summary><strong>Python example · Prefill a prompt in chunks and decode one token</strong></summary>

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

Each [`prefill`](inference/prefill.py) call starts a fresh session. Reuse the returned state only for that request. It holds the convolution history, local KDA state and dynamic pages. The pretrained table `M0` stays fixed during inference.

</details>

## Results

### Long-context retrieval

At **64K tokens**, NSD (1.3B) averages **53.0%** teacher-forced answer-token accuracy across six RULER tasks. The 3:1 KDA + Full GQA baseline scores **20.9%**.

![RULER accuracy from 4K to 64K and single-needle retrieval accuracy from 128K to 10M tokens](assets/results.png)

*Figure 3.* All three models trained on 4K sequences. In the single-needle test at 10M tokens, NSD scores 80.5% on repeated sentences and 14.1% on essays.

### Scaling pretrained memory

After **8.77B training tokens**, adding a **1.5 GiB** pretrained table (`M0`) to the 0.4B model lowers FineWeb-Edu validation perplexity by **2.0%**, from **14.11 to 13.83**.

![FineWeb-Edu validation perplexity by pretrained table size and relative change across four training budgets](assets/capacity.png)

*Figure 4.* Both models improve with larger tables at the full training budget. The 1× sizes are 384 MiB (0.13B) and 768 MiB (0.4B). Each curve on the right compares the 0.4B model with its `M0 = 0` baseline at the same training budget. Lower is better in both panels.

## Model configurations

| Preset | Layers | Width | Pages/group | Params excluding `M0` | Total params |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [130M](configs/nsd_130m.json) | 12 | 768 | 8,192 | 133,347,234 | 334,673,826 |
| [420M](configs/nsd_420m.json) | 24 | 1,024 | 8,192 | 387,070,360 | 789,723,544 |
| [1.3B](configs/nsd_1p3b.json) | 24 | 2,048 | 16,384 | 1,391,185,640 | 2,196,492,008 |

Each JSON preset contains model settings and training defaults. See [`NSDConfig`](nsd/configuration.py) for all options.

<details>
<summary><strong>Page layout and parameter counts</strong></summary>

- Every fourth layer is an NSD layer with four memory groups. Each group selects four pages for reading and four for writing.
- A page holds 16 × 128 entries and occupies 4 KiB in BF16.
- Preset names follow the paper. Parameter counts include tied embeddings once and exclude per-session storage.

</details>

## Training

The [trainer](training/train.py) takes a flat integer NumPy `.npy` array of token IDs in the model vocabulary. It samples contiguous windows of `seq_len + 1` tokens and shifts the labels by one token. Each batch row starts a new session. The loader treats document separators as part of the stream.

### Train and evaluate on CPU

This example creates a temporary directory, trains a tiny model, then uses the checkpoint for decoding and evaluation.

```bash
RUN_DIR=$(mktemp -d)
export TOKENS="$RUN_DIR/tokens.npy"
CKPT="$RUN_DIR/tiny.pt"
python -c 'import numpy as np, os; np.save(os.environ["TOKENS"], np.arange(96, dtype=np.uint16))'

python -m training.train --config configs/tiny.json --tokens "$TOKENS" --save "$CKPT"
python -m inference.decode --checkpoint "$CKPT" --prompt 1 2 3 --tokens 5
python -m evaluation.evaluate --checkpoint "$CKPT" --tokens "$TOKENS" --chunk-size 16
```

This example checks the pipeline on the training stream. Use held-out tokens to measure validation perplexity.

| Option | Purpose |
| --- | --- |
| `--save` | Write the model configuration, parameters and step count to a new `.pt` file |
| `--init-from` | Load compatible weights and start with a fresh optimizer |

<details>
<summary><strong>Multi-GPU training · 8 GPUs with BF16</strong></summary>

Install the [CUDA dependencies](#backends-and-benchmarks) and set `TRAIN_TOKENS` to your training data file.

```bash
torchrun --standalone --nproc-per-node=8 -m training.train \
  --config configs/nsd_130m.json --tokens "$TRAIN_TOKENS" \
  --device cuda --bf16 --backend fast
```

Command-line flags override the JSON defaults. The global batch size counts sequences and must be divisible by `world_size × microbatch`. The trainer accumulates gradients, clips the global norm, updates sharded FP32 AdamW states and calibrates the write gates after each optimizer step.

</details>

## Evaluation

Use the checkpoint and token file from the [CPU example](#train-and-evaluate-on-cpu) or supply your own. For question answering, set `EXAMPLES` to a JSONL file with one prompt and answer per line, such as `{"prompt":[1,2,3],"answer":[4,5]}`.

| Task | Input | Metric |
| --- | --- | --- |
| [Language modeling](evaluation/evaluate.py) | `--tokens` · Continuous token stream | Token-weighted perplexity |
| [Question answering](evaluation/evaluate.py) | `--examples` · Prompt and answer pairs | Answer-token accuracy |
| [Needle retrieval](evaluation/needle.py) | `--background` · Token stream plus a fact and query | Answer-token accuracy |

```bash
python -m evaluation.evaluate --checkpoint "$CKPT" --examples "$EXAMPLES"
python -m evaluation.needle --checkpoint "$CKPT" --background "$TOKENS" \
  --length 128 --depth 0.5 --fact 10 11 12 --query 10 11 --answer 12
```

Each example starts a new session. The evaluator scores each answer token given the preceding ground-truth tokens. The needle test repeats the background in bounded chunks and inserts one fact at the requested depth. The total length includes the fact and query.

Reproducing the reported scores requires the original training data, tokenization, trained parameters and evaluation protocols.

## Backends and benchmarks

The default `torch` backend runs the recurrence directly. To use fused CUDA kernels, install the optional dependencies on a system with BF16 support.

```bash
python -m pip install -e ".[cuda]"
```

| Option | Execution |
| --- | --- |
| `--backend wy`, `fast` or `ultrafast` | Block-sparse WY kernels for stateless BF16 training or prefill on CUDA |
| `--placement sparse` | Allocate session pages on demand (default) |
| `--placement device` | Keep the full FP32 session table on the GPU and use Triton for page reads and updates |
| `--placement host` | Keep the FP32 session table in pinned host memory with CUDA mapped memory support |

<details>
<summary><strong>Streaming prefill and CUDA compatibility</strong></summary>

- For `inference.decode` and `evaluation.evaluate`, pass `--device cuda --bf16 --placement device --stream-wy`.
- For `evaluation.needle`, pass `--device cuda --stream-wy`.
- Single-token decoding uses the recurrent update. Host placement moves only the session table. The learned parameters remain on the GPU.

Use a paper preset for fused execution. The tiny preset has smaller head and page dimensions. The [KDA adapter](nsd/ops/fla_kda.py) uses internal Flash Linear Attention APIs, including `fla.ops.kda.chunk_fwd` and `chunk_bwd`. Run the [CUDA tests](#tests-and-source-checks) to check compatibility with your installed FLA build.

</details>

### Measure latency and throughput

```bash
python -m benchmarks.benchmark --mode prefill --length 32
python -m benchmarks.benchmark --mode decode --length 32
python -m benchmarks.benchmark --mode wy --config configs/nsd_130m.json \
  --device cuda --backend fast --length 4096
```

The [benchmark](benchmarks/benchmark.py) reports median latency and throughput on synthetic inputs. Prefill measures a stateless forward pass with last-token logits. Decode measures single-token steps after a prompt. WY measures the forward and backward passes of the dynamic memory operator.

## Tests and source checks

```bash
python -m pytest -q
python scripts/check_release.py
```

The suite covers routing, joint page updates, gradients, causality, session isolation, checkpoints and the training and evaluation workflow. Tests skip when their required hardware or packages are unavailable.

<details>
<summary><strong>Triton, CUDA and release checks</strong></summary>

With Triton installed, run the page kernels through its CPU interpreter. Run the second command on a compatible GPU.

```bash
TRITON_INTERPRET=1 python -m pytest -q tests/test_offload.py -k cpu
python -m pytest -q tests/test_cuda.py tests/test_offload.py -k cuda
```

Run the source check on a clean tree. It allows the project files, configs, paper and three figures, and rejects local checkpoints and data. To check the staged contents of a standalone Git checkout before committing, run `python scripts/check_release.py --index`.

</details>
