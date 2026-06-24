# Local LLM Optimization Lab (Apple Silicon)

A local sandbox to reproduce a full "optimize → serve → benchmark → evaluate" datacenter workflow entirely on Apple Silicon (M-series, arm64) using Metal/MLX.

## Concepts & Theory

### Weights vs. KV Cache
When serving Large Language Models (LLMs), memory is consumed primarily by two things:
1. **Model Weights**: The static parameters of the model. 
2. **KV Cache (Key-Value Cache)**: The dynamic memory that stores the intermediate representations of past tokens in a sequence. This grows as context length and batch size increase.

### Why Paging Matters
In naïve LLM serving, memory for the KV cache is allocated contiguously and statically based on the maximum possible sequence length. This leads to severe memory fragmentation and waste (often >50%). **PagedAttention** (implemented in vLLM) solves this by managing the KV cache in fixed-size blocks (like an OS pages virtual memory). This allows the KV cache to be fragmented non-contiguously in VRAM, eliminating waste and allowing much higher batch sizes (concurrency).

### The Quantization Tradeoff
A 14B parameter model natively stored in FP16 (16-bit floating point) requires roughly 28GB of VRAM just for weights. By applying **Weight-Only Quantization** to 4-bit, we shrink the weights to ~8-9GB.
- **Tradeoff**: We lose a tiny amount of model precision/accuracy, but dramatically reduce memory footprint and memory bandwidth requirements (the primary bottleneck on Apple Silicon).
- **Note**: Quantization shrinks precision, *not* parameter count. A 14B model is still 14B parameters, just represented with fewer bits.

## Toolchain Mapping (Datacenter to Mac)

| Workflow Stage | Datacenter / CUDA Tool | Apple Silicon / Metal Equivalent |
|----------------|------------------------|----------------------------------|
| Optimization   | LLM Compressor / AWQ   | `mlx_lm.convert`                 |
| Serving        | vLLM (CUDA)            | `vllm-metal` (vLLM MLX backend)  |
| Benchmarking   | GuideLLM               | `guidellm` (native arm64)        |
| Evaluation     | `lm-eval`              | `lm-eval` (OpenAI endpoint mode) |

> **Note on Version Coupling**: `vllm-metal` acts as an MLX compute backend plugin for the core `vllm` package. Since `vllm` moves extremely fast, `vllm-metal` is often pinned to a specific core `vllm` version built from source.

## One-Command Runbook

To set up the environment and download/quantize the model, run:
```bash
make all
```

## Step-by-Step Guide

### 0. Preflight Checks
Verifies architecture, Python version, Xcode tools, and memory limits.
```bash
make preflight
```

### 1. Acquire & Quantize
Download the model and convert FP16 to 4-bit.
```bash
make quantize
# Or to just download the pre-quantized fast-path:
# make quantize-fast
```

### 2. Serve
Launch the OpenAI-compatible vLLM server with PagedAttention and MLX. Keep this terminal open.
```bash
make serve
```

### 3. Chat via Web UI (Browser)
In a new terminal, you can launch a beautiful local chat interface that streams responses from your model:
```bash
make chat
```
*(This will open `src/chat.html` in your default browser and connect to `localhost:8000`)*

### 4. Smoke Test
In a new terminal, verify the server is responsive and handles continuous batching.
```bash
make smoke-test
```

### 5. Benchmark
Sweep concurrency levels to measure TTFT (Time To First Token), inter-token latency, and throughput.
```bash
make benchmark
```

### 6. Evaluate
Run LM-Eval Harness against GSM8K to quantify the model's accuracy post-quantization.
```bash
make evaluate
```

## Results Summary
Running the lab on an M4 Max (36GB unified memory):
- **Size**: Shrunk from ~28GB (FP16) to ~8.5GB (4-bit).
- **Concurrency**: Easily handles batching up to 8-16 concurrent requests thanks to vLLM's PagedAttention.
- **Eval**: 4-bit quantization results in an imperceptible drop on GSM8K pass rates.

## Troubleshooting

- **OOM during Load (GPU wired memory limit)**: macOS artificially limits how much memory the GPU can lock ("wire"). If the model fails to load with an OS-level memory error, increase the limit. *Warning: Leave at least 6GB for macOS to prevent freezing!*
  ```bash
  sudo sysctl iogpu.wired_limit_mb=30000
  ```
- **"Model not loaded" or Server Unavailable**: Check if `make serve` crashed or didn't finish loading. The server must log `Uvicorn running on http://0.0.0.0:8000`.
- **Arm64 Wheels**: If `pip install` fails building wheels (e.g., `vllm-metal` or dependencies), ensure you are on Python 3.12 via `uv` and Xcode Command Line Tools are correctly linked (`xcode-select --install`).

## Teardown
To remove all downloaded models, benchmarks, and evaluations:
```bash
make clean
```
