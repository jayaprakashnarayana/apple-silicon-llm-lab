# Local LLM Optimization Lab 🔬
<div align="center">
  <img src="assets/banner.jpg" alt="Local LLM Optimization Lab Banner" width="100%" />
</div>

<div align="center">
  <br>
  <strong>A comprehensive workflow for quantizing, serving, benchmarking, and evaluating Large Language Models locally on Apple Silicon (M-Series).</strong>
</div>
<br>

<div align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-blue.svg" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/Hardware-Apple_Silicon_(Metal)-lightgrey.svg" alt="Apple Silicon">
  <img src="https://img.shields.io/badge/Quantization-MLX_4--bit-orange.svg" alt="MLX 4-bit">
  <img src="https://img.shields.io/badge/UI-Vanilla_Glassmorphism-brightgreen.svg" alt="Glassmorphism UI">
</div>

---

## 📖 Overview

This repository mirrors an enterprise-grade LLM lifecycle datacenter course, explicitly adapted for local **Apple Silicon (MacBook Pro M-Series)** workstations.

Instead of relying on CUDA or datacenter GPUs, this lab leverages Apple's `mlx` framework to successfully execute an end-to-end LLM lifecycle locally on unified memory:

1. **Optimize**: We quantize the FP16 `Qwen3-14B` model down to a 4-bit Safetensor format using `mlx-lm` so it fits perfectly in ~24GB RAM.
2. **Serve**: We deploy the quantized model using an OpenAI-compatible high-throughput Metal server.
3. **Chat**: We provide a modern, sleek glassmorphism Web UI to interact with the model (including reasoning models).
4. **Benchmark**: We stress-test the local server for concurrency, TPS (Tokens Per Second), and TTFT (Time To First Token) using `guidellm`.
5. **Evaluate**: We run the model against the `GSM8K` dataset via `lm-eval` to measure actual cognitive accuracy post-quantization.

---

## 🏗️ Architecture

The lab is broken down into a 6-stage pipeline powered by `uv` for deterministic dependency resolution.

```mermaid
graph TD
    classDef hardware fill:#f0f4f8,stroke:#cbd5e1,stroke-width:2px,color:#334155;
    classDef process fill:#e0f2fe,stroke:#38bdf8,stroke-width:2px,color:#0c4a6e;
    classDef output fill:#dcfce7,stroke:#4ade80,stroke-width:2px,color:#14532d;
    classDef ui fill:#f3e8ff,stroke:#c084fc,stroke-width:2px,color:#581c87;

    subgraph "Hardware Target: Apple M4 Max (36GB Unified Memory)"
        A[HuggingFace Hub<br>FP16 Model] -->|01_quantize.sh| B(MLX-LM Quantizer)
        B:::process -->|Outputs 4-bit MLX Safetensors| C[(models/Qwen3-14B-4bit)]
        C:::hardware -->|02_serve.sh| D(MLX HTTP Server<br>Port 8000)
        D:::process --> E{Client Interfaces}
        
        E -->|make chat| F[Glassmorphism<br>Web UI]
        E -->|make smoke-test| G[Async Smoke<br>Test Script]
        E -->|make benchmark| H[GuideLLM<br>Benchmarker]
        E -->|make evaluate| I[LM-Eval<br>Harness GSM8K]
        
        F:::ui
        G:::output
        H:::output
        I:::output
    end
```

---

## 🚀 Quick Start

### 1. Requirements
* Apple Silicon Mac (M1/M2/M3/M4)
* macOS 14+
* Minimum 32GB Unified Memory
* Python `uv` package manager installed (`curl -LsSf https://astral.sh/uv/install.sh | sh`)

### 2. Initialization & Quantization
First, run the system preflight check, resolve dependencies, and download/quantize the weights:
```bash
make all
```

### 3. Start the Server
Boot the `mlx_lm.server` with Apple Metal acceleration:
```bash
make serve
```

### 4. Open the Web UI
Launch the beautiful, responsive local chat interface in your browser:
```bash
make chat
```

### 5. Run the Verification Suite
In a new terminal, you can hit the server with stress tests to measure hardware capabilities:
```bash
make smoke-test
make benchmark
make evaluate
```

---

## 🎨 UI Design Showcase
Our Web UI (`src/chat.html`) is built from scratch with Vanilla HTML/CSS. It features:
- **Glassmorphism**: Apple-inspired frosted glass backdrops (`backdrop-filter`).
- **Dark Mode Aesthetic**: A sleek `#0b0f19` canvas overlaid with subtle neon pulses.
- **Reasoning Model Support**: Automatically intercepts and renders `delta.reasoning` streams (e.g. from DeepSeek-R1 or Qwen3-Instruct) in an elegant, italicized thinking block *before* displaying final answers.
- **Micro-animations**: Pulsing status indicators, smooth message slide-ups, and interactive submit buttons.

---

## 🛠️ Tech Stack
* **Runtime**: Python 3.12, `uv`
* **Acceleration**: `mlx`, `mlx-lm`
* **Benchmarking**: `guidellm`, `lm-eval`
* **Frontend**: Vanilla CSS3, Fetch API, Server-Sent Events (SSE)
