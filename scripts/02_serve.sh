#!/usr/bin/env bash
set -e

echo "=== Phase 2: Serve (vLLM on Metal/MLX) ==="
echo "Note: vllm-metal provides MLX computation for vLLM on Apple Silicon."
echo "It is tightly coupled to a specific version of vLLM core."
echo "In this lab we are using vllm-metal==0.1.0 which pins to its tested vLLM version."
echo ""
echo "Starting vLLM server with PagedAttention and Prefix Caching enabled..."
echo "Watch the logs for 'Apple Metal' and KV cache block allocations!"

# Start the OpenAI-compatible server.
# We set VLLM_LOG_LEVEL=DEBUG to surface the Metal paged-attention initialization logs.
export VLLM_LOG_LEVEL=DEBUG
export VLLM_ATTENTION_BACKEND=MLX # just to be explicit, though vllm-metal handles this

uv run vllm serve models/Qwen3-14B-4bit \
    --port 8000 \
    --enable-prefix-caching \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.9
