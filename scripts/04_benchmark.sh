#!/usr/bin/env bash
set -e

echo "=== Phase 4: Benchmark ==="
mkdir -p benchmarks

echo "Checking if vLLM server is responding..."
if ! curl -s http://localhost:8000/v1/models > /dev/null; then
  echo "❌ Error: vLLM server is not running on http://localhost:8000"
  echo "Run 'scripts/02_serve.sh' in another terminal."
  exit 1
fi

echo "Running GuideLLM sweep on Apple Silicon..."
echo "This tests the OpenAI-compatible endpoint with concurrency levels 1, 4, 8."

uv run guidellm benchmark run \
  --target "http://localhost:8000" \
  --model "models/Qwen3-14B-4bit" \
  --data '{"prompt_tokens": 128, "output_tokens": 128}' \
  --rate-type concurrent \
  --rate "1,4,8" \
  --max-requests 10 \
  --output-dir benchmarks \
  --outputs html,json

echo "✅ Benchmark complete. Check 'benchmarks/' for the latency/throughput reports."
