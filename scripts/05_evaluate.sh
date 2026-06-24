#!/usr/bin/env bash
set -e

echo "=== Phase 5: Evaluate ==="
mkdir -p eval

echo "Checking if vLLM server is responding..."
if ! curl -s http://localhost:8000/v1/models > /dev/null; then
  echo "❌ Error: vLLM server is not running on http://localhost:8000"
  echo "Run 'scripts/02_serve.sh' in another terminal."
  exit 1
fi

echo "Running LM-Eval Harness against the 4-bit model on GSM8K (limit 10 for speed)..."
uv run lm_eval \
  --model local-chat-completions \
  --model_args model=models/Qwen3-14B-4bit,base_url=http://localhost:8000/v1/chat/completions \
  --tasks gsm8k \
  --limit 10 \
  --output_path eval/

echo "✅ Evaluation complete. Check 'eval/' for accuracy metrics."
