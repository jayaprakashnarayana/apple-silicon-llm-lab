#!/usr/bin/env python3
import asyncio
import time
from openai import AsyncOpenAI
import urllib.request
import urllib.error
import sys

# Ensure server is running
try:
    urllib.request.urlopen("http://localhost:8000/v1/models")
except urllib.error.URLError:
    print("❌ Error: vLLM server is not running on http://localhost:8000.")
    print("Please run `scripts/02_serve.sh` in a separate terminal first.")
    sys.exit(1)

client = AsyncOpenAI(
    base_url="http://localhost:8000/v1",
    api_key="sk-local-vllm"
)

MODEL_NAME = "models/Qwen3-14B-4bit"

async def generate(prompt_id: int, prompt: str):
    print(f"[{prompt_id}] Sending request...")
    start_time = time.time()
    
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200,
        temperature=0.7,
        stream=True
    )
    
    first_token_time = None
    output = ""
    
    async for chunk in response:
        if first_token_time is None:
            first_token_time = time.time()
            ttft = (first_token_time - start_time) * 1000
            print(f"[{prompt_id}] First token received in {ttft:.1f}ms")
            
        if chunk.choices[0].delta.content:
            text = chunk.choices[0].delta.content
            output += text
            
    end_time = time.time()
    total_time = end_time - start_time
    tokens = len(output.split()) # Rough estimate
    tps = tokens / total_time
    
    print(f"[{prompt_id}] Finished in {total_time:.1f}s (~{tps:.1f} words/sec)")
    print(f"[{prompt_id}] Snippet: {output[:60]}...\n")

async def main():
    print("=== Phase 3: Smoke Test ===")
    
    print("\n--- 1. cURL Example ---")
    print("""Run this in your terminal to test directly:
curl -X POST "http://localhost:8000/v1/chat/completions" \\
     -H "Content-Type: application/json" \\
     -H "Authorization: Bearer sk-local" \\
     -d '{
       "model": "models/Qwen3-14B-4bit",
       "messages": [{"role": "user", "content": "What is continuous batching?"}],
       "max_tokens": 100
     }'
""")

    print("--- 2. Concurrent Requests Demo (Continuous Batching) ---")
    prompts = [
        "Explain quantum computing in one paragraph.",
        "Write a haiku about artificial intelligence.",
        "What are the benefits of paged attention in LLM serving?",
        "Write a short python function to compute fibonacci numbers."
    ]
    
    # Launch them concurrently
    tasks = [generate(i, prompt) for i, prompt in enumerate(prompts)]
    await asyncio.gather(*tasks)
    
    print("✅ Smoke test complete!")

if __name__ == "__main__":
    asyncio.run(main())
