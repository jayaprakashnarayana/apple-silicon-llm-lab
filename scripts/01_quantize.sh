#!/usr/bin/env bash
set -e

FAST_PATH=0
if [ "$1" == "--fast" ]; then
    FAST_PATH=1
fi

MODEL_DIR="models"
mkdir -p $MODEL_DIR

echo "=== Phase 1: Acquire & Quantize ==="

if [ $FAST_PATH -eq 1 ]; then
    echo "Using FAST PATH: Downloading pre-quantized model"
    HF_REPO="mlx-community/Qwen3-14B-4bit"
    DEST_DIR="$MODEL_DIR/Qwen3-14B-4bit"
    
    echo "Downloading $HF_REPO to $DEST_DIR..."
    uv run hf download $HF_REPO --local-dir $DEST_DIR
    echo "✅ Fast path complete. Model size:"
    du -sh $DEST_DIR
else
    echo "Using FULL PATH: Downloading and quantizing model"
    HF_REPO="Qwen/Qwen3-14B"
    DEST_DIR="$MODEL_DIR/Qwen3-14B-4bit"
    FP16_DIR="$MODEL_DIR/Qwen3-14B-FP16"
    
    echo "Step 1: Downloading FP16 model ($HF_REPO)..."
    uv run hf download $HF_REPO --local-dir $FP16_DIR
    echo "FP16 model size on disk:"
    du -sh $FP16_DIR
    
    echo "Step 2: Quantizing to 4-bit with mlx_lm..."
    # The --q-bits 4 and -q flag generates a 4-bit quantized MLX model
    uv run mlx_lm.convert --hf-path $FP16_DIR -q --q-bits 4 --mlx-path $DEST_DIR
    
    echo "✅ Quantization complete. 4-bit model size on disk:"
    du -sh $DEST_DIR
    
    echo "Size comparison:"
    echo "Before (FP16): $(du -sh $FP16_DIR | cut -f1)"
    echo "After (4-bit): $(du -sh $DEST_DIR | cut -f1)"
fi
