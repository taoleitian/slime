#!/bin/bash

# Preparation script for running on-policy distillation with 4 GPUs
# Downloads Qwen3-8B (student), Qwen3-32B (teacher), training data,
# and converts Qwen3-8B to torch_dist format.
#
# Usage: bash examples/on_policy_distillation/prepare-4gpu.sh

set -ex

MODEL_DIR=/data/models
DATA_DIR=/data

source /home/v-leitiantao/miniconda3/etc/profile.d/conda.sh
conda activate slime

mkdir -p $MODEL_DIR

# Download Qwen3-8B (student model)
if [ ! -f "$MODEL_DIR/Qwen3-8B/config.json" ]; then
    echo "Downloading Qwen3-8B..."
    huggingface-cli download Qwen/Qwen3-8B --local-dir $MODEL_DIR/Qwen3-8B
else
    echo "Qwen3-8B already exists at $MODEL_DIR/Qwen3-8B, skipping download."
fi

# Download Qwen3-32B (teacher model)
if [ ! -f "$MODEL_DIR/Qwen3-32B/config.json" ]; then
    echo "Downloading Qwen3-32B (~65GB, this will take a while)..."
    huggingface-cli download Qwen/Qwen3-32B --local-dir $MODEL_DIR/Qwen3-32B
else
    echo "Qwen3-32B already exists at $MODEL_DIR/Qwen3-32B, skipping download."
fi

# Download dapo-math-17k training dataset
if [ ! -f "$DATA_DIR/dapo-math-17k/dapo-math-17k.jsonl" ]; then
    echo "Downloading dapo-math-17k dataset..."
    huggingface-cli download --repo-type dataset zhuzilin/dapo-math-17k \
        --local-dir $DATA_DIR/dapo-math-17k
else
    echo "dapo-math-17k already exists at $DATA_DIR/dapo-math-17k, skipping download."
fi

# Convert Qwen3-8B to torch_dist format for use as reference model
if [ ! -d "$MODEL_DIR/Qwen3-8B_torch_dist" ]; then
    echo "Converting Qwen3-8B to torch_dist format..."
    source /home/v-leitiantao/code/slime/scripts/models/qwen3-8B.sh
    cd /home/v-leitiantao/code/slime
    PYTHONPATH=/home/v-leitiantao/code/Megatron-LM python tools/convert_hf_to_torch_dist.py \
        "${MODEL_ARGS[@]}" \
        --hf-checkpoint $MODEL_DIR/Qwen3-8B \
        --save $MODEL_DIR/Qwen3-8B_torch_dist
else
    echo "Qwen3-8B_torch_dist already exists at $MODEL_DIR/Qwen3-8B_torch_dist, skipping conversion."
fi

echo "=============================="
echo "Preparation complete!"
echo "  Student model:  $MODEL_DIR/Qwen3-8B"
echo "  Teacher model:  $MODEL_DIR/Qwen3-32B"
echo "  Training data:  $DATA_DIR/dapo-math-17k/dapo-math-17k.jsonl"
echo "  Ref model:      $MODEL_DIR/Qwen3-8B_torch_dist"
echo "=============================="
