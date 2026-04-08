#!/bin/bash

# Preparation script for Search-R1 OPD: Qwen3-4B student + Qwen3-32B teacher
# Downloads Qwen3-4B, converts to torch_dist, and prepares the NQ+HotpotQA dataset.
#
# Prerequisites: Search-R1 repo must be cloned at $SEARCH_R1_DIR
#   git clone https://github.com/PeterGriffinJin/Search-R1.git /root/Search-R1
#   cd /root/Search-R1 && pip install -e . --no-deps && pip install tensordict
#
# Usage: bash examples/search-r1/prepare-search-r1-qwen3-4B-4gpu.sh

set -ex

MODEL_DIR=/data/models
DATA_DIR=/data
SEARCH_R1_DIR=${SEARCH_R1_DIR:-/root/Search-R1}
SLIME_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." &>/dev/null && pwd)"
MEGATRON_LM=${MEGATRON_LM:-/home/v-leitiantao/code/Megatron-LM}

source /home/v-leitiantao/miniconda3/etc/profile.d/conda.sh
conda activate slime

mkdir -p "$MODEL_DIR"
mkdir -p "$DATA_DIR/nq_hotpotqa_train"

# ── Download Qwen3-4B (student model) ─────────────────────────────────────────
if [ ! -f "$MODEL_DIR/Qwen3-4B/config.json" ]; then
    echo "Downloading Qwen3-4B..."
    huggingface-cli download Qwen/Qwen3-4B --local-dir "$MODEL_DIR/Qwen3-4B"
else
    echo "Qwen3-4B already exists at $MODEL_DIR/Qwen3-4B, skipping download."
fi

# ── Qwen3-32B (teacher) should already exist ──────────────────────────────────
if [ ! -f "$MODEL_DIR/Qwen3-32B/config.json" ]; then
    echo "Downloading Qwen3-32B (~65 GB, this will take a while)..."
    huggingface-cli download Qwen/Qwen3-32B --local-dir "$MODEL_DIR/Qwen3-32B"
else
    echo "Qwen3-32B already exists at $MODEL_DIR/Qwen3-32B, skipping download."
fi

# ── Convert Qwen3-4B to torch_dist format ─────────────────────────────────────
if [ ! -d "$MODEL_DIR/Qwen3-4B_torch_dist" ]; then
    echo "Converting Qwen3-4B to torch_dist format..."
    source "$SLIME_DIR/scripts/models/qwen3-4B.sh"
    cd "$SLIME_DIR"
    PYTHONPATH="$MEGATRON_LM" python tools/convert_hf_to_torch_dist.py \
        "${MODEL_ARGS[@]}" \
        --hf-checkpoint "$MODEL_DIR/Qwen3-4B" \
        --save "$MODEL_DIR/Qwen3-4B_torch_dist"
else
    echo "Qwen3-4B_torch_dist already exists, skipping conversion."
fi

# ── Download & process NQ + HotpotQA training data ────────────────────────────
if [ ! -f "$DATA_DIR/nq_hotpotqa_train/train.parquet" ]; then
    echo "Preparing NQ + HotpotQA dataset..."
    if [ ! -d "$SEARCH_R1_DIR" ]; then
        echo "Search-R1 repo not found at $SEARCH_R1_DIR."
        echo "Run: git clone https://github.com/PeterGriffinJin/Search-R1.git $SEARCH_R1_DIR"
        exit 1
    fi
    python "$SEARCH_R1_DIR/scripts/data_process/qa_search_train_merge.py" \
        --local_dir "$DATA_DIR/nq_hotpotqa_train" \
        --data_sources nq,hotpotqa
else
    echo "Training data already exists at $DATA_DIR/nq_hotpotqa_train/train.parquet, skipping."
fi

echo "=============================="
echo "Preparation complete!"
echo "  Student model:   $MODEL_DIR/Qwen3-4B"
echo "  Student ref:     $MODEL_DIR/Qwen3-4B_torch_dist"
echo "  Teacher model:   $MODEL_DIR/Qwen3-32B"
echo "  Training data:   $DATA_DIR/nq_hotpotqa_train/train.parquet"
echo "  Wiki-18 index:   /data/wiki2018/e5_Flat.index"
echo "  Wiki-18 corpus:  /data/wiki2018/wiki-18.jsonl"
echo "=============================="
echo ""
echo "Next steps:"
echo "  1. Start the retrieval server:"
echo "       conda activate retriever"
echo "       bash examples/search-r1/start_retrieval_server.sh"
echo "  2. Run training:"
echo "       bash examples/search-r1/run-search-r1-qwen3-4B-opd-4gpu.sh"
