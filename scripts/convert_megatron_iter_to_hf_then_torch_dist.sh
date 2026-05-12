#!/usr/bin/env bash
# Pipeline: Megatron torch_dist iter -> HuggingFace -> Megatron torch_dist (distributed training)
#
# Combines:
#   examples/search-r1/scripts/convert_iter_to_hf.sh  (iter -> HF)
#   scripts/convert-qwen3-4b-openresearcher-sft-to-torch-dist.sh  (HF -> torch_dist)
#
# Usage:
#   bash scripts/convert_megatron_iter_to_hf_then_torch_dist.sh
#
# Override via env (all optional except paths you need):
#   INPUT_ITER=/path/to/iter_0000049
#   ORIGIN_HF_DIR=/path/to/Qwen3-4B-base-hf   # config/tokenizer template for step 1
#   OUTPUT_HF_DIR=/path/to/out_hf           # default: ${INPUT_ITER}_hf
#   OUT_TORCH_DIST=/path/to/out_torch_dist    # default: ${INPUT_ITER}_torch_dist
#   SLIME_DIR, MEGATRON_PATH, NPROC
#   TOKENIZER_MODEL (default: OUTPUT_HF_DIR), TOKENIZER_TYPE (default: HuggingFaceTokenizer)
#
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SLIME_DIR="${SLIME_DIR:-${REPO_DIR}}"

export MEGATRON_PATH="${MEGATRON_PATH:-/root/Megatron-LM}"
NPROC="${NPROC:-8}"
root_input_path="/data/users/leitian/ckpt/4b_bcplus/self_k2_beta0.9_turn0.2_final4.0/ckpt/iter_0000349_hf"
# Step 1: Megatron iter (torch_dist)
INPUT_ITER="${INPUT_ITER:-${root_input_path}/iter_0000349}"
ORIGIN_HF_DIR="${ORIGIN_HF_DIR:-/data/users/leitian/models/Qwen3-4B-Thinking-2507}"
OUTPUT_HF_DIR="${OUTPUT_HF_DIR:-${INPUT_ITER}_hf}"
OUT_TORCH_DIST="${OUT_TORCH_DIST:-${INPUT_ITER}_torch_dist}"

TOKENIZER_MODEL="${TOKENIZER_MODEL:-${OUTPUT_HF_DIR}}"
TOKENIZER_TYPE="${TOKENIZER_TYPE:-HuggingFaceTokenizer}"

if [[ ! -d "$INPUT_ITER" ]]; then
  echo "Error: INPUT_ITER not found: $INPUT_ITER"
  exit 1
fi
if [[ ! -d "$ORIGIN_HF_DIR" ]]; then
  echo "Error: ORIGIN_HF_DIR not found (config/tokenizer for HF export): $ORIGIN_HF_DIR"
  exit 1
fi
if [[ ! -f "$SLIME_DIR/tools/convert_torch_dist_to_hf.py" ]]; then
  echo "Error: slime tools not found at $SLIME_DIR (set SLIME_DIR)"
  exit 1
fi
if [[ ! -f "$REPO_DIR/tools/convert_hf_to_torch_dist.py" ]]; then
  echo "Error: convert_hf_to_torch_dist.py not found under $REPO_DIR"
  exit 1
fi

echo "=== Step 1: Megatron (torch_dist) -> HuggingFace ==="
echo "  input iter:    $INPUT_ITER"
echo "  origin HF:     $ORIGIN_HF_DIR"
echo "  output HF:     $OUTPUT_HF_DIR"

cd "$SLIME_DIR"
python3 tools/convert_torch_dist_to_hf.py \
  --input-dir "$INPUT_ITER" \
  --output-dir "$OUTPUT_HF_DIR" \
  --origin-hf-dir "$ORIGIN_HF_DIR" \
  -f

echo ""
echo "=== Step 2: HuggingFace -> Megatron torch_dist ==="
echo "  HF checkpoint: $OUTPUT_HF_DIR"
echo "  save to:       $OUT_TORCH_DIST"
echo "  nproc:         $NPROC"

cd "${REPO_DIR}"
  source "${REPO_DIR}/scripts/models/qwen3-4B-Instruct-2507.sh"
  export PYTHONPATH="${MEGATRON_PATH}:${PYTHONPATH:-}"

torchrun --nproc_per_node "${NPROC}" tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "${OUTPUT_HF_DIR}" \
  --save "${OUT_TORCH_DIST}" \
  --tokenizer-model "${TOKENIZER_MODEL}" \
  --tokenizer-type "${TOKENIZER_TYPE}"

echo ""
echo "Done."
echo "  HF:         ${OUTPUT_HF_DIR}"
echo "  torch_dist: ${OUT_TORCH_DIST}"
