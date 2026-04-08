#!/bin/bash
# Convert a Megatron (torch_dist) checkpoint to HuggingFace format on the pod,
# then optionally copy the result to local or blob.
#
# Run this **on the pod** (e.g. in tlt-search-master-0) where /data/models exists.
#
# Usage:
#   # On the pod: convert iter_0000049 to HF (output under /data/models/...)
#   bash examples/search-r1/scripts/convert_iter_to_hf.sh
#
#   # Custom paths (on the pod)
#   INPUT_ITER=/data/models/Qwen3-4B_search_r1_opd_32b_aworld/iter_0000049 \
#   OUTPUT_HF=/data/models/Qwen3-4B_search_r1_opd_32b_aworld_iter49_hf \
#   bash examples/search-r1/scripts/convert_iter_to_hf.sh
#d
# After conversion, to download the HF model to your local machine (run on **local**):
#   kubectl cp bonete54/tlt-search-master-0:/data/models/Qwen3-4B_search_r1_opd_32b_aworld_iter49_hf ./Qwen3-4B_search_r1_opd_32b_aworld_iter49_hf
#
# Or use the helper script:
#   bash scripts/kubectl-cp-from-pod.sh /data/models/Qwen3-4B_search_r1_opd_32b_aworld_iter49_hf ./Qwen3-4B_search_r1_opd_32b_aworld_iter49_hf

set -euo pipefail

SLIME_DIR="${SLIME_DIR:-/root/slime}"
# Megatron checkpoint dir (torch_dist iter)
INPUT_ITER="${INPUT_ITER:-/data/users/leitian/ckpt/slime-grpo-openresearcher-8B/grpo_5hop/ckpt/iter_0000099}"
# Original Qwen3-4B HF dir (for config.json, tokenizer, etc.)
ORIGIN_HF_DIR=/data/users/leitian/models/Qwen3-4B-OpenResearcher-chat
# Output HF dir
OUTPUT_HF_DIR="${OUTPUT_HF_DIR:-/data/users/leitian/ckpt/slime-grpo-openresearcher-8B/grpo_5hop/99_hf/}"

if [[ ! -d "$INPUT_ITER" ]]; then
    echo "Error: input iter not found: $INPUT_ITER"
    exit 1
fi
if [[ ! -d "$ORIGIN_HF_DIR" ]]; then
    echo "Error: origin HF dir not found (for config/tokenizer): $ORIGIN_HF_DIR"
    exit 1
fi
if [[ ! -f "$SLIME_DIR/tools/convert_torch_dist_to_hf.py" ]]; then
    echo "Error: slime not found at $SLIME_DIR (run from pod with /root/slime or set SLIME_DIR)"
    exit 1
fi

echo "Converting Megatron checkpoint to HuggingFace format..."
echo "  input (torch_dist): $INPUT_ITER"
echo "  origin HF (config): $ORIGIN_HF_DIR"
echo "  output (HF):       $OUTPUT_HF_DIR"

cd "$SLIME_DIR"
python3 tools/convert_torch_dist_to_hf.py \
    --input-dir "$INPUT_ITER" \
    --output-dir "$OUTPUT_HF_DIR" \
    --origin-hf-dir "$ORIGIN_HF_DIR" \
    -f

echo ""
echo "Done. HF model saved to: $OUTPUT_HF_DIR"
echo ""
echo "To download to your local machine (run on local):"
echo "  kubectl cp bonete54/tlt-search-master-0:${OUTPUT_HF_DIR} ./$(basename "$OUTPUT_HF_DIR")"
echo "  # or: bash scripts/kubectl-cp-from-pod.sh ${OUTPUT_HF_DIR} ./$(basename "$OUTPUT_HF_DIR")"
