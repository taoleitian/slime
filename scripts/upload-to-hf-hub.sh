#!/bin/bash
# Upload local files to a private HuggingFace Hub repo as a transfer relay.
# Then download from inside the pod (much faster than kubectl cp).
#
# Prerequisites:
#   pip install huggingface_hub
#   huggingface-cli login   # paste your HF token
#
# Usage:
#   bash scripts/upload-to-hf-hub.sh

set -ex

HF_REPO="${HF_REPO:-$(huggingface-cli whoami | head -1)/slime-data-transfer}"

echo "=============================================="
echo " Uploading to HuggingFace Hub: ${HF_REPO}"
echo "=============================================="

# Create private repo (idempotent)
python3 -c "
from huggingface_hub import create_repo
create_repo('${HF_REPO}', repo_type='model', private=True, exist_ok=True)
print('Repo ready: ${HF_REPO}')
"

echo "[1/2] Uploading Qwen3-4B_torch_dist (~7.5G)..."
huggingface-cli upload "${HF_REPO}" \
    /data/models/Qwen3-4B_torch_dist \
    Qwen3-4B_torch_dist \
    --repo-type model

echo "[2/2] Uploading wiki2018 (~74G)..."
huggingface-cli upload "${HF_REPO}" \
    /data/wiki2018 \
    wiki2018 \
    --repo-type model \
    --exclude "*.log"

echo ""
echo "=============================================="
echo " Upload complete!"
echo " Repo: https://huggingface.co/${HF_REPO}"
echo ""
echo " Now in the pod, run:"
echo "   python3 -c \\"from huggingface_hub import snapshot_download; snapshot_download('${HF_REPO}', local_dir='/data/hf_tmp', allow_patterns='Qwen3-4B_torch_dist/*')\\""
echo "   python3 -c \\"from huggingface_hub import snapshot_download; snapshot_download('${HF_REPO}', local_dir='/data/hf_tmp', allow_patterns='wiki2018/*')\\""
echo "=============================================="
