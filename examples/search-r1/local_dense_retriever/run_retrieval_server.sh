#!/usr/bin/env bash
# Deploy / run the local dense retrieval server (FastAPI on port 8000).
#
# Prerequisites:
#   1. FAISS index and corpus. Example (wiki-18):
#      python download.py --save_path /path/to/data
#      Then build index or use pre-built index (e.g. e5_Flat.index) and corpus (e.g. wiki-18.jsonl).
#   2. Install deps: pip install -r requirements-retrieval.txt
#
# Usage:
#   ./run_retrieval_server.sh
#   INDEX_PATH=/path/to/e5_Flat.index CORPUS_PATH=/path/to/corpus.jsonl ./run_retrieval_server.sh
#   FAISS_GPU=1 ./run_retrieval_server.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Config (override with env)
INDEX_PATH="${INDEX_PATH:-/data/users/leitian/wiki2018/e5_Flat.index}"
CORPUS_PATH="${CORPUS_PATH:-/data/users/leitian/wiki2018/wiki-18.jsonl}"
TOPK="${TOPK:-3}"
RETRIEVER_NAME="${RETRIEVER_NAME:-e5}"
RETRIEVER_MODEL="${RETRIEVER_MODEL:-intfloat/e5-base-v2}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

# Optional: use GPU for FAISS
FAISS_GPU_ARG=""
if [[ "${FAISS_GPU}" == "1" || "${FAISS_GPU}" == "true" || "${FAISS_GPU}" == "yes" ]]; then
  FAISS_GPU_ARG="--faiss_gpu"
fi

if [[ ! -f "$INDEX_PATH" ]]; then
  echo "[ERROR] Index not found: $INDEX_PATH"
  echo "        Set INDEX_PATH or run download.py and build index."
  exit 1
fi
if [[ ! -f "$CORPUS_PATH" ]]; then
  echo "[ERROR] Corpus not found: $CORPUS_PATH"
  echo "        Set CORPUS_PATH or run download.py and extract corpus."
  exit 1
fi

echo "[INFO] Starting retrieval server at http://${HOST}:${PORT}"
echo "       index_path=$INDEX_PATH"
echo "       corpus_path=$CORPUS_PATH"
echo "       topk=$TOPK retriever=$RETRIEVER_NAME model=$RETRIEVER_MODEL"
exec python retrieval_server.py \
  --index_path "$INDEX_PATH" \
  --corpus_path "$CORPUS_PATH" \
  --topk "$TOPK" \
  --retriever_name "$RETRIEVER_NAME" \
  --retriever_model "$RETRIEVER_MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --faiss_gpu \
