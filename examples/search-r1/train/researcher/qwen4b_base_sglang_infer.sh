#!/usr/bin/env bash
# Multi-GPU SGLang inference for Qwen3-4B base model using search_agent.generate
# (same Search-R1 tool loop as train/researcher/qwen4b_grpo.sh).
#
# Steps:
#   1) Start one SGLang server per GPU (TP=1) loading the base HF checkpoint.
#   2) Run examples/search-r1/scripts/search_agent_base_infer_to_jsonl.py to collect JSONL outputs.
#
# Aligns with qwen4b_grpo.sh: MODEL_DIR, DATA_DIR, PROMPT_DATA, RETRIEVAL_URL, rollout lengths.
#
# Usage (inside training pod / repo root):
#   export RETRIEVAL_URL="http://localhost:8000/"
#   bash examples/search-r1/train/researcher/qwen4b_base_sglang_infer.sh
#
# Optional env:
#   MODEL_PATH=/data/models/Qwen3-4B   # override default $MODEL_DIR/Qwen3-4B
#   GPUS=0,1,2,3,4,5,6,7   # default: 0-7
#   BASE_PORT=13149
#   PROMPT_DATA=...        # parquet or jsonl
#   OUTPUT=.../base_infer.jsonl
#   MAX_SAMPLES=100
#   MEM_FRACTION_STATIC=0.85

set -euo pipefail
pkill -9 sglang
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
# Repo root: examples/search-r1/train/researcher -> ../../../..
SLIME_DIR="$(cd -- "${SCRIPT_DIR}/../../../.." &>/dev/null && pwd)"
cd "$SLIME_DIR"

# ── Paths (same defaults as qwen4b_grpo.sh) ─────────────────────────────────
# Must export MODEL_PATH: start_sglang_per_gpu.sh runs in a child shell and only sees exported vars.
#export MODEL_PATH=/data/models/Qwen3-4B
export MODEL_PATH=/data/models/SearchAgent-8B-hq
export DATA_DIR="${DATA_DIR:-/data/users/leitian}"
export PROMPT_DATA=/home/v-leitiantao/code/slime/data/openresearcher_train/judge_false_train.jsonl
OUTPUT="${OUTPUT:-$DATA_DIR/ckpt/slime-grpo-open_verifiable/Qwen3-4B_base_infer/base_infer.jsonl}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
CONCURRENCY="${CONCURRENCY:-8}"

export RETRIEVAL_URL="${RETRIEVAL_URL:-http://localhost:8000/}"

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "[ERROR] Base model not found: $MODEL_PATH"
  echo "  Set MODEL_PATH or MODEL_DIR (default: $MODEL_DIR/Qwen3-4B)."
  exit 1
fi

if [[ ! -f "$PROMPT_DATA" ]]; then
  echo "[ERROR] PROMPT_DATA not found: $PROMPT_DATA"
  echo "  Example: export PROMPT_DATA=\$DATA_DIR/asearcher_en_no_math_train/train.parquet"
  exit 1
fi

# ── Start SGLang on each GPU ────────────────────────────────────────────────
export GPUS="${GPUS:-0,1,2,3}"
export BASE_PORT="${BASE_PORT:-13149}"
export MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"

bash "$SLIME_DIR/examples/search-r1/scripts/start_sglang_per_gpu.sh"

# start_sglang_per_gpu prints TEACHER_INFER_URLS; capture from last export hint
# shellcheck disable=SC2046
IFS=',' read -r -a _GPU_ARR <<< "${GPUS}"
NGPU="${#_GPU_ARR[@]}"
URLS=""
for ((i = 0; i < NGPU; i++)); do
  p=$((BASE_PORT + i))
  u="http://127.0.0.1:${p}/generate"
  if [[ -z "$URLS" ]]; then
    URLS="$u"
  else
    URLS="${URLS},${u}"
  fi
done
export TEACHER_INFER_URLS="$URLS"

echo "[INFO] TEACHER_INFER_URLS=$TEACHER_INFER_URLS"

# ── PYTHONPATH: search_agent + researcher imports ───────────────────────────
export PYTHONPATH="${SLIME_DIR}/examples/search-r1:${SCRIPT_DIR}:${PYTHONPATH:-}"

mkdir -p "$(dirname "$OUTPUT")"

CMD=(python3 "$SLIME_DIR/examples/search-r1/scripts/search_agent_base_infer_to_jsonl.py"
  --prompt-data "$PROMPT_DATA"
  --output "$OUTPUT"
  --model "$MODEL_PATH"
  --infer-urls "$TEACHER_INFER_URLS"
  --concurrency "$CONCURRENCY"
  --no-gold-in-prompt
  --search-r1-max-turns 20
)
if [[ -n "$MAX_SAMPLES" ]]; then
  CMD+=(--max-samples "$MAX_SAMPLES")
fi

echo "[INFO] Running: ${CMD[*]}"
"${CMD[@]}"

echo "[DONE] Wrote: $OUTPUT"
