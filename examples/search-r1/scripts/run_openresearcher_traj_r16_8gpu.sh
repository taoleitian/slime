#!/usr/bin/env bash
# One-click pipeline:
# 1) start 8 sglang servers (1 GPU per server)
# 2) run tool-trajectory inference with round-robin over 8 /generate URLs
#
# Usage:
#   MODEL_PATH=/data/users/leitian/models/OpenResearcher-30B-A3B \
#   OUTPUT=/data/users/leitian/rollout/openresearcher/openresearcher_sft/tool_trajectory_top1000_r16.jsonl \
#   bash examples/search-r1/scripts/run_openresearcher_traj_r16_8gpu.sh
#
# Optional env:
#   INPUT=/root/slime/openresearcher_sft/train.jsonl
#   GPUS=0,1,2,3,4,5,6,7
#   BASE_PORT=13149
#   TP=1
#   EXECUTION_MODE=sharded   # sharded | single
#   CONCURRENCY=8
#   CONCURRENCY_PER_SHARD=1
#   MAX_SAMPLES=1000
#   ROLLOUTS_PER_SAMPLE=16
#   MAX_TURNS=40
#   MAX_TOTAL_INPUT_TOKENS=32000
#   MAX_NEW_TOKENS=4096
#   TEMPERATURE=0.0
#   TOP_P=1.0
#   TOP_K=-1
#   LOG_DIR=/tmp/sglang_per_gpu_logs
#   MEM_FRACTION_STATIC=0.85
#   MAX_RUNNING_REQUESTS=64
#   EXTRA_SGLANG_ARGS="--chunked-prefill-size 4096"
#   RESUME=1
#   STOP_SERVERS_AFTER_RUN=0

set -euo pipefail
pkill -f "sglang::" || true
pkill -f "raylet" || true
pkill -f "sglang.launch_server" || true

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
cd "${ROOT_DIR}"

MODEL_PATH="${MODEL_PATH:-${TEACHER_MODEL_PATH:-}}"
if [[ -z "${MODEL_PATH}" ]]; then
  echo "[ERROR] MODEL_PATH is required (or set TEACHER_MODEL_PATH)."
  exit 1
fi
if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "[ERROR] model path not found: ${MODEL_PATH}"
  exit 1
fi

INPUT="${INPUT:-/root/slime/openresearcher_sft/train.jsonl}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/openresearcher_sft/tool_trajectory_top1000_r16.jsonl}"

if [[ ! -f "${INPUT}" ]]; then
  echo "[ERROR] input not found: ${INPUT}"
  exit 1
fi

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
BASE_PORT="${BASE_PORT:-14123}"
TP="${TP:-1}"
CONCURRENCY="${CONCURRENCY:-8}"
CONCURRENCY_PER_SHARD="${CONCURRENCY_PER_SHARD:-1}"
EXECUTION_MODE="${EXECUTION_MODE:-sharded}"
MAX_SAMPLES="${MAX_SAMPLES:-1000}"
ROLLOUTS_PER_SAMPLE="${ROLLOUTS_PER_SAMPLE:-16}"
MAX_TURNS="${MAX_TURNS:-40}"
MAX_TOTAL_INPUT_TOKENS="${MAX_TOTAL_INPUT_TOKENS:-32000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:--1}"
RESUME="${RESUME:-0}"
STOP_SERVERS_AFTER_RUN="${STOP_SERVERS_AFTER_RUN:-0}"

LOG_DIR="${LOG_DIR:-/tmp/sglang_per_gpu_logs}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-64}"
EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS:---chunked-prefill-size 4096}"
DISABLE_RADIX_CACHE="${DISABLE_RADIX_CACHE:-0}"

mkdir -p "${LOG_DIR}"
mkdir -p "$(dirname -- "${OUTPUT}")"

IFS=',' read -r -a GPU_LIST <<< "${GPUS}"
NUM_GPUS="${#GPU_LIST[@]}"
if [[ "${TP}" -lt 1 ]]; then
  echo "[ERROR] TP must be >= 1, got ${TP}"
  exit 1
fi
if (( NUM_GPUS % TP != 0 )); then
  echo "[ERROR] number of GPUs (${NUM_GPUS}) must be divisible by TP (${TP})."
  exit 1
fi
NUM_SERVERS=$((NUM_GPUS / TP))

if [[ "${NUM_GPUS}" -ne 8 ]]; then
  echo "[WARN] GPUS has ${NUM_GPUS} entries, not 8."
fi

cleanup_servers() {
  echo "[INFO] stopping started sglang servers..."
  for i in "${!GPU_LIST[@]}"; do
    port=$((BASE_PORT + i))
    fuser -k "${port}/tcp" 2>/dev/null || true
  done
}

if [[ "${STOP_SERVERS_AFTER_RUN}" == "1" ]]; then
  trap cleanup_servers EXIT
fi

echo "[INFO] ROOT_DIR=${ROOT_DIR}"
echo "[INFO] MODEL_PATH=${MODEL_PATH}"
echo "[INFO] INPUT=${INPUT}"
echo "[INFO] OUTPUT=${OUTPUT}"
echo "[INFO] GPUS=${GPUS}"
echo "[INFO] BASE_PORT=${BASE_PORT} TP=${TP} NUM_SERVERS=${NUM_SERVERS}"

# Kill old processes on target ports
for i in "${!GPU_LIST[@]}"; do
  port=$((BASE_PORT + i))
  fuser -k "${port}/tcp" 2>/dev/null || true
done
sleep 1

# Start servers with GPU grouping by TP
for ((i=0; i<NUM_SERVERS; i++)); do
  start=$((i * TP))
  gpu_group=""
  for ((j=0; j<TP; j++)); do
    g="${GPU_LIST[$((start + j))]}"
    if [[ -z "${gpu_group}" ]]; then
      gpu_group="${g}"
    else
      gpu_group="${gpu_group},${g}"
    fi
  done
  port=$((BASE_PORT + i))
  log_file="${LOG_DIR}/sglang_${port}.log"
  echo "[INFO] starting sglang on gpus=${gpu_group} port=${port} tp=${TP} ..."
  launch_cmd=(
    python3 -m sglang.launch_server
    --model-path "${MODEL_PATH}"
    --host 0.0.0.0
    --port "${port}"
    --trust-remote-code
    --tp "${TP}"
    --mem-fraction-static "${MEM_FRACTION_STATIC}"
    --max-running-requests "${MAX_RUNNING_REQUESTS}"
    --dtype bfloat16
    --disable-radix-cache
  )

  if [[ -n "${EXTRA_SGLANG_ARGS}" ]]; then
    # shellcheck disable=SC2206
    extra_arr=(${EXTRA_SGLANG_ARGS})
    launch_cmd+=("${extra_arr[@]}")
  fi
  CUDA_VISIBLE_DEVICES="${gpu_group}" "${launch_cmd[@]}" > "${log_file}" 2>&1 &
  echo "[INFO] log: ${log_file}"
done

# Health checks
failed=0
for ((i=0; i<NUM_SERVERS; i++)); do
  port=$((BASE_PORT + i))
  url="http://127.0.0.1:${port}/health_generate"
  ok=0
  for _ in $(seq 1 240); do
    if curl -sf "${url}" >/dev/null; then
      echo "[INFO] healthy: ${url}"
      ok=1
      break
    fi
    sleep 1
  done
  if [[ "${ok}" -ne 1 ]]; then
    echo "[ERROR] health timeout: ${url}"
    failed=1
  fi
done

if [[ "${failed}" -ne 0 ]]; then
  echo "[ERROR] some sglang servers are not healthy."
  exit 1
fi

# Build urls for round-robin inference
TEACHER_INFER_URLS=""
for ((i=0; i<NUM_SERVERS; i++)); do
  port=$((BASE_PORT + i))
  url="http://127.0.0.1:${port}/generate"
  if [[ -z "${TEACHER_INFER_URLS}" ]]; then
    TEACHER_INFER_URLS="${url}"
  else
    TEACHER_INFER_URLS="${TEACHER_INFER_URLS},${url}"
  fi
done

export TEACHER_INFER_URLS
export TEACHER_MODEL_PATH="${MODEL_PATH}"
export RETRIEVAL_URL="http://localhost:8000/"

echo "[INFO] TEACHER_INFER_URLS=${TEACHER_INFER_URLS}"
if [[ -z "${RETRIEVAL_URL:-}" ]]; then
  echo "[WARN] RETRIEVAL_URL is not set. search tool may fail if default backend is unavailable."
fi

if [[ "${EXECUTION_MODE}" == "sharded" ]]; then
  echo "[INFO] execution mode: sharded (recommended)"
  shard_cmd=(
    bash /root/slime/examples/search-r1/scripts/run_openresearcher_traj_sharded_merge.sh
  )
  INPUT="${INPUT}" \
  OUTPUT="${OUTPUT}" \
  MODEL_PATH="${MODEL_PATH}" \
  TEACHER_INFER_URLS="${TEACHER_INFER_URLS}" \
  MAX_SAMPLES="${MAX_SAMPLES}" \
  ROLLOUTS_PER_SAMPLE="${ROLLOUTS_PER_SAMPLE}" \
  MAX_TURNS="${MAX_TURNS}" \
  MAX_TOTAL_INPUT_TOKENS="${MAX_TOTAL_INPUT_TOKENS}" \
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
  TEMPERATURE="${TEMPERATURE}" \
  TOP_P="${TOP_P}" \
  TOP_K="${TOP_K}" \
  CONCURRENCY_PER_SHARD="${CONCURRENCY_PER_SHARD}" \
  RESUME="${RESUME}" \
  "${shard_cmd[@]}"
else
  echo "[INFO] execution mode: single-process round-robin"
  CMD=(
    python3 examples/search-r1/scripts/infer_openresearcher_sft_tool_traj.py
    --input "${INPUT}"
    --output "${OUTPUT}"
    --model "${MODEL_PATH}"
    --teacher-urls "${TEACHER_INFER_URLS}"
    --max-samples "${MAX_SAMPLES}"
    --rollouts-per-sample "${ROLLOUTS_PER_SAMPLE}"
    --max-turns "${MAX_TURNS}"
    --max-total-input-tokens "${MAX_TOTAL_INPUT_TOKENS}"
    --max-new-tokens "${MAX_NEW_TOKENS}"
    --temperature "${TEMPERATURE}"
    --top-p "${TOP_P}"
    --top-k "${TOP_K}"
    --concurrency "${CONCURRENCY}"
  )
  if [[ "${RESUME}" == "1" ]]; then
    CMD+=(--resume)
  fi
  echo "[INFO] running inference command:"
  printf ' %q' "${CMD[@]}"
  echo
  "${CMD[@]}"
fi

echo "[DONE] trajectory file: ${OUTPUT}"
