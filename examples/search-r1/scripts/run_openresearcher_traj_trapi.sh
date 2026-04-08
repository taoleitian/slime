#!/usr/bin/env bash
# Run OpenResearcher tool-trajectory inference with Azure OpenAI (TRAPI) backend.
#
# Usage:
#   INPUT=/home/v-leitiantao/code/slime/openresearcher_sft/train.jsonl \
#   OUTPUT=/home/v-leitiantao/code/slime/openresearcher_sft/tool_trajectory_trapi.jsonl \
#   MAX_SAMPLES=200 ROLLOUTS_PER_SAMPLE=4 CONCURRENCY=8 \
#   bash examples/search-r1/scripts/run_openresearcher_traj_trapi.sh
#
# Optional tokenizer/model env:
#   TOKENIZER_MODEL_PATH or MODEL_PATH or TEACHER_MODEL_PATH
#   (required only when generate module needs HF tokenizer state)
#
# Optional env:
#   INPUT, OUTPUT, MAX_SAMPLES, START_INDEX,
#   MAX_TURNS, MAX_TOTAL_INPUT_TOKENS, MAX_NEW_TOKENS,
#   TEMPERATURE, TOP_P, TOP_K,
#   CONCURRENCY, ROLLOUTS_PER_SAMPLE, RESUME,
#   SEARCH_R1_LLM_BACKEND (default: azure),
#   SEARCH_R1_GENERATE_MODULE (default: search_agent_api),
#   TRAPI_SCOPE, TRAPI_APIPATH, TRAPI_API_VERSION, TRAPI_ENDPOINT, TRAPI_MODEL

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SEARCH_R1_DIR="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
ROOT_DIR="$(cd -- "${SEARCH_R1_DIR}/../.." &>/dev/null && pwd)"
cd "${ROOT_DIR}"

INPUT="${INPUT:-${ROOT_DIR}/openresearcher_sft/train.jsonl}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/openresearcher_sft/tool_trajectory_trapi.jsonl}"

MODEL_PATH="${TOKENIZER_MODEL_PATH:-${MODEL_PATH:-${TEACHER_MODEL_PATH:-}}}"

MAX_SAMPLES="${MAX_SAMPLES:-1000}"
START_INDEX="${START_INDEX:-0}"
MAX_TURNS="${MAX_TURNS:-40}"
MAX_TOTAL_INPUT_TOKENS="${MAX_TOTAL_INPUT_TOKENS:-32000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-20}"
CONCURRENCY="${CONCURRENCY:-8}"
ROLLOUTS_PER_SAMPLE="${ROLLOUTS_PER_SAMPLE:-16}"
RESUME="${RESUME:-1}"

export SEARCH_R1_LLM_BACKEND="${SEARCH_R1_LLM_BACKEND:-azure}"
export SEARCH_R1_GENERATE_MODULE="${SEARCH_R1_GENERATE_MODULE:-search_agent_api}"

if [[ "${SEARCH_R1_GENERATE_MODULE}" != "search_agent_api" && -z "${MODEL_PATH}" ]]; then
  echo "[ERROR] TOKENIZER_MODEL_PATH (or MODEL_PATH / TEACHER_MODEL_PATH) is required for module ${SEARCH_R1_GENERATE_MODULE}."
  exit 1
fi

if [[ ! -f "${INPUT}" ]]; then
  echo "[ERROR] input not found: ${INPUT}"
  exit 1
fi

DUMMY_TEACHER_URL="${TEACHER_INFER_URLS:-http://127.0.0.1:1/generate}"

mkdir -p "$(dirname -- "${OUTPUT}")"

echo "[INFO] ROOT_DIR=${ROOT_DIR}"
echo "[INFO] INPUT=${INPUT}"
echo "[INFO] OUTPUT=${OUTPUT}"
echo "[INFO] MODEL_PATH=${MODEL_PATH:-<not-required>}"
echo "[INFO] SEARCH_R1_LLM_BACKEND=${SEARCH_R1_LLM_BACKEND}"
echo "[INFO] SEARCH_R1_GENERATE_MODULE=${SEARCH_R1_GENERATE_MODULE}"
echo "[INFO] TRAPI_ENDPOINT=${TRAPI_ENDPOINT:-<default>}"
echo "[INFO] TRAPI_MODEL=${TRAPI_MODEL:-<default>}"
echo "[INFO] MAX_SAMPLES=${MAX_SAMPLES} ROLLOUTS_PER_SAMPLE=${ROLLOUTS_PER_SAMPLE} CONCURRENCY=${CONCURRENCY}"

CMD=(
  python3 examples/search-r1/scripts/infer_openresearcher_sft_tool_traj.py
  --input "${INPUT}"
  --output "${OUTPUT}"
  --model "${MODEL_PATH}"
  --generate-module "${SEARCH_R1_GENERATE_MODULE}"
  --teacher-urls "${DUMMY_TEACHER_URL}"
  --max-samples "${MAX_SAMPLES}"
  --start-index "${START_INDEX}"
  --max-turns "${MAX_TURNS}"
  --max-total-input-tokens "${MAX_TOTAL_INPUT_TOKENS}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
  --temperature "${TEMPERATURE}"
  --top-p "${TOP_P}"
  --top-k "${TOP_K}"
  --concurrency "${CONCURRENCY}"
  --rollouts-per-sample "${ROLLOUTS_PER_SAMPLE}"
)

if [[ "${RESUME}" == "1" ]]; then
  CMD+=(--resume)
fi

echo "[INFO] command:"
printf ' %q' "${CMD[@]}"
echo

"${CMD[@]}"

echo "[DONE] trajectory file: ${OUTPUT}"
