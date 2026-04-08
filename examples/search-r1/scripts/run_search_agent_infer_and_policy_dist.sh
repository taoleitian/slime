#!/usr/bin/env bash
# One-click pipeline:
#   1) (optional) start ONE sglang service
#   2) run offline policy-distribution analysis + HTML (analysis-only)
#
# Default mode compares the SAME policy under different prompts:
#   - student URL: first service in TEACHER_INFER_URLS
#   - teacher URL: omitted (script auto reuses student URL)
#
# Required env:
#   MODEL_PATH   HuggingFace model path used by sglang + tokenizer
#   ROLLOUT_JSONL  Existing rollout JSONL that already contains response text
#
# Common usage:
#   MODEL_PATH=/data/models/Qwen3-4B \
#   SERVICE_GPU=0 \
#   TEACHER_WITH_HINT=1 TEACHER_WITH_SOURCE_DOCS=1 \
#   LOOKUP_JSONL=/home/v-leitiantao/code/slime/data/synthetic/multi-doc/1doc/level3_5hop_train.jsonl \
#   bash examples/search-r1/scripts/run_search_agent_infer_and_policy_dist.sh

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SEARCH_R1_DIR="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
ROOT_DIR="$(cd -- "${SEARCH_R1_DIR}/../.." &>/dev/null && pwd)"
cd "${ROOT_DIR}"

die() {
  echo "[ERROR] $*" >&2
  exit 1
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "Missing command: $1"
}

require_cmd bash
require_cmd python3
require_cmd curl

cleanup() {
  if [[ -n "${SGLANG_PID}" ]]; then
    if kill -0 "${SGLANG_PID}" >/dev/null 2>&1; then
      echo "[INFO] Stopping sglang server pid=${SGLANG_PID} ..."
      kill "${SGLANG_PID}" >/dev/null 2>&1 || true
      pkill -P "${SGLANG_PID}" >/dev/null 2>&1 || true
      sleep 1
    fi
  fi
}
trap cleanup EXIT

MODEL_PATH="${MODEL_PATH:-/data/models/Qwen3-4B-Thinking-2507}"
[[ -n "${MODEL_PATH}" ]] || die "MODEL_PATH is required."
[[ -d "${MODEL_PATH}" ]] || die "MODEL_PATH not found: ${MODEL_PATH}"

START_SERVERS="${START_SERVERS:-1}"
RUN_ANALYSIS="${RUN_ANALYSIS:-1}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-${SEARCH_R1_DIR}/outputs/policy_dist_${TIMESTAMP}}"
ROLLOUT_JSONL="${ROLLOUT_JSONL:-/data/users/leitian/ckpt/multi-doc-5hop_1doc/grpo_5hop_1doc_50/rollout/rollout_0373.jsonl}"

# Service settings
SERVICE_GPU="${SERVICE_GPU:-${GPUS:-}}"
BASE_PORT="${BASE_PORT:-13149}"
TP="${TP:-1}"
SGLANG_BIND_HOST="${SGLANG_BIND_HOST:-0.0.0.0}"
LOG_DIR="${LOG_DIR:-/tmp/sglang_per_gpu_logs}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.55}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-4}"
EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS:---chunked-prefill-size 1024}"
PYTORCH_CUDA_ALLOC_CONF_VALUE="${PYTORCH_CUDA_ALLOC_CONF_VALUE:-expandable_segments:True}"
SERVICE_PORT="${SERVICE_PORT:-${BASE_PORT}}"
SGLANG_PID=""
SGLANG_LOG_FILE="${LOG_DIR}/sglang_single_${SERVICE_PORT}.log"

# Analysis settings
ANALYSIS_TEACHER_URL="${ANALYSIS_TEACHER_URL:-}"
ANALYSIS_STUDENT_URL="${ANALYSIS_STUDENT_URL:-}"
ANALYSIS_MAX_LENGTH="${ANALYSIS_MAX_LENGTH:-0}"
ANALYSIS_CONCURRENCY="${ANALYSIS_CONCURRENCY:-1}"
ANALYSIS_TIMEOUT="${ANALYSIS_TIMEOUT:-180}"
ANALYSIS_OUT_DIR="${ANALYSIS_OUT_DIR:-${OUTPUT_DIR}/policy_dist}"
NO_PLOT="${NO_PLOT:-0}"
LOSS_MASK_ONLY="${LOSS_MASK_ONLY:-0}"

TEACHER_WITH_REFERENCE_GT="${TEACHER_WITH_REFERENCE_GT:-0}"
TEACHER_REFERENCE_GT_FIELD="${TEACHER_REFERENCE_GT_FIELD:-ground_truth}"
TEACHER_WITH_HINT="${TEACHER_WITH_HINT:-1}"
HINT_MAX_STEPS="${HINT_MAX_STEPS:-2}"
TEACHER_WITH_SOURCE_DOCS="${TEACHER_WITH_SOURCE_DOCS:-1}"
SOURCE_DOCS_FIELD="${SOURCE_DOCS_FIELD:-source_docs}"
LOOKUP_JSONL="${LOOKUP_JSONL:-/home/v-leitiantao/code/slime/data/synthetic/multi-doc/1doc/level3_5hop_train.jsonl}"
LOOKUP_OVERWRITE="${LOOKUP_OVERWRITE:-0}"
AUTO_ENABLE_TEACHER_HINT_DOCS_ON_SAME_POLICY="${AUTO_ENABLE_TEACHER_HINT_DOCS_ON_SAME_POLICY:-1}"

VIZ_HTML="${VIZ_HTML:-1}"
VIZ_SAMPLES="${VIZ_SAMPLES:-}"
VIZ_FIRST_N="${VIZ_FIRST_N:-20}"
# <=0 means show all aligned response tokens in HTML.
VIZ_MAX_TOKENS="${VIZ_MAX_TOKENS:-0}"
ANALYSIS_ONLY_VIZ_SAMPLES="${ANALYSIS_ONLY_VIZ_SAMPLES:-1}"
SAVE_LOGPROBS="${SAVE_LOGPROBS:-1}"

mkdir -p "${OUTPUT_DIR}" "${ANALYSIS_OUT_DIR}"

detect_single_gpu() {
  local candidate="${SERVICE_GPU}"
  if [[ -z "${candidate}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    candidate="$(nvidia-smi --query-gpu=index --format=csv,noheader | head -n 1 | tr -d ' ')"
  fi
  [[ -n "${candidate}" ]] || die "SERVICE_GPU is empty and cannot auto-detect GPU."
  # If user passed csv like "0,1,2", use the first GPU only.
  candidate="${candidate%%,*}"
  [[ "${candidate}" =~ ^[0-9]+$ ]] || die "Invalid SERVICE_GPU: ${candidate}"
  echo "${candidate}"
}

start_single_sglang_service() {
  local gpu="$1"
  mkdir -p "${LOG_DIR}"
  fuser -k "${SERVICE_PORT}/tcp" >/dev/null 2>&1 || true
  sleep 1
  echo "[INFO] Starting ONE sglang service: gpu=${gpu} port=${SERVICE_PORT} tp=${TP}"
  CUDA_VISIBLE_DEVICES="${gpu}" PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF_VALUE}" python3 -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --host "${SGLANG_BIND_HOST}" \
    --port "${SERVICE_PORT}" \
    --tp "${TP}" \
    --mem-fraction-static "${MEM_FRACTION_STATIC}" \
    --max-running-requests "${MAX_RUNNING_REQUESTS}" \
    ${EXTRA_SGLANG_ARGS} \
    > "${SGLANG_LOG_FILE}" 2>&1 &
  SGLANG_PID=$!
  echo "[INFO] sglang pid=${SGLANG_PID} log=${SGLANG_LOG_FILE}"

  local health_url="http://127.0.0.1:${SERVICE_PORT}/health_generate"
  local ok=0
  for _ in $(seq 1 240); do
    if curl -sf --max-time 2 "${health_url}" >/dev/null 2>&1; then
      ok=1
      break
    fi
    if ! kill -0 "${SGLANG_PID}" >/dev/null 2>&1; then
      echo "[ERROR] sglang exited early. Last log lines:" >&2
      tail -n 40 "${SGLANG_LOG_FILE}" >&2 || true
      return 1
    fi
    sleep 1
  done
  [[ "${ok}" == "1" ]] || {
    echo "[ERROR] sglang health check timeout: ${health_url}" >&2
    tail -n 40 "${SGLANG_LOG_FILE}" >&2 || true
    return 1
  }
  echo "[INFO] sglang healthy: ${health_url}"
}

pick_first_healthy_generate_url() {
  local urls_csv="$1"
  IFS=',' read -r -a urls <<< "${urls_csv}"
  for u in "${urls[@]}"; do
    local clean_u
    clean_u="$(echo "${u}" | xargs)"
    [[ -n "${clean_u}" ]] || continue
    local health="${clean_u%/generate}/health_generate"
    if curl -sf --max-time 2 "${health}" >/dev/null 2>&1; then
      echo "${clean_u}"
      return 0
    fi
  done
  return 1
}

if [[ "${START_SERVERS}" == "1" ]]; then
  SINGLE_GPU="$(detect_single_gpu)"
  start_single_sglang_service "${SINGLE_GPU}"
  export TEACHER_INFER_URLS="http://127.0.0.1:${SERVICE_PORT}/generate"
fi

if [[ -z "${TEACHER_INFER_URLS:-}" ]]; then
  export TEACHER_INFER_URLS="http://127.0.0.1:${SERVICE_PORT}/generate"
fi
[[ -n "${TEACHER_INFER_URLS:-}" ]] || die "TEACHER_INFER_URLS is empty."

IFS=',' read -r -a URLS_ARR <<< "${TEACHER_INFER_URLS}"
STUDENT_URL="${URLS_ARR[0]}"
[[ -n "${STUDENT_URL}" ]] || die "Cannot parse STUDENT_URL from TEACHER_INFER_URLS=${TEACHER_INFER_URLS}"

ANALYSIS_STUDENT_URL_EFFECTIVE="${ANALYSIS_STUDENT_URL}"
if [[ -z "${ANALYSIS_STUDENT_URL_EFFECTIVE}" ]]; then
  if healthy_url="$(pick_first_healthy_generate_url "${TEACHER_INFER_URLS}")"; then
    ANALYSIS_STUDENT_URL_EFFECTIVE="${healthy_url}"
  else
    ANALYSIS_STUDENT_URL_EFFECTIVE="${STUDENT_URL}"
    echo "[WARN] No healthy URL found in TEACHER_INFER_URLS; fallback to first URL: ${ANALYSIS_STUDENT_URL_EFFECTIVE}" >&2
  fi
fi

echo "[INFO] ROOT_DIR=${ROOT_DIR}"
echo "[INFO] MODEL_PATH=${MODEL_PATH}"
echo "[INFO] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[INFO] ROLLOUT_JSONL=${ROLLOUT_JSONL}"
echo "[INFO] TEACHER_INFER_URLS=${TEACHER_INFER_URLS}"
echo "[INFO] STUDENT_URL=${STUDENT_URL}"
echo "[INFO] ANALYSIS_STUDENT_URL_EFFECTIVE=${ANALYSIS_STUDENT_URL_EFFECTIVE}"

if [[ "${RUN_ANALYSIS}" == "1" ]]; then
  [[ -f "${ROLLOUT_JSONL}" ]] || die "ROLLOUT_JSONL not found for analysis: ${ROLLOUT_JSONL}"
  non_empty_resp_count="$(
python3 - "${ROLLOUT_JSONL}" <<'PY'
import json
import sys

p = sys.argv[1]
n = 0
with open(p, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if int(r.get("response_length", 0) or 0) > 0:
            n += 1
print(n)
PY
)"
  if [[ "${non_empty_resp_count}" == "0" ]]; then
    die "ROLLOUT_JSONL has zero non-empty responses (response_length=0 for all). Check infer limits and endpoint health before analysis."
  fi
  echo "[INFO] Non-empty responses in rollout: ${non_empty_resp_count}"

  # Same-policy comparison should differ by prompt:
  # student: base prompt; teacher: base + hint/docs.
  if [[ "${AUTO_ENABLE_TEACHER_HINT_DOCS_ON_SAME_POLICY}" == "1" ]]; then
    if [[ -z "${ANALYSIS_TEACHER_URL}" || "${ANALYSIS_TEACHER_URL}" == "${ANALYSIS_STUDENT_URL_EFFECTIVE}" ]]; then
      if [[ "${TEACHER_WITH_REFERENCE_GT}" != "1" && "${TEACHER_WITH_HINT}" != "1" && "${TEACHER_WITH_SOURCE_DOCS}" != "1" ]]; then
        echo "[WARN] same-policy mode detected and no teacher injection enabled; auto-enabling hint/docs for teacher." >&2
        TEACHER_WITH_HINT="1"
        TEACHER_WITH_SOURCE_DOCS="1"
      fi
    fi
  fi

  echo "[INFO] Teacher prompt injection effective: ref_gt=${TEACHER_WITH_REFERENCE_GT}, hint=${TEACHER_WITH_HINT}, source_docs=${TEACHER_WITH_SOURCE_DOCS}"
  ANALYSIS_HEALTH_URL="${ANALYSIS_STUDENT_URL_EFFECTIVE%/generate}/health_generate"
  if ! curl -sf --max-time 3 "${ANALYSIS_HEALTH_URL}" >/dev/null 2>&1; then
    echo "[ERROR] analysis service unhealthy: ${ANALYSIS_HEALTH_URL}" >&2
    if [[ -f "${SGLANG_LOG_FILE}" ]]; then
      echo "[ERROR] tail ${SGLANG_LOG_FILE}:" >&2
      tail -n 60 "${SGLANG_LOG_FILE}" >&2 || true
    fi
    die "Cannot run analysis because sglang service is down."
  fi

  echo "[INFO] Running policy distribution analysis ..."
  analysis_cmd=(
    python3 scripts/compute_search_agent_policy_dist_offline.py
    "${ROLLOUT_JSONL}"
    --student-model "${MODEL_PATH}"
    --student-url "${ANALYSIS_STUDENT_URL_EFFECTIVE}"
    --concurrency "${ANALYSIS_CONCURRENCY}"
    --timeout "${ANALYSIS_TIMEOUT}"
    -o "${ANALYSIS_OUT_DIR}"
  )
  if [[ "${ANALYSIS_MAX_LENGTH}" =~ ^-?[0-9]+$ ]] && (( ANALYSIS_MAX_LENGTH > 0 )); then
    analysis_cmd+=(--max-length "${ANALYSIS_MAX_LENGTH}")
  fi
  [[ -n "${ANALYSIS_TEACHER_URL}" ]] && analysis_cmd+=(--teacher-url "${ANALYSIS_TEACHER_URL}")
  [[ "${TEACHER_WITH_REFERENCE_GT}" == "1" ]] && analysis_cmd+=(--teacher-with-reference-gt --teacher-reference-gt-field "${TEACHER_REFERENCE_GT_FIELD}")
  [[ "${TEACHER_WITH_HINT}" == "1" ]] && analysis_cmd+=(--teacher-with-hint --hint-max-steps "${HINT_MAX_STEPS}")
  [[ "${TEACHER_WITH_SOURCE_DOCS}" == "1" ]] && analysis_cmd+=(--teacher-with-source-docs --source-docs-field "${SOURCE_DOCS_FIELD}")
  if [[ -n "${LOOKUP_JSONL}" ]]; then
    analysis_cmd+=(--lookup-jsonl "${LOOKUP_JSONL}")
    [[ "${LOOKUP_OVERWRITE}" == "1" ]] && analysis_cmd+=(--lookup-overwrite)
  fi
  [[ "${LOSS_MASK_ONLY}" == "1" ]] && analysis_cmd+=(--loss-mask-only)
  [[ "${NO_PLOT}" == "1" ]] && analysis_cmd+=(--no-plot)

  if [[ "${VIZ_HTML}" == "1" ]]; then
    analysis_cmd+=(--viz-html --viz-max-tokens "${VIZ_MAX_TOKENS}")
    if [[ -n "${VIZ_SAMPLES}" ]]; then
      viz_norm="$(echo "${VIZ_SAMPLES}" | tr ',' ' ')"
      read -r -a viz_arr <<< "${viz_norm}"
      if [[ ${#viz_arr[@]} -gt 0 ]]; then
        analysis_cmd+=(--viz-samples "${viz_arr[@]}")
      fi
    elif [[ "${VIZ_FIRST_N}" =~ ^[0-9]+$ ]] && [[ "${VIZ_FIRST_N}" -gt 0 ]]; then
      mapfile -t viz_arr < <(seq 0 $((VIZ_FIRST_N - 1)))
      analysis_cmd+=(--viz-samples "${viz_arr[@]}")
    fi
  fi
  if [[ "${ANALYSIS_ONLY_VIZ_SAMPLES}" == "1" ]] && [[ "${VIZ_HTML}" == "1" ]]; then
    analysis_cmd+=(--only-viz-samples)
  fi

  if [[ "${SAVE_LOGPROBS}" == "1" ]]; then
    analysis_cmd+=(--save-logprobs "${ANALYSIS_OUT_DIR}/rollout_with_logprobs.jsonl")
  fi

  echo "[CMD] ${analysis_cmd[*]}"
  "${analysis_cmd[@]}"
fi

echo "[DONE] Pipeline finished."
echo "[DONE] Rollout JSONL: ${ROLLOUT_JSONL}"
echo "[DONE] Analysis dir: ${ANALYSIS_OUT_DIR}"
