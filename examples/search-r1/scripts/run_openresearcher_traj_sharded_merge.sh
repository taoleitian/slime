#!/usr/bin/env bash
# Run sharded trajectory inference in parallel and merge outputs.
# Assumes SGLang services are already running.
#
# Example:
#   MODEL_PATH=/data/users/leitian/models/OpenResearcher-30B-A3B \
#   TEACHER_INFER_URLS=http://127.0.0.1:13116/generate,http://127.0.0.1:13117/generate,http://127.0.0.1:13118/generate,http://127.0.0.1:13119/generate,http://127.0.0.1:13120/generate,http://127.0.0.1:13121/generate,http://127.0.0.1:13122/generate,http://127.0.0.1:13123/generate \
#   OUTPUT=/data/users/leitian/rollout/openresearcher/openresearcher_sft/tool_trajectory_top1000_r16.jsonl \
#   bash examples/search-r1/scripts/run_openresearcher_traj_sharded_merge.sh

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
cd "${ROOT_DIR}"

INPUT="${INPUT:-${ROOT_DIR}/openresearcher_sft/train.jsonl}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/openresearcher_sft/tool_trajectory_top1000_r16.jsonl}"
MODEL_PATH="${MODEL_PATH:-${TEACHER_MODEL_PATH:-}}"
if [[ -z "${MODEL_PATH}" ]]; then
  echo "[ERROR] MODEL_PATH is required."
  exit 1
fi

BASE_PORT="${BASE_PORT:-13149}"
NUM_SERVERS="${NUM_SERVERS:-8}"
TEACHER_INFER_URLS="${TEACHER_INFER_URLS:-}"
MAX_SAMPLES="${MAX_SAMPLES:-1000}"
ROLLOUTS_PER_SAMPLE="${ROLLOUTS_PER_SAMPLE:-16}"
MAX_TURNS="${MAX_TURNS:-40}"
MAX_TOTAL_INPUT_TOKENS="${MAX_TOTAL_INPUT_TOKENS:-32000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-20}"
CONCURRENCY_PER_SHARD="${CONCURRENCY_PER_SHARD:-1}"
RESUME="${RESUME:-1}"

if [[ ! -f "${INPUT}" ]]; then
  echo "[ERROR] input not found: ${INPUT}"
  exit 1
fi

if [[ -z "${TEACHER_INFER_URLS}" ]]; then
  urls=""
  for i in $(seq 0 $((NUM_SERVERS - 1))); do
    u="http://127.0.0.1:$((BASE_PORT + i))/generate"
    if [[ -z "${urls}" ]]; then urls="${u}"; else urls="${urls},${u}"; fi
  done
  TEACHER_INFER_URLS="${urls}"
fi

IFS=',' read -r -a URLS <<< "${TEACHER_INFER_URLS}"
NUM_SHARDS="${#URLS[@]}"
if [[ "${NUM_SHARDS}" -lt 1 ]]; then
  echo "[ERROR] no teacher urls available"
  exit 1
fi

OUT_DIR="$(dirname -- "${OUTPUT}")"
BASE_NAME="$(basename -- "${OUTPUT}")"
STEM="${BASE_NAME%.jsonl}"
SHARD_DIR="${OUT_DIR}/${STEM}.shards"
mkdir -p "${SHARD_DIR}"

echo "[INFO] shards=${NUM_SHARDS} input=${INPUT} max_samples=${MAX_SAMPLES} rollouts=${ROLLOUTS_PER_SAMPLE}"

pids=()
declare -A PID_TO_SHARD
for i in "${!URLS[@]}"; do
  url="${URLS[$i]}"
  shard_out="${SHARD_DIR}/${STEM}.shard_${i}.jsonl"
  log_file="${SHARD_DIR}/${STEM}.shard_${i}.log"

  cmd=(
    python3 search-r1/scripts/infer_openresearcher_sft_tool_traj.py
    --input "${INPUT}"
    --output "${shard_out}"
    --model "${MODEL_PATH}"
    --teacher-urls "${url}"
    --max-samples "${MAX_SAMPLES}"
    --num-shards "${NUM_SHARDS}"
    --shard-id "${i}"
    --rollouts-per-sample "${ROLLOUTS_PER_SAMPLE}"
    --max-turns "${MAX_TURNS}"
    --max-total-input-tokens "${MAX_TOTAL_INPUT_TOKENS}"
    --max-new-tokens "${MAX_NEW_TOKENS}"
    --temperature "${TEMPERATURE}"
    --top-p "${TOP_P}"
    --top-k "${TOP_K}"
    --concurrency "${CONCURRENCY_PER_SHARD}"
  )
  if [[ "${RESUME}" == "1" ]]; then
    cmd+=(--resume)
  fi

  echo "[INFO] shard ${i}: ${url} -> ${shard_out}"
  "${cmd[@]}" >"${log_file}" 2>&1 &
  pid="$!"
  pids+=("${pid}")
  PID_TO_SHARD["${pid}"]="${i}"
done

failed=0
failed_shards=()
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failed=1
    failed_shards+=("${PID_TO_SHARD[${pid}]}")
  fi
done

if [[ "${failed}" -ne 0 ]]; then
  echo "[ERROR] one or more shard jobs failed. logs in ${SHARD_DIR}"
  for sid in "${failed_shards[@]}"; do
    log_file="${SHARD_DIR}/${STEM}.shard_${sid}.log"
    echo "[ERROR] ---- shard ${sid} log tail (${log_file}) ----"
    tail -n 80 "${log_file}" 2>/dev/null || true
  done
  exit 1
fi

export SHARD_DIR
export OUTPUT
python3 - <<'PY'
import json
import glob
import os

shard_dir = os.environ["SHARD_DIR"]
output = os.environ["OUTPUT"]
files = sorted(glob.glob(os.path.join(shard_dir, "*.jsonl")))
records = []
for fp in files:
    with open(fp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass

records.sort(key=lambda x: (int(x.get("sample_idx", 10**12)), int(x.get("rollout_id", 10**12))))
os.makedirs(os.path.dirname(os.path.abspath(output)) or ".", exist_ok=True)
with open(output, "w", encoding="utf-8") as wf:
    for rec in records:
        wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"merged {len(records)} records -> {output}")
PY

echo "[DONE] merged file: ${OUTPUT}"
echo "[DONE] shard logs/outputs: ${SHARD_DIR}"
