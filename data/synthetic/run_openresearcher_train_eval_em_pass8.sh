#!/bin/bash
# =============================================================================
# Single-turn infer with EM check + pass@8 (no model-based judge).
# Uses infer_openresearcher_train.py with em_check and --n-samples 8.
#
# Multi-GPU (distributed infer, same pattern as run_openresearcher_train_eval_search_agent.sh):
#   - Slices input (START_INDEX, MAX_SAMPLES) to a temp jsonl
#   - Runs NUM_SHARDS jobs in parallel; each job uses 1 GPU (NUM_REPLICAS=1) and
#     infer_openresearcher_train.py --num-shards / --shard-id (global index:
#     BASE_SAMPLE_INDEX + row_in_slice).
#   - Merges shard jsonl sorted by sample_index.
#
# Single shard (one GPU, no merge):
#   NUM_SHARDS=1 bash data/synthetic/run_openresearcher_train_eval_em_pass8.sh
#
# Usage:
#   bash run_openresearcher_train_eval_em_pass8.sh
#   NUM_SHARDS=8 bash run_openresearcher_train_eval_em_pass8.sh
#   SAMPLE_NUM=200 bash run_openresearcher_train_eval_em_pass8.sh   # subsample slice (--limit)
#
# Env:
#   NUM_SHARDS        Parallel jobs (default 8). Use 1 for one worker / one GPU.
#   SHARD_WORKDIR     Temp dir for slice + shard outputs (default: mktemp)
#   SHARD_BASE_PORT   First server port for shard 0 (default 8003)
#   PORT_STRIDE       Port gap per shard (default 20)
#   BACKEND           vllm | sglang (default sglang)
#   MODEL, DATA, OUT, START_INDEX, MAX_SAMPLES, SAMPLE_NUM (alias LIMIT), ...
#   KEEP_SHARD_WORKDIR  If 1, keep workdir after success
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$SCRIPT_DIR"

NUM_SHARDS="${NUM_SHARDS:-8}"
SHARD_BASE_PORT="${SHARD_BASE_PORT:-8003}"
PORT_STRIDE="${PORT_STRIDE:-20}"
KEEP_SHARD_WORKDIR="${KEEP_SHARD_WORKDIR:-0}"

MODEL="/data/users/leitian/ckpt/slime-opd-openresearcher/grpo_5hop/ckpt//iter_0000049_hf"

BACKEND="${BACKEND:-sglang}"
TP_SIZE="${TP_SIZE:-1}"
GPU_MEM="${GPU_MEM:-0.7}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
QUESTION_FIELD="${QUESTION_FIELD:-question}"
GOLD_FIELD="${GOLD_FIELD:-answer}"
N_SAMPLES=8
SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.85}"
SGLANG_MAX_RUNNING_REQUESTS="${SGLANG_MAX_RUNNING_REQUESTS:-64}"
SGLANG_DTYPE="${SGLANG_DTYPE:-bfloat16}"
EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS:---chunked-prefill-size 4096}"

DATA=/root/slime/data/synthetic/multi-doc/multi_doc.jsonl
OUT="${OUT:-$REPO_ROOT/data/synthetic/hop/5hop_jf_split/multi_doc_em_pass8.jsonl}"
START_INDEX="${START_INDEX:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-999999999}"
SAMPLE_NUM="${SAMPLE_NUM:-${LIMIT:-}}"

# Same as worker: pod env may still set NUM_REPLICAS=128 from the old single-file script.
if [ "${NUM_REPLICAS:-}" = "128" ]; then
    echo "NOTE: Ignoring NUM_REPLICAS=128 (legacy default). Using 1 unless you set NUM_REPLICAS to another value before this script."
    NUM_REPLICAS=1
fi

export PATH="$HOME/.local/bin:$PATH"
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

if [ ! -f "$DATA" ]; then
    echo -e "${RED}ERROR: input not found: $DATA${NC}"
    exit 1
fi
if [ ! -d "$MODEL" ]; then
    echo -e "${RED}ERROR: model path not found: $MODEL${NC}"
    exit 1
fi

if [ "$NUM_SHARDS" -lt 1 ]; then
    echo "ERROR: NUM_SHARDS must be >= 1"
    exit 1
fi

WORKER="${SCRIPT_DIR}/run_openresearcher_train_eval_em_pass8_worker.sh"
if [ ! -f "$WORKER" ]; then
    echo "ERROR: missing $WORKER"
    exit 1
fi

SHARD_WORKDIR="${SHARD_WORKDIR:-$(mktemp -d "${SCRIPT_DIR}/em_pass8_shards_XXXXXX")}"
echo "Shard workdir: $SHARD_WORKDIR"

SLICE="$SHARD_WORKDIR/input_slice.jsonl"
tail -n "+$((START_INDEX + 1))" "$DATA" | head -n "$MAX_SAMPLES" > "$SLICE"

TOTAL_LINES=$(wc -l < "$SLICE" | tr -d ' ')
echo "Lines after START_INDEX=$START_INDEX, MAX_SAMPLES=$MAX_SAMPLES: $TOTAL_LINES"

LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs}"
mkdir -p "$LOG_DIR" "$(dirname "$OUT")"

# --- single GPU: one worker, full slice, no --num-shards split ---
if [ "$NUM_SHARDS" -eq 1 ]; then
    export MODEL BACKEND TP_SIZE GPU_MEM MAX_MODEL_LEN QUESTION_FIELD GOLD_FIELD N_SAMPLES
    export SGLANG_MEM_FRACTION_STATIC SGLANG_MAX_RUNNING_REQUESTS SGLANG_DTYPE EXTRA_SGLANG_ARGS
    export INCLUDE_VLLM_RAW="${INCLUDE_VLLM_RAW:-0}"
    export INFER_WORKERS="${INFER_WORKERS:-}"
    export NUM_REPLICAS="${NUM_REPLICAS:-1}"
    export GPU_OFFSET="${GPU_OFFSET:-0}"
    export BASE_PORT="$SHARD_BASE_PORT"
    export DATA="$SLICE"
    export OUT="$OUT"
    export LOG_DIR="$LOG_DIR"
    export NUM_SHARDS=1
    export SHARD_ID=0
    export BASE_SAMPLE_INDEX="$START_INDEX"
    export SAMPLE_NUM
    bash "$WORKER"
    if [ "$KEEP_SHARD_WORKDIR" != "1" ]; then
        rm -rf "$SHARD_WORKDIR"
    fi
    echo -e "\n${YELLOW}Computing pass@8 summary from output...${NC}"
    python3 - "$OUT" <<'PY'
import json
import sys

path = sys.argv[1]
total = 0
passed = 0
first_em_sum = 0
with open(path, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        total += 1
        row = json.loads(line)
        if int(row.get("pass_at_n_em_check", 0)) == 1:
            passed += 1
        if int(row.get("em_check", 0)) == 1:
            first_em_sum += 1

pass_rate = (passed / total) if total else 0.0
first_acc = (first_em_sum / total) if total else 0.0
print(f"Total: {total}")
print(f"pass@8 (em_check): {passed}/{total} = {pass_rate:.4f}")
print(f"top1 EM (em_check): {first_em_sum}/{total} = {first_acc:.4f}")
PY
    echo -e "\n${GREEN}============================================${NC}"
    echo -e "${GREEN} Done.${NC}"
    echo -e "${GREEN} Results: $OUT${NC}"
    echo -e "${GREEN}============================================${NC}"
    exit 0
fi

echo "============================================"
echo " EM pass@8 sharded infer (global_idx % $NUM_SHARDS)"
echo "============================================"
echo " Backend:       $BACKEND"
echo " Model:         $MODEL"
echo " Shards:        $NUM_SHARDS (1 GPU + servers per shard)"
echo " Slice lines:   $TOTAL_LINES"
echo " Base index:    $START_INDEX"
echo " Output:        $OUT"
echo " Workdir:       $SHARD_WORKDIR"
echo "============================================"

pids=()
for i in $(seq 0 $((NUM_SHARDS - 1))); do
    (
        set -euo pipefail
        export MODEL BACKEND TP_SIZE GPU_MEM MAX_MODEL_LEN QUESTION_FIELD GOLD_FIELD N_SAMPLES
        export SGLANG_MEM_FRACTION_STATIC SGLANG_MAX_RUNNING_REQUESTS SGLANG_DTYPE EXTRA_SGLANG_ARGS
        export INCLUDE_VLLM_RAW="${INCLUDE_VLLM_RAW:-0}"
        export INFER_WORKERS="${INFER_WORKERS:-}"
        export NUM_REPLICAS=1
        export GPU_OFFSET="$i"
        export BASE_PORT=$((SHARD_BASE_PORT + i * PORT_STRIDE))
        export DATA="$SLICE"
        export OUT="$SHARD_WORKDIR/shard_${i}.jsonl"
        export LOG_DIR="$SHARD_WORKDIR/shard_${i}_logs"
        export NUM_SHARDS="$NUM_SHARDS"
        export SHARD_ID="$i"
        export BASE_SAMPLE_INDEX="$START_INDEX"
        export SAMPLE_NUM
        echo "[shard $i] GPU_OFFSET=$GPU_OFFSET BASE_PORT=$BASE_PORT -> $SHARD_WORKDIR/shard_${i}.jsonl"
        bash "$WORKER"
    ) &
    pids+=($!)
done

failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        failed=1
    fi
done

if [ "$failed" -ne 0 ]; then
    echo -e "${RED}ERROR: one or more shards failed. Logs under $SHARD_WORKDIR/shard_*_logs/${NC}"
    exit 1
fi

export MERGE_OUT="$OUT"
export MERGE_DIR="$SHARD_WORKDIR"
export MERGE_SHARDS="$NUM_SHARDS"
python3 - <<'PY'
import json
import os

out = os.environ["MERGE_OUT"]
root = os.environ["MERGE_DIR"]
n = int(os.environ["MERGE_SHARDS"])
records = []
for i in range(n):
    fp = os.path.join(root, f"shard_{i}.jsonl")
    if not os.path.isfile(fp):
        continue
    with open(fp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass

records.sort(key=lambda x: int(x.get("sample_index", 10**12)))
os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
with open(out, "w", encoding="utf-8") as wf:
    for rec in records:
        wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"merged {len(records)} records -> {out}")
PY

if [ "$KEEP_SHARD_WORKDIR" != "1" ]; then
    rm -rf "$SHARD_WORKDIR"
    echo "Removed workdir."
else
    echo "Kept SHARD_WORKDIR=$SHARD_WORKDIR (KEEP_SHARD_WORKDIR=1)"
fi

echo -e "\n${YELLOW}Computing pass@8 summary from output...${NC}"
python3 - "$OUT" <<'PY'
import json
import sys

path = sys.argv[1]
total = 0
passed = 0
first_em_sum = 0
with open(path, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        total += 1
        row = json.loads(line)
        if int(row.get("pass_at_n_em_check", 0)) == 1:
            passed += 1
        if int(row.get("em_check", 0)) == 1:
            first_em_sum += 1

pass_rate = (passed / total) if total else 0.0
first_acc = (first_em_sum / total) if total else 0.0
print(f"Total: {total}")
print(f"pass@8 (em_check): {passed}/{total} = {pass_rate:.4f}")
print(f"top1 EM (em_check): {first_em_sum}/{total} = {first_acc:.4f}")
PY

echo -e "\n${GREEN}============================================${NC}"
echo -e "${GREEN} Done.${NC}"
echo -e "${GREEN} Results: $OUT${NC}"
echo -e "${GREEN}============================================${NC}"
