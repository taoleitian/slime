#!/bin/bash
# =============================================================================
# Multi-GPU search_agent infer:
#   - Slices input (START_INDEX, MAX_SAMPLES) to a temp jsonl
#   - Runs NUM_SHARDS jobs in parallel; each job uses 1 GPU (NUM_REPLICAS=1) and
#     infer_openresearcher_sft_tool_traj.py --num-shards / --shard-id so rows
#     are split by sample_idx % NUM_SHARDS (uneven counts: at most +1 row on
#     some shards — same as Python round-robin).
#   - Merges shard jsonl sorted by (sample_idx, rollout_id).
#
# Single-shard (one GPU, no merge):
#   NUM_SHARDS=1 bash data/synthetic/run_openresearcher_train_eval_search_agent.sh
#
# Env: same pass-through as run_openresearcher_train_eval_search_agent_worker.sh
#   NUM_SHARDS        Parallel jobs (default: GPU count from nvidia-smi, else 8). Use 1 for one GPU.
#   SHARD_WORKDIR     Temp dir for slice + shard outputs (default: mktemp)
#   SHARD_BASE_PORT   First SGLang port for shard 0 (default 13149)
#   PORT_STRIDE       Port gap per shard (default 20)
#   SHARD_CONCURRENCY Concurrency per shard (default 8)
#   KEEP_SHARD_WORKDIR  If 1, keep workdir after success
# RESUME is not supported when NUM_SHARDS > 1.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

# Default shard count: match visible GPUs when NUM_SHARDS is unset (avoids 8 shards on 4-GPU boxes).
if [ -z "${NUM_SHARDS:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
    _ng=$(nvidia-smi -L 2>/dev/null | wc -l)
    _ng=$(echo "$_ng" | tr -d ' ')
    if [ "${_ng:-0}" -ge 1 ] 2>/dev/null; then
        NUM_SHARDS="$_ng"
    else
        NUM_SHARDS=8
    fi
else
    NUM_SHARDS="${NUM_SHARDS:-8}"
fi

if [ "${NUM_SHARDS}" -gt 1 ] && [ "${RESUME:-0}" = "1" ]; then
    echo "ERROR: RESUME=1 is not supported when NUM_SHARDS>1."
    exit 1
fi
SHARD_BASE_PORT="${SHARD_BASE_PORT:-13149}"
PORT_STRIDE="${PORT_STRIDE:-20}"
SHARD_CONCURRENCY="${SHARD_CONCURRENCY:-8}"
KEEP_SHARD_WORKDIR="${KEEP_SHARD_WORKDIR:-0}"

MODEL="${MODEL:-/data/users/leitian/ckpt/multi-doc-5hop_2doc/grpo_5hop/ckpt/iter_0000199_hf}"
DATA="${DATA:-$REPO_ROOT/data/synthetic/multi-doc/multi_doc.jsonl}"
OUT="${OUT:-$REPO_ROOT/data/synthetic/hop/5hop_2doc_train_search_agent_traj.jsonl}"
START_INDEX="${START_INDEX:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-10000}"
TP_SIZE="${TP_SIZE:-1}"
ROLLOUTS_PER_SAMPLE="${ROLLOUTS_PER_SAMPLE:-1}"
MAX_TURNS="${MAX_TURNS:-20}"
MAX_TOTAL_INPUT_TOKENS="${MAX_TOTAL_INPUT_TOKENS:-32768}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
RETRIEVAL_URL="${RETRIEVAL_URL:-http://127.0.0.1:8000/}"
SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.85}"
SGLANG_MAX_RUNNING_REQUESTS="${SGLANG_MAX_RUNNING_REQUESTS:-64}"
SGLANG_DTYPE="${SGLANG_DTYPE:-bfloat16}"
EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS:---chunked-prefill-size 4096}"

export PATH="${HOME}/.local/bin:${PATH}"
export MODEL RETRIEVAL_URL TP_SIZE ROLLOUTS_PER_SAMPLE MAX_TURNS MAX_TOTAL_INPUT_TOKENS MAX_NEW_TOKENS \
    TEMPERATURE TOP_P TOP_K SGLANG_MEM_FRACTION_STATIC SGLANG_MAX_RUNNING_REQUESTS SGLANG_DTYPE EXTRA_SGLANG_ARGS
export RESUME="${RESUME:-0}"

if [ ! -f "$DATA" ]; then
    echo "ERROR: input not found: $DATA"
    exit 1
fi
if [ ! -d "$MODEL" ]; then
    echo "ERROR: model path not found: $MODEL"
    exit 1
fi

if [ "$NUM_SHARDS" -lt 1 ]; then
    echo "ERROR: NUM_SHARDS must be >= 1"
    exit 1
fi

WORKER="${SCRIPT_DIR}/run_openresearcher_train_eval_search_agent_worker.sh"
if [ ! -f "$WORKER" ]; then
    echo "ERROR: missing $WORKER"
    exit 1
fi

SHARD_WORKDIR="${SHARD_WORKDIR:-$(mktemp -d "${SCRIPT_DIR}/search_agent_shards_XXXXXX")}"
echo "Shard workdir: $SHARD_WORKDIR"

SLICE="$SHARD_WORKDIR/input_slice.jsonl"
tail -n "+$((START_INDEX + 1))" "$DATA" | head -n "$MAX_SAMPLES" > "$SLICE"

TOTAL_LINES=$(wc -l < "$SLICE" | tr -d ' ')
echo "Lines after START_INDEX=$START_INDEX, MAX_SAMPLES=$MAX_SAMPLES: $TOTAL_LINES"

# --- single GPU: one worker, full slice, no --num-shards split ---
if [ "$NUM_SHARDS" -eq 1 ]; then
    export NUM_REPLICAS=1
    export GPU_OFFSET="${GPU_OFFSET:-0}"
    export BASE_PORT="$SHARD_BASE_PORT"
    export DATA="$SLICE"
    export OUT="$OUT"
    export LOG_DIR="${LOG_DIR:-$SHARD_WORKDIR/logs}"
    export CONCURRENCY="${SHARD_CONCURRENCY}"
    export START_INDEX=0
    export MAX_SAMPLES=999999999
    export NUM_SHARDS=1
    export SHARD_ID=0
    bash "$WORKER"
    if [ "$KEEP_SHARD_WORKDIR" != "1" ]; then
        rm -rf "$SHARD_WORKDIR"
    fi
    echo "Done."
    exit 0
fi

echo "============================================"
echo " search_agent sharded infer (sample_idx % $NUM_SHARDS)"
echo "============================================"
echo " Shards:        $NUM_SHARDS (1 GPU + 1 SGLang per shard)"
echo " Slice lines:   $TOTAL_LINES"
echo " Output:        $OUT"
echo " Workdir:       $SHARD_WORKDIR"
echo "============================================"

pids=()
for i in $(seq 0 $((NUM_SHARDS - 1))); do
    (
        set -euo pipefail
        export NUM_REPLICAS=1
        export GPU_OFFSET="$i"
        export BASE_PORT=$((SHARD_BASE_PORT + i * PORT_STRIDE))
        export DATA="$SLICE"
        export OUT="$SHARD_WORKDIR/shard_${i}.jsonl"
        export LOG_DIR="$SHARD_WORKDIR/shard_${i}_logs"
        export CONCURRENCY="$SHARD_CONCURRENCY"
        export START_INDEX=0
        export MAX_SAMPLES=999999999
        export NUM_SHARDS="$NUM_SHARDS"
        export SHARD_ID="$i"
        export RESUME=0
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
    echo "ERROR: one or more shards failed. Logs under $SHARD_WORKDIR/shard_*_logs/"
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

records.sort(key=lambda x: (int(x.get("sample_idx", 10**12)), int(x.get("rollout_id", 0))))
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

echo "Done."
