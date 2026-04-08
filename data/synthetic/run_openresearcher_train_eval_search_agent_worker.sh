#!/bin/bash
# =============================================================================
# Single-job: start NUM_REPLICAS SGLang /generate servers, then run
# infer_openresearcher_sft_tool_traj.py (search_agent). Invoked by
# run_openresearcher_train_eval_search_agent.sh (or directly).
#
# Optional sharding (same input file, disjoint rows by sample_idx % N):
#   NUM_SHARDS>1 and SHARD_ID in [0, NUM_SHARDS-1] -> pass --num-shards / --shard-id
# =============================================================================

set -euo pipefail

MODEL="${MODEL:-/data/users/leitian/models/Qwen3-4B}"
NUM_REPLICAS="${NUM_REPLICAS:-8}"
BASE_PORT="${BASE_PORT:-13149}"
GPU_OFFSET="${GPU_OFFSET:-0}"
TP_SIZE="${TP_SIZE:-1}"

MAX_SAMPLES="${MAX_SAMPLES:-10000}"
START_INDEX="${START_INDEX:-0}"
ROLLOUTS_PER_SAMPLE="${ROLLOUTS_PER_SAMPLE:-1}"
MAX_TURNS="${MAX_TURNS:-20}"
MAX_TOTAL_INPUT_TOKENS="${MAX_TOTAL_INPUT_TOKENS:-32768}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
if [ -z "${CONCURRENCY:-}" ]; then
    if [ "$NUM_REPLICAS" -gt 1 ]; then
        CONCURRENCY=$((NUM_REPLICAS * 8))
    else
        CONCURRENCY=8
    fi
fi
RESUME="${RESUME:-0}"

NUM_SHARDS="${NUM_SHARDS:-1}"
SHARD_ID="${SHARD_ID:-0}"

RETRIEVAL_URL="${RETRIEVAL_URL:-http://127.0.0.1:8000/}"
SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.85}"
SGLANG_MAX_RUNNING_REQUESTS="${SGLANG_MAX_RUNNING_REQUESTS:-64}"
SGLANG_DTYPE="${SGLANG_DTYPE:-bfloat16}"
EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS:---chunked-prefill-size 4096}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

DATA="${DATA:-$REPO_ROOT/data/synthetic/hop/2hop_10k.jsonl}"
OUT="${OUT:-$REPO_ROOT/data/synthetic/hop/2hop_10k_search_agent_traj.jsonl}"

LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
mkdir -p "$LOG_DIR" "$(dirname "$OUT")"

export PATH="$HOME/.local/bin:$PATH"
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

SGLANG_PIDS=()

cleanup() {
    echo -e "\n${YELLOW}Cleaning up...${NC}"
    for pid in "${SGLANG_PIDS[@]:-}"; do
        [ -n "${pid:-}" ] && kill "$pid" 2>/dev/null && echo "  Stopped SGLang PID $pid"
    done
    echo -e "${GREEN}Done.${NC}"
}
trap cleanup EXIT

if [ ! -d "$MODEL" ]; then
    echo -e "${RED}ERROR: model path not found: $MODEL${NC}"
    exit 1
fi
if [ ! -f "$DATA" ]; then
    echo -e "${RED}ERROR: input data not found: $DATA${NC}"
    exit 1
fi

echo "============================================"
echo " openresearcher_train search-agent eval (worker)"
echo "============================================"
echo " Model:         $MODEL"
echo " Data:          $DATA"
echo " Output:        $OUT"
if [ "${NUM_SHARDS:-1}" -gt 1 ]; then
    echo " Shard:         ${SHARD_ID}/${NUM_SHARDS} (rows: sample_idx % ${NUM_SHARDS} == ${SHARD_ID})"
fi
echo " Replicas:      $NUM_REPLICAS × TP=$TP_SIZE (GPUs ${GPU_OFFSET}-$((GPU_OFFSET + NUM_REPLICAS * TP_SIZE - 1)))"
echo " Ports:         $BASE_PORT - $((BASE_PORT + NUM_REPLICAS - 1))"
echo " Max samples:   $MAX_SAMPLES (start=$START_INDEX)"
echo " Rollouts/sample: $ROLLOUTS_PER_SAMPLE"
echo " Max turns:     $MAX_TURNS"
echo " Concurrency:   $CONCURRENCY"
echo " Retrieval URL: $RETRIEVAL_URL"
echo "============================================"

if command -v nvidia-smi >/dev/null 2>&1; then
    NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
    NGPU=$(echo "$NGPU" | tr -d " ")
    NEED_GPU=$((NUM_REPLICAS * TP_SIZE))
    if [ "${NGPU:-0}" -ge 1 ] 2>/dev/null && [ "$NEED_GPU" -gt "$NGPU" ]; then
        echo -e "${YELLOW}WARNING: need ${NEED_GPU} GPUs, but nvidia-smi lists ${NGPU}.${NC}"
    fi
fi

for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    PORT=$((BASE_PORT + i))
    fuser -k "${PORT}/tcp" 2>/dev/null || true
done
sleep 1

echo -e "\n${YELLOW}[1/2] Starting $NUM_REPLICAS SGLang server(s)...${NC}"
for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    PORT=$((BASE_PORT + i))
    GPU_LIST=""
    for j in $(seq 0 $((TP_SIZE - 1))); do
        [ -n "$GPU_LIST" ] && GPU_LIST="$GPU_LIST,"
        GPU_LIST="$GPU_LIST$((GPU_OFFSET + i * TP_SIZE + j))"
    done
    LOG_FILE="$LOG_DIR/sglang_search_agent_${PORT}.log"
    echo "  Replica $((i + 1))/$NUM_REPLICAS: CUDA_VISIBLE_DEVICES=$GPU_LIST -> port $PORT"

    LAUNCH_CMD=(
        python -m sglang.launch_server
        --model-path "$MODEL"
        --host 0.0.0.0
        --port "$PORT"
        --trust-remote-code
        --tp "$TP_SIZE"
        --mem-fraction-static "$SGLANG_MEM_FRACTION_STATIC"
        --max-running-requests "$SGLANG_MAX_RUNNING_REQUESTS"
        --dtype "$SGLANG_DTYPE"
        --disable-radix-cache
    )
    if [ -n "${EXTRA_SGLANG_ARGS:-}" ]; then
        # shellcheck disable=SC2206
        EXTRA_ARR=(${EXTRA_SGLANG_ARGS})
        LAUNCH_CMD+=("${EXTRA_ARR[@]}")
    fi
    CUDA_VISIBLE_DEVICES="$GPU_LIST" "${LAUNCH_CMD[@]}" > "$LOG_FILE" 2>&1 &
    SGLANG_PIDS+=($!)
    sleep 2
done

echo "  Waiting for all /health_generate endpoints..."
ALL_READY=false
for attempt in $(seq 1 240); do
    READY=0
    for i in $(seq 0 $((NUM_REPLICAS - 1))); do
        PORT=$((BASE_PORT + i))
        if curl -s "http://127.0.0.1:${PORT}/health_generate" > /dev/null 2>&1; then
            READY=$((READY + 1))
        fi
    done
    if [ "$READY" -eq "$NUM_REPLICAS" ]; then
        ALL_READY=true
        echo -e "  ${GREEN}All $NUM_REPLICAS SGLang server(s) ready.${NC}"
        break
    fi
    for pid in "${SGLANG_PIDS[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo -e "  ${RED}A SGLang process died. Check logs in $LOG_DIR/${NC}"
            exit 1
        fi
    done
    sleep 2
done

if [ "$ALL_READY" != true ]; then
    echo -e "${RED}Timeout waiting for SGLang servers.${NC}"
    exit 1
fi

TEACHER_URLS=""
for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    PORT=$((BASE_PORT + i))
    [ -n "$TEACHER_URLS" ] && TEACHER_URLS="${TEACHER_URLS},"
    TEACHER_URLS="${TEACHER_URLS}http://127.0.0.1:${PORT}/generate"
done
export RETRIEVAL_URL

echo -e "\n${YELLOW}[2/2] Running multi-turn search_agent inference...${NC}"
INFER_CMD=(
    python examples/search-r1/scripts/infer_openresearcher_sft_tool_traj.py
    --input "$DATA"
    --output "$OUT"
    --model "$MODEL"
    --generate-module search_agent
    --teacher-urls "$TEACHER_URLS"
    --max-samples "$MAX_SAMPLES"
    --start-index "$START_INDEX"
    --max-turns "$MAX_TURNS"
    --max-total-input-tokens "$MAX_TOTAL_INPUT_TOKENS"
    --max-new-tokens "$MAX_NEW_TOKENS"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
    --top-k "$TOP_K"
    --concurrency "$CONCURRENCY"
    --rollouts-per-sample "$ROLLOUTS_PER_SAMPLE"
)
if [ "${NUM_SHARDS:-1}" -gt 1 ]; then
    INFER_CMD+=(--num-shards "$NUM_SHARDS" --shard-id "$SHARD_ID")
fi
if [ "$RESUME" = "1" ]; then
    INFER_CMD+=(--resume)
fi
echo "  TEACHER_URLS=$TEACHER_URLS"
"${INFER_CMD[@]}" 2>&1 | tee "$LOG_DIR/openresearcher_train_search_agent_infer.log"

echo -e "\n${GREEN}============================================${NC}"
echo -e "${GREEN} Done.${NC}"
echo -e "${GREEN} Results: $OUT${NC}"
echo -e "${GREEN} Infer log: $LOG_DIR/openresearcher_train_search_agent_infer.log${NC}"
echo -e "${GREEN}============================================${NC}"
