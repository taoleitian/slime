#!/bin/bash
# =============================================================================
# Single-job: start NUM_REPLICAS vLLM or SGLang servers, then run
# infer_openresearcher_train.py (EM + pass@n). Invoked by
# run_openresearcher_train_eval_em_pass8.sh (or directly).
#
# Sharding (same input file, disjoint rows by global index):
#   NUM_SHARDS>1 and SHARD_ID in [0, NUM_SHARDS-1] ->
#   --num-shards / --shard-id and --base-sample-index
# =============================================================================

set -euo pipefail

MODEL="${MODEL:-/data/users/leitian/models/Qwen3-4B}"
BACKEND="${BACKEND:-sglang}"
NUM_REPLICAS="${NUM_REPLICAS:-1}"
BASE_PORT="${BASE_PORT:-8003}"
GPU_OFFSET="${GPU_OFFSET:-0}"
TP_SIZE="${TP_SIZE:-1}"
GPU_MEM="${GPU_MEM:-0.7}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
QUESTION_FIELD="${QUESTION_FIELD:-question}"
GOLD_FIELD="${GOLD_FIELD:-answer}"
N_SAMPLES="${N_SAMPLES:-8}"
SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.85}"
SGLANG_MAX_RUNNING_REQUESTS="${SGLANG_MAX_RUNNING_REQUESTS:-64}"
SGLANG_DTYPE="${SGLANG_DTYPE:-bfloat16}"
EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS:---chunked-prefill-size 4096}"

NUM_SHARDS="${NUM_SHARDS:-1}"
SHARD_ID="${SHARD_ID:-0}"
BASE_SAMPLE_INDEX="${BASE_SAMPLE_INDEX:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$SCRIPT_DIR"

DATA="${DATA:-$REPO_ROOT/data/synthetic/hop/2hop_10k.jsonl}"
OUT="${OUT:-$REPO_ROOT/data/synthetic/hop/2hop_10k_infer_em_pass8.jsonl}"
SAMPLE_NUM="${SAMPLE_NUM:-${LIMIT:-}}"

export PATH="$HOME/.local/bin:$PATH"
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs}"
mkdir -p "$LOG_DIR" "$(dirname "$OUT")"

SERVER_PIDS=()

cleanup() {
    echo -e "\n${YELLOW}Cleaning up...${NC}"
    for pid in "${SERVER_PIDS[@]:-}"; do
        [ -n "${pid:-}" ] && kill "$pid" 2>/dev/null && echo "  Stopped server PID $pid"
    done
    sleep 2
    echo -e "${GREEN}Done.${NC}"
}
trap cleanup EXIT

echo "============================================"
echo " openresearcher_train eval (EM check pass@8) worker"
echo "============================================"
echo " Backend:       $BACKEND"
echo " Model:         $MODEL"
echo " Data:          $DATA"
echo " Fields:        question=$QUESTION_FIELD gold=$GOLD_FIELD"
echo " N samples:     $N_SAMPLES"
if [ "${NUM_SHARDS:-1}" -gt 1 ]; then
    echo " Shard:         ${SHARD_ID}/${NUM_SHARDS} (rows: (base+idx) % ${NUM_SHARDS} == ${SHARD_ID})"
    echo " Base index:    $BASE_SAMPLE_INDEX"
fi
echo " Replicas:      $NUM_REPLICAS × TP=$TP_SIZE (GPUs ${GPU_OFFSET}-$((GPU_OFFSET + NUM_REPLICAS * TP_SIZE - 1)))"
echo " Ports:         $BASE_PORT - $((BASE_PORT + NUM_REPLICAS - 1))"
echo " Output:        $OUT"
echo "============================================"

if command -v nvidia-smi >/dev/null 2>&1; then
    NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
    NGPU=$(echo "$NGPU" | tr -d " ")
    if [ "${NGPU:-0}" -ge 1 ] 2>/dev/null && [ "$NUM_REPLICAS" -gt "$NGPU" ]; then
        echo -e "${YELLOW}WARNING: NUM_REPLICAS=$NUM_REPLICAS but nvidia-smi lists $NGPU GPU(s).${NC}"
    fi
fi

if [ "$BACKEND" != "vllm" ] && [ "$BACKEND" != "sglang" ]; then
    echo -e "${RED}ERROR: BACKEND must be 'vllm' or 'sglang', got: $BACKEND${NC}"
    exit 1
fi

for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    PORT=$((BASE_PORT + i))
    fuser -k "${PORT}/tcp" 2>/dev/null || true
done
sleep 1

if [ "$BACKEND" = "vllm" ]; then
    echo -e "\n${YELLOW}[1/2] Starting $NUM_REPLICAS vLLM server(s) via deploy_vllm_service.py ...${NC}"
else
    echo -e "\n${YELLOW}[1/2] Starting $NUM_REPLICAS SGLang server(s)...${NC}"
fi

for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    PORT=$((BASE_PORT + i))
    GPU_LIST=""
    for j in $(seq 0 $((TP_SIZE - 1))); do
        [ -n "$GPU_LIST" ] && GPU_LIST="$GPU_LIST,"
        GPU_LIST="$GPU_LIST$((GPU_OFFSET + i * TP_SIZE + j))"
    done

    if [ "$BACKEND" = "vllm" ]; then
        LOG_FILE="$LOG_DIR/vllm_openresearcher_train_em_pass8_${PORT}.log"
    else
        LOG_FILE="$LOG_DIR/sglang_openresearcher_train_em_pass8_${PORT}.log"
    fi
    echo "  Replica $((i + 1))/$NUM_REPLICAS: CUDA_VISIBLE_DEVICES=$GPU_LIST -> port $PORT"
    if [ "$BACKEND" = "vllm" ]; then
        CUDA_VISIBLE_DEVICES=$GPU_LIST python "$SCRIPT_DIR/deploy_vllm_service.py" \
            --model "$MODEL" \
            --host 0.0.0.0 \
            --port "$PORT" \
            --tensor_parallel_size "$TP_SIZE" \
            --gpu_memory_utilization "$GPU_MEM" \
            --max_model_len "$MAX_MODEL_LEN" \
            > "$LOG_FILE" 2>&1 &
        SERVER_PIDS+=($!)
    else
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
        SERVER_PIDS+=($!)
    fi
    sleep 2
done

if [ "$BACKEND" = "vllm" ]; then
    echo "  Waiting for all /health endpoints..."
else
    echo "  Waiting for all /health_generate endpoints..."
fi
ALL_READY=false
for attempt in $(seq 1 240); do
    READY=0
    for i in $(seq 0 $((NUM_REPLICAS - 1))); do
        PORT=$((BASE_PORT + i))
        if [ "$BACKEND" = "vllm" ]; then
            HEALTH_URL="http://localhost:${PORT}/health"
        else
            HEALTH_URL="http://localhost:${PORT}/health_generate"
        fi
        if curl -s "$HEALTH_URL" > /dev/null 2>&1; then
            READY=$((READY + 1))
        fi
    done
    if [ "$READY" -eq "$NUM_REPLICAS" ]; then
        ALL_READY=true
        if [ "$BACKEND" = "vllm" ]; then
            echo -e "  ${GREEN}All $NUM_REPLICAS vLLM server(s) ready.${NC}"
        else
            echo -e "  ${GREEN}All $NUM_REPLICAS SGLang server(s) ready.${NC}"
        fi
        break
    fi
    for pid in "${SERVER_PIDS[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            if [ "$BACKEND" = "vllm" ]; then
                echo -e "  ${RED}A vLLM process died. Check logs in $LOG_DIR/${NC}"
            else
                echo -e "  ${RED}A SGLang process died. Check logs in $LOG_DIR/${NC}"
            fi
            exit 1
        fi
    done
    sleep 2
done

if [ "$ALL_READY" != true ]; then
    if [ "$BACKEND" = "vllm" ]; then
        echo -e "${RED}Timeout waiting for vLLM servers.${NC}"
    else
        echo -e "${RED}Timeout waiting for SGLang servers.${NC}"
    fi
    exit 1
fi

SERVER_URLS=""
for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    PORT=$((BASE_PORT + i))
    [ -n "$SERVER_URLS" ] && SERVER_URLS="${SERVER_URLS},"
    SERVER_URLS="${SERVER_URLS}http://localhost:${PORT}/v1"
done
echo -e "  OpenAI base URL(s): $SERVER_URLS"

echo -e "\n${YELLOW}[2/2] Running infer_openresearcher_train.py (em_check + pass@8) ...${NC}"
if [ -z "${INFER_WORKERS:-}" ]; then
    if [ "$NUM_REPLICAS" -gt 1 ]; then
        INFER_WORKERS=$((NUM_REPLICAS * 8))
    else
        INFER_WORKERS=8
    fi
fi

EVAL_ARGS=(
    python infer_openresearcher_train.py
    --model-path "$MODEL"
    --vllm-base-url "$SERVER_URLS"
    --backend-name "$BACKEND"
    --infer-workers "$INFER_WORKERS"
    --n-samples "$N_SAMPLES"
    --data "$DATA"
    --out "$OUT"
    --question-field "$QUESTION_FIELD"
    --gold-field "$GOLD_FIELD"
    --base-sample-index "$BASE_SAMPLE_INDEX"
)
if [ -n "${SAMPLE_NUM:-}" ] && [ "$SAMPLE_NUM" != "0" ]; then
    EVAL_ARGS+=(--limit "$SAMPLE_NUM")
fi
if [ "${INCLUDE_VLLM_RAW:-0}" = "1" ]; then
    EVAL_ARGS+=(--include-vllm-raw)
fi
if [ "${NUM_SHARDS:-1}" -gt 1 ]; then
    EVAL_ARGS+=(--num-shards "$NUM_SHARDS" --shard-id "$SHARD_ID")
fi
LOG_NAME="openresearcher_train_infer_em_pass8"
if [ "${NUM_SHARDS:-1}" -gt 1 ]; then
    LOG_NAME="${LOG_NAME}_shard${SHARD_ID}"
fi
"${EVAL_ARGS[@]}" 2>&1 | tee "$LOG_DIR/${LOG_NAME}.log"

echo -e "\n${GREEN}============================================${NC}"
echo -e "${GREEN} Done.${NC}"
echo -e "${GREEN} Results: $OUT${NC}"
echo -e "${GREEN} Infer log: $LOG_DIR/${LOG_NAME}.log${NC}"
echo -e "${GREEN}============================================${NC}"
