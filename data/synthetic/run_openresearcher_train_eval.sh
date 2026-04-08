#!/bin/bash
# =============================================================================
# Single-turn infer + TRAPI judge (vLLM OpenAI-compatible API).
# Default data: fields question + answer (e.g. data/synthetic/reasoning_chain.py batch).
# Previous default (judge_false rerun):
#   DATA=$REPO_ROOT/data/judge_false_train.jsonl QUESTION_FIELD=rewritten_question GOLD_FIELD=short_answer
# For train_em_rewrite_out_test.jsonl: DATA=$REPO_ROOT/train_em_rewrite_out_test.jsonl (same field names).
# For slime train.jsonl without aliases: QUESTION_FIELD= GOLD_FIELD= DATA=.../train.jsonl
#
# Mirrors run_eval.sh style (venv, logs, health wait, cleanup) but does NOT start
# dense search — this eval only needs the OpenAI-compatible vLLM endpoint.
#
# Multi-GPU: NUM_REPLICAS starts one vLLM process per replica; eval round-robins --vllm-base-url.
#
# Usage:
#   bash run_openresearcher_train_eval.sh
#   NUM_REPLICAS=1 bash run_openresearcher_train_eval.sh
#   SAMPLE_NUM=200 SKIP_JUDGE=1 bash run_openresearcher_train_eval.sh
#   LIMIT=200 bash run_openresearcher_train_eval.sh  # backward-compatible alias
#   SKIP_INFER=1 JUDGE_IN=/path/infer.jsonl bash ...   # judge only (no vLLM / infer)
#   (alias: JUDGE_ONLY=1)
#
# Env:
#   MODEL           HF model path (default below)
#   NUM_REPLICAS    vLLM processes (default 8); use 1 for one GPU
#   BASE_PORT       first vLLM port (default 8003); replicas use +0,+1,...
#   GPU_OFFSET      first physical GPU index (default 0)
#   TP_SIZE         tensor parallel per replica (default 1)
#   GPU_MEM         vLLM --gpu-memory-utilization (default 0.9)
#   MAX_MODEL_LEN   vLLM --max-model-len (default 32768)
#   (Servers are started via data/synthetic/deploy_vllm_service.py; it adds
#    --trust-remote-code and --enable-prefix-caching.)
#   DATA            default under repo: data/synthetic/hop/...
#   QUESTION_FIELD  default question; empty = prompt/question
#   GOLD_FIELD      default answer; empty = golden_answers
#   SAMPLE_NUM      number of samples (passed as --limit)
#   LIMIT           backward-compatible alias of SAMPLE_NUM
#   SKIP_JUDGE      if 1, infer only (no TRAPI judge)
#   SKIP_INFER      if 1 (or JUDGE_ONLY=1): only TRAPI judge; no vLLM, no infer
#   JUDGE_IN        infer-only jsonl path (required when SKIP_INFER); alias INFER_OUT
#   INFER_WORKERS   passed to Python --infer-workers
#   INCLUDE_VLLM_RAW if 1, infer adds --include-vllm-raw (large vllm_raw JSON per line)
#   JUDGE_MODEL     TRAPI judge deployment id (e.g. gpt-4o_2024-11-20); passed as --judge-model
#                   (CLI overrides TRAPI_MODEL / JUDGE_MODEL inside judge_openresearcher_train.py)
#   JUDGE_WORKERS   passed to judge --judge-workers (default 16)
#   OUT             output jsonl path
# =============================================================================

set -euo pipefail

SKIP_INFER="${SKIP_INFER:-${JUDGE_ONLY:-0}}"

MODEL="${MODEL:-/data/users/leitian/models/Qwen3-4B-Thinking-2507}"
NUM_REPLICAS="${NUM_REPLICAS:-8}"
BASE_PORT="${BASE_PORT:-8003}"
GPU_OFFSET="${GPU_OFFSET:-0}"
TP_SIZE="${TP_SIZE:-1}"
QUESTION_FIELD="${QUESTION_FIELD:-question}"
GOLD_FIELD="${GOLD_FIELD:-answer}"
GPU_MEM="${GPU_MEM:-0.9}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"

# This file lives in <repo>/data/synthetic/ — repo root is two levels up.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$SCRIPT_DIR"

export PATH="$HOME/.local/bin:$PATH"
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

if [ "$SKIP_INFER" = "1" ]; then
    JUDGE_IN="${JUDGE_IN:-${INFER_OUT:-}}"
    if [ -z "$JUDGE_IN" ]; then
        echo -e "${RED}ERROR: SKIP_INFER=1 requires JUDGE_IN=... (or INFER_OUT=...) pointing to infer-only jsonl.${NC}"
        exit 1
    fi
    if [ ! -f "$JUDGE_IN" ]; then
        echo -e "${RED}ERROR: JUDGE_IN not found: $JUDGE_IN${NC}"
        exit 1
    fi
    # Judge output; default: overwrite same file as infer-only
    OUT="${OUT:-$JUDGE_IN}"
    DATA="${DATA:-}" # unused when SKIP_INFER
else
    DATA="${DATA:-$REPO_ROOT/data/synthetic/hop/3hop_10k.jsonl}"
    OUT="${OUT:-$REPO_ROOT/data/synthetic/hop/3hop_10k_infer_judge.jsonl}"
fi

# Prefer SAMPLE_NUM; keep LIMIT as backward-compatible alias.
SAMPLE_NUM="${SAMPLE_NUM:-${LIMIT:-}}"

LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR" "$(dirname "$OUT")"

VLLM_PIDS=()

cleanup() {
    echo -e "\n${YELLOW}Cleaning up...${NC}"
    for pid in "${VLLM_PIDS[@]:-}"; do
        [ -n "${pid:-}" ] && kill "$pid" 2>/dev/null && echo "  Stopped vLLM PID $pid"
    done
    sleep 2
    nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | xargs -r kill -9 2>/dev/null || true
    echo -e "${GREEN}Done.${NC}"
}
trap cleanup EXIT

echo "============================================"
if [ "$SKIP_INFER" = "1" ]; then
    echo " openresearcher_train — judge only (SKIP_INFER=1)"
else
    echo " openresearcher_train eval (vLLM + judge)"
fi
echo "============================================"
if [ "$SKIP_INFER" = "1" ]; then
    echo " Judge input:   $JUDGE_IN"
    echo " Judge output:  $OUT"
else
    echo " Model:         $MODEL"
    echo " Data:          $DATA"
    echo " Fields:        question=$QUESTION_FIELD gold=$GOLD_FIELD"
    echo " Replicas:      $NUM_REPLICAS × TP=$TP_SIZE (GPUs ${GPU_OFFSET}-$((GPU_OFFSET + NUM_REPLICAS * TP_SIZE - 1)))"
    echo " Ports:         $BASE_PORT - $((BASE_PORT + NUM_REPLICAS - 1))"
    echo " Output:        $OUT"
fi
echo "============================================"

if [ "$SKIP_INFER" = "1" ] && [ "${SKIP_JUDGE:-0}" = "1" ]; then
    echo -e "${RED}ERROR: SKIP_INFER=1 and SKIP_JUDGE=1 together — nothing to run.${NC}"
    exit 1
fi

if [ "$SKIP_INFER" != "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
    NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
    NGPU=$(echo "$NGPU" | tr -d " ")
    if [ "${NGPU:-0}" -ge 1 ] 2>/dev/null && [ "$NUM_REPLICAS" -gt "$NGPU" ]; then
        echo -e "${YELLOW}WARNING: NUM_REPLICAS=$NUM_REPLICAS but nvidia-smi lists $NGPU GPU(s).${NC}"
        echo -e "${YELLOW}         Use NUM_REPLICAS=$NGPU (or 1) to avoid multiple processes on one card.${NC}"
    fi
fi

# Prefer repo .venv; otherwise use an already-activated env (needed for infer and/or judge).
if [ -n "${VIRTUAL_ENV:-}" ] && command -v python >/dev/null 2>&1; then
    echo "Using active Python env: $VIRTUAL_ENV"
elif [ -f "$REPO_ROOT/.venv/bin/activate" ]; then
    # shellcheck source=/dev/null
    source "$REPO_ROOT/.venv/bin/activate"
elif [ -f "$SCRIPT_DIR/.venv/bin/activate" ]; then
    # shellcheck source=/dev/null
    source "$SCRIPT_DIR/.venv/bin/activate"
else
    echo -e "${RED}ERROR: No venv found. Expected $REPO_ROOT/.venv (or activate one before running).${NC}"
    exit 1
fi

# ===================== 1. Start vLLM (one process per replica) =====================
if [ "$SKIP_INFER" != "1" ]; then
echo -e "\n${YELLOW}[1/2] Starting $NUM_REPLICAS vLLM server(s) via deploy_vllm_service.py ...${NC}"

for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    PORT=$((BASE_PORT + i))
    GPU_LIST=""
    for j in $(seq 0 $((TP_SIZE - 1))); do
        [ -n "$GPU_LIST" ] && GPU_LIST="$GPU_LIST,"
        GPU_LIST="$GPU_LIST$((GPU_OFFSET + i * TP_SIZE + j))"
    done

    LOG_FILE="$LOG_DIR/vllm_openresearcher_train_${PORT}.log"
    echo "  Replica $((i + 1))/$NUM_REPLICAS: CUDA_VISIBLE_DEVICES=$GPU_LIST → port $PORT"

    CUDA_VISIBLE_DEVICES=$GPU_LIST python "$SCRIPT_DIR/deploy_vllm_service.py" \
        --model "$MODEL" \
        --host 0.0.0.0 \
        --port "$PORT" \
        --tensor_parallel_size "$TP_SIZE" \
        --gpu_memory_utilization "$GPU_MEM" \
        --max_model_len "$MAX_MODEL_LEN" \
        > "$LOG_FILE" 2>&1 &
    VLLM_PIDS+=($!)
    sleep 2
done

echo "  Waiting for all /health endpoints..."
ALL_READY=false
for attempt in $(seq 1 180); do
    READY=0
    for i in $(seq 0 $((NUM_REPLICAS - 1))); do
        PORT=$((BASE_PORT + i))
        if curl -s "http://localhost:${PORT}/health" > /dev/null 2>&1; then
            READY=$((READY + 1))
        fi
    done
    if [ "$READY" -eq "$NUM_REPLICAS" ]; then
        ALL_READY=true
        echo -e "  ${GREEN}All $NUM_REPLICAS vLLM server(s) ready.${NC}"
        break
    fi
    for pid in "${VLLM_PIDS[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo -e "  ${RED}A vLLM process died. Check logs in $LOG_DIR/${NC}"
            exit 1
        fi
    done
    sleep 5
done

if [ "$ALL_READY" != true ]; then
    echo -e "${RED}Timeout waiting for vLLM servers.${NC}"
    exit 1
fi

SERVER_URLS=""
for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    PORT=$((BASE_PORT + i))
    [ -n "$SERVER_URLS" ] && SERVER_URLS="${SERVER_URLS},"
    SERVER_URLS="${SERVER_URLS}http://localhost:${PORT}/v1"
done
echo -e "  OpenAI base URL(s): $SERVER_URLS"

# ===================== 2. Infer + (optional) judge =====================
echo -e "\n${YELLOW}[2/2] Running infer_openresearcher_train.py ...${NC}"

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
    --infer-workers "$INFER_WORKERS"
    --data "$DATA"
    --out "$OUT"
    --question-field "$QUESTION_FIELD"
    --gold-field "$GOLD_FIELD"
)

if [ -n "${SAMPLE_NUM:-}" ] && [ "$SAMPLE_NUM" != "0" ]; then
    EVAL_ARGS+=(--limit "$SAMPLE_NUM")
fi
if [ "${INCLUDE_VLLM_RAW:-0}" = "1" ]; then
    EVAL_ARGS+=(--include-vllm-raw)
fi
"${EVAL_ARGS[@]}" 2>&1 | tee "$LOG_DIR/openresearcher_train_infer.log"
fi

if [ "${SKIP_JUDGE:-0}" = "1" ] && [ "$SKIP_INFER" != "1" ]; then
    echo "SKIP_JUDGE=1 -> skip TRAPI judge."
else
    echo -e "\n${YELLOW}[judge] Running judge_openresearcher_train.py ...${NC}"
    JUDGE_IN_PATH="$OUT"
    if [ "$SKIP_INFER" = "1" ]; then
        JUDGE_IN_PATH="$JUDGE_IN"
    fi
    JUDGE_CMD=(
        python judge_openresearcher_train.py
        --in "$JUDGE_IN_PATH"
        --out "$OUT"
        --judge-workers "${JUDGE_WORKERS:-16}"
    )
    if [ -n "${JUDGE_MODEL:-}" ]; then
        JUDGE_CMD+=(--judge-model "$JUDGE_MODEL")
    fi
    "${JUDGE_CMD[@]}" 2>&1 | tee "$LOG_DIR/openresearcher_train_judge.log"
fi

echo -e "\n${GREEN}============================================${NC}"
echo -e "${GREEN} Done.${NC}"
echo -e "${GREEN} Results: $OUT${NC}"
if [ "$SKIP_INFER" != "1" ]; then
    echo -e "${GREEN} Infer log: $LOG_DIR/openresearcher_train_infer.log${NC}"
fi
if [ "${SKIP_JUDGE:-0}" != "1" ]; then
    echo -e "${GREEN} Judge log: $LOG_DIR/openresearcher_train_judge.log${NC}"
fi
echo -e "${GREEN}============================================${NC}"
