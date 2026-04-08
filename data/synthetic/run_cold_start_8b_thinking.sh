#!/bin/bash
# =============================================================================
# Cold-start SFT data generation for Qwen3-4B GRPO training.
#
# Pipeline:
#   1) (Optional) Download SearchAgent-8B-hq from HuggingFace
#   2) Run sharded search_agent inference on 1hop_10k.jsonl using the 8B
#      teacher model (8 shards × 1 B200 GPU each)
#   3) Filter correct trajectories (reward >= 1.0) → cold_start_1hop_correct.jsonl
#
# Usage:
#   bash run_cold_start_8b_thinking.sh              # infer + filter (model is local)
#   SKIP_DOWNLOAD=0 bash run_cold_start_8b_thinking.sh  # force download step
#   MAX_SAMPLES=1000 bash run_cold_start_8b_thinking.sh # quick test run
#
# Env overrides:
#   SKIP_DOWNLOAD       If 1, skip huggingface-cli download (default 1)
#   NUM_SHARDS          Parallel SGLang shards/GPUs (default 8)
#   MAX_SAMPLES         Number of input samples to process (default 10000)
#   ROLLOUTS_PER_SAMPLE Rollouts per question (default 4, more = more positives)
#   MAX_NEW_TOKENS      Max tokens per generation step (default 2048)
#   MAX_TURNS           Max agent turns per sample (default 20)
#   RETRIEVAL_URL       Search service URL (default http://127.0.0.1:8000/)
#   SHARD_BASE_PORT     Base port for SGLang servers (default 13149)
#   SHARD_WORKDIR       Shard slice + outputs (default: .../data/synthetic/cold_start_shards).
#                       Removed and recreated at the start of step [2/3].
# =============================================================================

set -euo pipefail

SLIME_ROOT="/root/slime"
MODEL_DIR="/data/users/leitian/ckpt/slime-opd-openresearcher/grpo_5hop/ckpt//iter_0000049_hf"
HF_MODEL_ID="SearchAgent-8B-hq"
DATA="data/synthetic/multi-doc/5hop_2doc.jsonl"
OUT_RAW="/root/slime/data/synthetic/hop/1hop_10k_searchagent8b_traj.jsonl"
OUT_FILTERED="/root/slime/data/synthetic/hop/1hop_10k_searchagent8b_cold_start_correct.jsonl"

SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-1}"
NUM_SHARDS="${NUM_SHARDS:-8}"
MAX_SAMPLES="${MAX_SAMPLES:-100000}"
ROLLOUTS_PER_SAMPLE="${ROLLOUTS_PER_SAMPLE:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
MAX_TURNS="${MAX_TURNS:-20}"
RETRIEVAL_URL="${RETRIEVAL_URL:-http://127.0.0.1:8000/}"
SHARD_BASE_PORT="${SHARD_BASE_PORT:-13149}"

export PATH="${HOME}/.local/bin:${PATH}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo "============================================"
echo " Cold-start data generation (8B teacher)"
echo "============================================"
echo " Model:            $HF_MODEL_ID"
echo " Model dir:        $MODEL_DIR"
echo " Input data:       $DATA"
echo " Raw trajectories: $OUT_RAW"
echo " Filtered output:  $OUT_FILTERED"
echo " Shards (GPUs):    $NUM_SHARDS"
echo " Max samples:      $MAX_SAMPLES"
echo " Rollouts/sample:  $ROLLOUTS_PER_SAMPLE"
echo " Max turns:        $MAX_TURNS"
echo " Max new tokens:   $MAX_NEW_TOKENS"
echo " Retrieval URL:    $RETRIEVAL_URL"
echo "============================================"

# ===================== 0. Preflight =====================
if [ ! -f "$DATA" ]; then
    echo -e "${RED}ERROR: input data not found: $DATA${NC}"
    exit 1
fi

if ! curl -s --connect-timeout 5 "$RETRIEVAL_URL" > /dev/null 2>&1; then
    echo -e "${RED}ERROR: search service not reachable at $RETRIEVAL_URL${NC}"
    echo "       Start it first, or set RETRIEVAL_URL to the correct address."
    exit 1
fi
echo -e "${GREEN}Search service reachable: $RETRIEVAL_URL${NC}"

# ===================== 1. Download model =====================
if [ "$SKIP_DOWNLOAD" = "1" ]; then
    echo -e "\n${YELLOW}[1/3] Skipping download (SKIP_DOWNLOAD=1).${NC}"
    if [ ! -d "$MODEL_DIR" ]; then
        echo -e "${RED}ERROR: MODEL_DIR not found and SKIP_DOWNLOAD=1: $MODEL_DIR${NC}"
        exit 1
    fi
else
    echo -e "\n${YELLOW}[1/3] Downloading $HF_MODEL_ID ...${NC}"
    mkdir -p "$MODEL_DIR"
    huggingface-cli download "$HF_MODEL_ID" \
        --local-dir "$MODEL_DIR" \
        --local-dir-use-symlinks False
    echo -e "${GREEN}Download complete: $MODEL_DIR${NC}"
fi

# ===================== 2. Sharded inference =====================
echo -e "\n${YELLOW}[2/3] Running sharded search_agent inference ($NUM_SHARDS shards)...${NC}"

WORKER="${SLIME_ROOT}/data/synthetic/run_openresearcher_train_eval_search_agent_worker.sh"
if [ ! -f "$WORKER" ]; then
    echo -e "${RED}ERROR: worker script not found: $WORKER${NC}"
    exit 1
fi

SHARD_WORKDIR="${SHARD_WORKDIR:-${SLIME_ROOT}/data/synthetic/cold_start_shards}"
rm -rf "$SHARD_WORKDIR"
mkdir -p "$SHARD_WORKDIR"
echo "Shard workdir: $SHARD_WORKDIR"

# Slice input
SLICE="$SHARD_WORKDIR/input_slice.jsonl"
head -n "$MAX_SAMPLES" "$DATA" > "$SLICE"
TOTAL_LINES=$(wc -l < "$SLICE" | tr -d ' ')
echo "Input lines: $TOTAL_LINES"

export MODEL="$MODEL_DIR"
export RETRIEVAL_URL
export TP_SIZE=1
export ROLLOUTS_PER_SAMPLE
export MAX_TURNS
export MAX_TOTAL_INPUT_TOKENS=32768
export MAX_NEW_TOKENS
export TEMPERATURE=0.7
export TOP_P=0.95
export TOP_K=20
export SGLANG_MEM_FRACTION_STATIC=0.85
export SGLANG_MAX_RUNNING_REQUESTS=64
export SGLANG_DTYPE=bfloat16
export EXTRA_SGLANG_ARGS="--chunked-prefill-size 4096"

pids=()
PORT_STRIDE=20

for i in $(seq 0 $((NUM_SHARDS - 1))); do
    (
        set -euo pipefail
        export NUM_REPLICAS=1
        export GPU_OFFSET="$i"
        export BASE_PORT=$((SHARD_BASE_PORT + i * PORT_STRIDE))
        export DATA="$SLICE"
        export OUT="$SHARD_WORKDIR/shard_${i}.jsonl"
        export LOG_DIR="$SHARD_WORKDIR/shard_${i}_logs"
        export CONCURRENCY=8
        export START_INDEX=0
        export MAX_SAMPLES=999999999
        export NUM_SHARDS="$NUM_SHARDS"
        export SHARD_ID="$i"
        export RESUME=0
        echo "[shard $i] GPU=$i port=$BASE_PORT -> $OUT"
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
    echo -e "${RED}ERROR: one or more shards failed. Logs: $SHARD_WORKDIR/shard_*_logs/${NC}"
    exit 1
fi

# Merge shards sorted by sample_idx, rollout_id
mkdir -p "$(dirname "$OUT_RAW")"
python3 << PY
import json, os

out = "$OUT_RAW"
root = "$SHARD_WORKDIR"
n = $NUM_SHARDS
records = []
for i in range(n):
    fp = os.path.join(root, f"shard_{i}.jsonl")
    if not os.path.isfile(fp):
        print(f"WARNING: missing shard {fp}")
        continue
    with open(fp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

records.sort(key=lambda x: (int(x.get("sample_idx", 10**12)), int(x.get("rollout_id", 0))))
with open(out, "w", encoding="utf-8") as wf:
    for rec in records:
        wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"Merged {len(records)} records -> {out}")
PY

rm -rf "$SHARD_WORKDIR"
echo -e "${GREEN}Raw trajectories: $OUT_RAW${NC}"

# ===================== 3. Filter correct trajectories =====================
echo -e "\n${YELLOW}[3/3] Filtering correct trajectories (reward >= 1.0)...${NC}"

python3 << PY
import json

in_path = "$OUT_RAW"
out_path = "$OUT_FILTERED"

total = correct = 0
with open(in_path, encoding="utf-8") as fin, \
     open(out_path, "w", encoding="utf-8") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        total += 1
        r = obj.get("reward", {})
        reward = r.get("reward", r) if isinstance(r, dict) else r
        if isinstance(reward, (int, float)) and reward >= 1.0:
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            correct += 1

print(f"Total trajectories: {total}")
print(f"Correct (reward>=1.0): {correct} ({100*correct/total:.1f}%)")
print(f"Saved to: {out_path}")
PY

echo -e "\n${GREEN}============================================${NC}"
echo -e "${GREEN} Done!${NC}"
echo -e "${GREEN} Raw:      $OUT_RAW${NC}"
echo -e "${GREEN} Filtered: $OUT_FILTERED${NC}"
echo -e "${GREEN}============================================${NC}"
