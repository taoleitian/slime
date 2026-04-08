#!/bin/bash
# =============================================================================
# BrowseComp-Plus: search_agent 评测（自包含：分片 / 合并，不调用
# run_openresearcher_train_eval_search_agent.sh）。仍使用
# run_openresearcher_train_eval_search_agent_worker.sh 起 SGLang + infer。
#
# 输入 JSONL 每行需含 question；browsecomp_plus_qa.jsonl 含 answer / qid。
#
# 环境变量与 train_eval 编排脚本一致，默认针对 BrowseComp：
#   DATA, OUT, MODEL, RETRIEVAL_URL
#   NUM_SHARDS（未设则按 nvidia-smi 可见 GPU 数，否则 8）
#   START_INDEX, MAX_SAMPLES, SHARD_BASE_PORT, PORT_STRIDE, SHARD_CONCURRENCY, ...
#   SLIME_EVAL_ROOT  评测输出与分片临时目录根（默认 /data/slime/slime_search_agent_eval）
#
# 用法：
#   bash data/synthetic/run_browsecomp_search_agent.sh
#   NUM_SHARDS=1 MODEL=/path/to/hf bash data/synthetic/run_browsecomp_search_agent.sh
#
# 合并后的 OUT 每行会带 em（0/1）与 reward（0.0/1.0），与 qa_em_format.em_check 一致。
# 亦可：python examples/search-r1/scripts/compute_openresearcher_traj_em.py --input <OUT>
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"
export REPO_ROOT

SLIME_EVAL_ROOT="${SLIME_EVAL_ROOT:-/data/slime/slime_search_agent_eval}"
mkdir -p "${SLIME_EVAL_ROOT}/browsecomp/tmp" "${SLIME_EVAL_ROOT}/browsecomp/out"

DATA="${DATA:-/root/slime/data/test/browsecomp_plus_qa.jsonl}"
# --- BrowseComp defaults（可被环境变量覆盖）---
OUT="${OUT:-${SLIME_EVAL_ROOT}/browsecomp/out/browsecomp_plus_search_agent_traj.jsonl}"
MODEL="${MODEL:-/data/users/leitian/ckpt/multi-doc-5hop_2doc/grpo_5hop_thinking_new/ckpt/iter_0000349_hf}"

# Default shard count: visible GPUs when NUM_SHARDS unset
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
RETRIEVAL_URL=http://127.0.0.1:18000/
SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.85}"
SGLANG_MAX_RUNNING_REQUESTS="${SGLANG_MAX_RUNNING_REQUESTS:-32}"
SGLANG_DTYPE="${SGLANG_DTYPE:-bfloat16}"
EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS:---chunked-prefill-size 4096}"

export PATH="${HOME}/.local/bin:${PATH}"
export MODEL TP_SIZE ROLLOUTS_PER_SAMPLE MAX_TURNS MAX_TOTAL_INPUT_TOKENS MAX_NEW_TOKENS \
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

SHARD_WORKDIR="${SHARD_WORKDIR:-$(mktemp -d "${SLIME_EVAL_ROOT}/browsecomp/tmp/shards_XXXXXX")}"
echo "Shard workdir: $SHARD_WORKDIR"

SLICE="$SHARD_WORKDIR/input_slice.jsonl"
tail -n "+$((START_INDEX + 1))" "$DATA" | head -n "$MAX_SAMPLES" > "$SLICE"

TOTAL_LINES=$(wc -l < "$SLICE" | tr -d ' ')
echo "Lines after START_INDEX=$START_INDEX, MAX_SAMPLES=$MAX_SAMPLES: $TOTAL_LINES"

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
    export BROWSECOMP_TRAJ_PATH="$OUT"
    python3 - <<'PY'
import json
import os
import sys

repo = os.environ["REPO_ROOT"]
path = os.environ["BROWSECOMP_TRAJ_PATH"]
sys.path.insert(0, os.path.join(repo, "examples", "search-r1"))
from qa_em_format import em_check  # noqa: E402
from search_agent_helpers import extract_exact_answer  # noqa: E402

def _prediction_for_em(row):
    ma = row.get("model_answer")
    if isinstance(ma, str) and ma.strip():
        return ma.strip()
    resp = row.get("response")
    if isinstance(resp, str) and resp:
        return extract_exact_answer(resp).strip()
    return ""

def _enrich_record(rec):
    gold = rec.get("answer")
    if gold is None:
        rec["em"] = None
        rec["reward"] = None
        return
    if isinstance(gold, str) and not gold.strip():
        rec["em"] = None
        rec["reward"] = None
        return
    if isinstance(gold, list) and len(gold) == 0:
        rec["em"] = None
        rec["reward"] = None
        return
    pred = _prediction_for_em(rec)
    try:
        em = int(em_check(pred, gold))
    except Exception:
        em = 0
    rec["em"] = em
    rec["reward"] = float(em)

records = []
with open(path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass
for rec in records:
    _enrich_record(rec)
with open(path, "w", encoding="utf-8") as wf:
    for rec in records:
        wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"enriched {len(records)} records (em/reward) -> {path}")
PY
    if [ "$KEEP_SHARD_WORKDIR" != "1" ]; then
        rm -rf "$SHARD_WORKDIR"
    fi
    echo "Done."
    exit 0
fi

echo "============================================"
echo " BrowseComp search_agent sharded infer (sample_idx % $NUM_SHARDS)"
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
import sys

repo = os.environ["REPO_ROOT"]
sys.path.insert(0, os.path.join(repo, "examples", "search-r1"))
from qa_em_format import em_check  # noqa: E402
from search_agent_helpers import extract_exact_answer  # noqa: E402

out = os.environ["MERGE_OUT"]
root = os.environ["MERGE_DIR"]
n = int(os.environ["MERGE_SHARDS"])


def _prediction_for_em(row):
    ma = row.get("model_answer")
    if isinstance(ma, str) and ma.strip():
        return ma.strip()
    resp = row.get("response")
    if isinstance(resp, str) and resp:
        return extract_exact_answer(resp).strip()
    return ""


def _enrich_record(rec):
    gold = rec.get("answer")
    if gold is None:
        rec["em"] = None
        rec["reward"] = None
        return
    if isinstance(gold, str) and not gold.strip():
        rec["em"] = None
        rec["reward"] = None
        return
    if isinstance(gold, list) and len(gold) == 0:
        rec["em"] = None
        rec["reward"] = None
        return
    pred = _prediction_for_em(rec)
    try:
        em = int(em_check(pred, gold))
    except Exception:
        em = 0
    rec["em"] = em
    rec["reward"] = float(em)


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
for rec in records:
    _enrich_record(rec)
os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
with open(out, "w", encoding="utf-8") as wf:
    for rec in records:
        wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"merged {len(records)} records (em/reward) -> {out}")
PY

if [ "$KEEP_SHARD_WORKDIR" != "1" ]; then
    rm -rf "$SHARD_WORKDIR"
    echo "Removed workdir."
else
    echo "Kept SHARD_WORKDIR=$SHARD_WORKDIR (KEEP_SHARD_WORKDIR=1)"
fi

echo "Done."
