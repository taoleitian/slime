#!/bin/bash

# Search-R1 + GRPO only: SearchAgent-8B-hq student (no OPD teacher)
# 8x B200 (192 GB each) GPU layout:
#   GPU 0-7    →  Student training + rollout colocated (DP=8)
#
# Run inside the training pod (slimerl/slime:v0.2.1).
# PVC mounted at /data; user data under /data/users/leitian with:
#   /data/users/leitian/models/{SearchAgent-8B-hq, SearchAgent-8B-hq_torch_dist}
#   /data/users/leitian/asearcher_en_no_math_train/train.parquet
#
# To use ASearcher (en, no-math): prepare train.parquet under /data/users/leitian/asearcher_en_no_math_train/
# then set PROMPT_DATA=/data/users/leitian/asearcher_en_no_math_train/train.parquet
#
# The retrieval server runs on a remote machine. Set RETRIEVAL_URL env var.
#
# Prerequisites:
#   1. bash examples/search-r1/prepare-search-r1-qwen3-4B-8gpu-b200.sh
#   2. Ensure the remote retrieval server is running and reachable.
#
# Usage: bash examples/search-r1/run-search-r1-qwen4B_grpo.sh

set -ex
cd /root/slime
source ~/.bashrc 2>/dev/null || true

# ── Cleanup any previous run ───────────────────────────────────────────────────
ray stop --force 2>/dev/null || true
sleep 2
pkill -f "ray::" || true
pkill -f "sglang::" || true
pkill -f "raylet" || true
pkill -f "sglang.launch_server" || true
rm -rf /tmp/ray*

# ── Remote retrieval server ───────────────────────────────────────────────────
normalize_search_base_url() {
  local u="$1"
  u="${u%/}"
  u="${u%/search}"
  u="${u%/retrieve}"
  echo "${u}/"
}

export RETRIEVAL_URL="${RETRIEVAL_URL:-http://localhost:8000/}"
export RETRIEVAL_URL="$(normalize_search_base_url "${RETRIEVAL_URL}")"
export RETRIEVAL_URL_EVAL="${RETRIEVAL_URL_EVAL:-http://localhost:18000/}"
export RETRIEVAL_URL_EVAL="$(normalize_search_base_url "${RETRIEVAL_URL_EVAL}")"
echo "Train retrieval URL: ${RETRIEVAL_URL}"
echo "Eval retrieval URL: ${RETRIEVAL_URL_EVAL}"

# Multi-hop JSONL: inject first N hop_chain steps (0=off; same semantics as qwen4b_grpo.sh).
: "${SEARCH_R1_HOP_CHAIN_STEPS:=0}"

TASK_NAME="grpo_5hop_1doc_50_test"
PROJECT_NAME="multi-doc-5hop_1doc"
MODEL_DIR=${MODEL_DIR:-/data/users/leitian/models}
DATA_DIR=${DATA_DIR:-/data/users/leitian}
# PROMPT_DATA=${PROMPT_DATA:-$DATA_DIR/asearcher_en_no_math_train/train.parquet}
PROMPT_DATA=${PROMPT_DATA:-/root/slime/data/synthetic/multi-doc/5hop_1docs_pass_train.jsonl}
EXP_DIR_BASE=${EXP_DIR_BASE:-/data/users/leitian/ckpt/${PROJECT_NAME}/${TASK_NAME}}
CKPT_DIR=${CKPT_DIR:-$EXP_DIR_BASE/ckpt}
ROLLOUT_JSONL_DIR=${ROLLOUT_JSONL_DIR:-$EXP_DIR_BASE/rollout}
EVAL_DATASET_NAME=${EVAL_DATASET_NAME:-5hop_test}
EVAL_DATA=${EVAL_DATA:-/root/slime/data/test/browsecomp_plus_qa_openresearcher.jsonl}

MEGATRON_LM=${MEGATRON_LM:-/root/Megatron-LM}
SLIME_DIR=${SLIME_DIR:-/root/slime}
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

if [ ! -f "$PROMPT_DATA" ]; then
  echo "ERROR: Prompt data not found: $PROMPT_DATA"
  echo "  For ASearcher data, prepare train.parquet under $DATA_DIR/asearcher_en_no_math_train/"
  echo "  Then: export PROMPT_DATA=$DATA_DIR/asearcher_en_no_math_train/train.parquet"
  exit 1
fi


if [ ! -f "$EVAL_DATA" ]; then
  echo "ERROR: Eval data not found: $EVAL_DATA"
  echo "  Set EVAL_DATA to your eval jsonl (default: /root/slime/data/synthetic/hop/3hop/test.jsonl)."
  exit 1
fi

# ── Student training on GPU 0-7 (8 GPUs) ─────────────────────────────────────
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONBUFFERED=16

HAS_NVLINK=1  # B200 8-GPU nodes have NVSwitch

source "$SLIME_DIR/scripts/models/qwen3-4B-Instruct-2507.sh"

CKPT_ARGS=(
   --hf-checkpoint /data/users/leitian/ckpt/multi-doc-5hop_2doc/grpo_5hop_thinking_test_new/ckpt/iter_0000049_hf
   --ref-load /data/users/leitian/ckpt/multi-doc-5hop_2doc/grpo_5hop_thinking_test_new/ckpt/iter_0000449_torch_dist
   #--ref-load /data/users/leitian/ckpt/slime-opd-openresearcher/grpo_5hop/ckpt/iter_0000049_torch_dist
   --load $CKPT_DIR
   --save $CKPT_DIR
   --save-interval 50
)

EVAL_ARGS=(
   --eval-interval 25
   --skip-eval-before-train
   --n-samples-per-eval-prompt 1
   --custom-eval-rollout-log-function-path search_r1_rollout_log.log_eval_rollout
   --eval-prompt-data "$EVAL_DATASET_NAME" "$EVAL_DATA"
   --eval-input-key prompt
   --eval-label-key reward_model
   # Eval uses raw_reward (0/1 EM) from reward dict; training uses --reward-key reward.
   --eval-reward-key raw_reward
   # Save n rollouts per eval prompt for cold-start data collection.
)
ROLLOUT_ARGS=(
   --prompt-data $PROMPT_DATA
   --input-key prompt
   --label-key reward_model
   # reward_func returns dict; use "reward" for training (total_reward), raw_reward for eval.
   --reward-key reward
   # generate_with_search_qwen3.generate builds chat template explicitly; do not also enable dataset-level template.
   --rollout-shuffle
   --num-rollout 3000
   --rollout-batch-size 32
   --n-samples-per-prompt 8
   --rollout-max-response-len 8192
   --rollout-max-context-len 48000
   --rollout-temperature 1.0
   --rollout-jsonl-dir "$ROLLOUT_JSONL_DIR"

   --global-batch-size 64
   --balance-data
)
PERF_ARGS=(
   --tensor-model-parallel-size 2
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 4096
   --log-probs-chunk-size 1024
)

GRPO_ARGS=(
   --advantage-estimator grpo
   # pure GRPO, no OPD
   --kl-loss-coef 0.0
   --kl-loss-type low_var_kl
   --entropy-coef 0.0
   --eps-clip 0.2
   --eps-clip-high 0.28
   --calculate-per-token-loss
   # Upweight PG loss on tool-calling tokens (1.0 = no-op; e.g. 2.0 doubles their PG loss)
  --use-tis

)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.01
   --adam-beta1 0.9
   --adam-beta2 0.98
)

WANDB_ARGS=(
   --use-wandb
   --wandb-project ${PROJECT_NAME}
   --wandb-group ${TASK_NAME}
   --wandb-key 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
)

# Colocated: 8 GPUs = 8 training actors (DP=8) + 8 rollout engines (one per GPU)
SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 1
   --sglang-mem-fraction-static 0.4
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

CUSTOM_ARGS=(
   --custom-generate-function-path search_agent.generate
   --custom-rm-path search_agent.reward_func
   --custom-rollout-log-function-path search_r1_rollout_log.log_rollout
   --search-r1-outcome-reward-coef 1.0
   --search-r1-format-score 0.1
   --search-r1-zero-advantage-return-zero
)
if [ "${SEARCH_R1_HOP_CHAIN_STEPS}" -gt 0 ] 2>/dev/null; then
  CUSTOM_ARGS+=(--search-r1-hop-chain-steps "${SEARCH_R1_HOP_CHAIN_STEPS}")
fi

# ── Launch Ray cluster on GPU 0-7 (8 GPUs: 8 actors + 8 rollout engines) ─────
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head \
    --node-ip-address ${MASTER_ADDR} \
    --num-gpus 8 \
    --disable-usage-stats \
    --dashboard-host=0.0.0.0 \
    --dashboard-port=8265

cd $SLIME_DIR

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"$MEGATRON_LM:$SLIME_DIR/examples/search-r1:$SCRIPT_DIR\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"WANDB_API_KEY\": \"${WANDB_API_KEY}\",
    \"RETRIEVAL_URL\": \"${RETRIEVAL_URL}\",
    \"RETRIEVAL_URL_EVAL\": \"${RETRIEVAL_URL_EVAL}\",
    \"PYTORCH_CUDA_ALLOC_CONF\": \"\",
    \"PYTORCH_ALLOC_CONF\": \"\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 8 \
   --num-gpus-per-node 8 \
   --colocate \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${EVAL_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]} \
   ${CUSTOM_ARGS[@]} \
   --search-r1-max-turns 40
