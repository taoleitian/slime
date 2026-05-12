#!/bin/bash

# Search-R1 + On-Policy Distillation (split-alpha OPD, self-distillation):
#   Same as qwen4b_openresearcher_opd.sh.
#   Optionally support --opd-zero-positive-advantage via OPD_ZERO_POSITIVE_ADVANTAGE=true.
#   Teacher = SearchAgent-8B-hq (frozen reference), Student = SearchAgent-8B-hq (trained)
# 8x B200 (192 GB each) GPU layout:
#   GPU 0-1    →  Teacher sglang servers (SearchAgent-8B-hq, TP=1 each, ref weights)
#   GPU 2-7    →  Student training + rollout colocated (SearchAgent-8B-hq, TP=2, DP=3)
#
# Run inside the training pod (slimerl/slime:v0.2.1).
# PVC mounted at /data; user data under /data/users/leitian with:
#   /data/users/leitian/models/{SearchAgent-8B-hq, SearchAgent-8B-hq_torch_dist, Qwen3-32B-AWorld}
#
# The retrieval server runs on a remote machine. Set RETRIEVAL_URL env var.
#
# Usage: bash examples/search-r1/train/researcher/qwen8b_openresearcher_opd.sh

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
pkill -f "megatron" || true
fuser -k ${TEACHER_PORT:-13149}/tcp 2>/dev/null || true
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

# Multi-hop JSONL: inject first N hop_chain steps (0=off).
: "${SEARCH_R1_HOP_CHAIN_STEPS:=0}"

TASK_NAME="${TASK_NAME:-4B_new_prompt}"
PROJECT_NAME="qwen4b_instruct"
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
  exit 1
fi

if [ ! -f "$EVAL_DATA" ]; then
  echo "ERROR: Eval data not found: $EVAL_DATA"
  exit 1
fi

# Teacher-side hint controls: use hop_chain from data as hint (set in search_agent/_core.py).
# Disabling ref_gt so the teacher sees hop_chain hint instead of the reference answer string.
OPD_TEACHER_USE_REF_GT=${OPD_TEACHER_USE_REF_GT:-false}
OPD_TEACHER_REF_GT_FIELD=${OPD_TEACHER_REF_GT_FIELD:-ground_truth}

OPD_TOOL_KL_ALPHA=${OPD_TOOL_KL_ALPHA:-0.5}
OPD_ANSWER_KL_ALPHA=${OPD_ANSWER_KL_ALPHA:-0.2}
# Reverse KL per-token clip threshold c; enabled by default for this recipe.
OPD_REVERSE_KL_CLIP=${OPD_REVERSE_KL_CLIP:-3.0}
# In split_alpha mode, keep top-p tokens by |reverse-KL| within each group (tool/non-tool).
# e.g. 0.2 = top 20%, 0.4 = top 40%, 1.0 = disable (use all tokens).
OPD_SPLIT_ALPHA_TOP_P=${OPD_SPLIT_ALPHA_TOP_P:-1.0}
# Entropy-based top-p token filter: only optimize the tokens with the highest student entropy.
# Applied globally on all assistant tokens after split_alpha weighting.
# e.g. 0.2 = only top 20% highest-entropy tokens, 1.0 = disable (use all tokens).
# Requires --use-rollout-entropy; auto-enabled below when OPD_ENTROPY_TOP_P < 1.0.
OPD_ENTROPY_TOP_P=${OPD_ENTROPY_TOP_P:-1.0}
# Set to true to treat <answer>...</answer> as separate KL term; false = merge into non-tool
OPD_USE_ANSWER_KL=${OPD_USE_ANSWER_KL:-False}
# Whether to zero OPD KL penalty on positive samples (reward==1).
# false = keep OPD active on positive samples (default).
OPD_ZERO_POSITIVE_ADVANTAGE=${OPD_ZERO_POSITIVE_ADVANTAGE:-false}
# Outcome-aware token-level KL filter:
#   positive samples → only optimize tokens where KL < 0 (student below teacher)
#   negative samples → only optimize tokens where KL > 0 (student overconfident vs teacher)
OPD_OUTCOME_SELECTIVE_KL=${OPD_OUTCOME_SELECTIVE_KL:-false}

# ── Teacher sglang servers (Qwen3-32B-AWorld on GPU 0 and 1) ─────────────────
TEACHER_IP="127.0.0.1"
TEACHER_PORT_0=13149
TEACHER_PORT_1=13150

mkdir -p /tmp

for IDX in 0 1; do
  PORT_VAR="TEACHER_PORT_${IDX}"
  PORT=${!PORT_VAR}
  LOG_FILE="/tmp/sglang_teacher_${IDX}_$(head /dev/urandom | tr -dc A-Za-z0-9 | head -c 6).log"
  eval "TEACHER_LOG_${IDX}=\"$LOG_FILE\""
  touch "$LOG_FILE"

  fuser -k $PORT/tcp 2>/dev/null || true
  pids=$(lsof -t -iTCP:$PORT -sTCP:LISTEN 2>/dev/null || true)
  if [ -n "$pids" ]; then
    echo "Killing teacher port $PORT pids: $pids"
    kill -9 $pids || true
  fi
# --model-path /data/users/leitian/ckpt/multi-doc-5hop_1doc/grpo_5hop_1doc_baseline/ckpt/iter_0000399_hf
  echo "Starting teacher server $IDX (SearchAgent-8B-hq, TP=1 on GPU $IDX, port $PORT)..."
  CUDA_VISIBLE_DEVICES=$IDX python3 -m sglang.launch_server \
      --model-path  /data/users/leitian/models/Qwen3-4B-Instruct-2507 \
      --host 0.0.0.0 \
      --port $PORT \
      --tp 1 \
      --chunked-prefill-size 4096 \
      --mem-fraction-static 0.5 \
      --max-running-requests 64 \
      --dtype bfloat16 \
      > "$LOG_FILE" 2>&1 &
done

for IDX in 0 1; do
  PORT_VAR="TEACHER_PORT_${IDX}"
  PORT=${!PORT_VAR}
  LOG_VAR="TEACHER_LOG_${IDX}"
  LOG_FILE=${!LOG_VAR}
  until curl -sf http://$TEACHER_IP:$PORT/health_generate > /dev/null; do
      echo "  Waiting for teacher server $IDX on port $PORT..."
      tail -n 5 "$LOG_FILE" 2>/dev/null || true
      sleep 5
  done
  curl http://$TEACHER_IP:$PORT/get_model_info
  echo "Teacher server $IDX is up at $TEACHER_IP:$PORT."
done

sleep 10

# ── Student training on GPU 2-7 (6 GPUs, TP=2, DP=3) ────────────────────────
export CUDA_VISIBLE_DEVICES=2,3,4,5,6,7
export PYTHONBUFFERED=16

HAS_NVLINK=1  # B200 8-GPU nodes have NVSwitch

source "$SLIME_DIR/scripts/models/qwen3-4B-Instruct-2507.sh"

CKPT_ARGS=(
   --hf-checkpoint /data/users/leitian/models/Qwen3-4B-Instruct-2507
   --ref-load /data/users/leitian/models/Qwen3-4B-Instruct-2507-torch-dist
   #--ref-load /data/users/leitian/ckpt/slime-opd-openresearcher/grpo_5hop/ckpt/iter_0000049_torch_dist
   --load $CKPT_DIR
   --save $CKPT_DIR
   --save-interval 50
)
ROLLOUT_ARGS=(
   --prompt-data $PROMPT_DATA
   --input-key prompt
   --label-key reward_model
   # OPD: reward_func returns sglang logprob dict (with raw_reward key added).
   # post_process_rewards computes actual training reward; use raw_reward here for rollout-time metrics.
   --reward-key reward
   # search_agent.generate builds chat template explicitly; do not also enable dataset-level template.
   --rollout-shuffle
   --num-rollout 3000
   --rollout-batch-size 32
   --n-samples-per-prompt 8
   --rollout-max-response-len 4096
   --rollout-max-context-len 48000
   --rollout-temperature 1.0
   --rollout-jsonl-dir "$ROLLOUT_JSONL_DIR"
   --global-batch-size 96
   --balance-data
)

EVAL_ARGS=(
   --eval-interval 25
   #--skip-eval-before-train
   --n-samples-per-eval-prompt 1
   --custom-eval-rollout-log-function-path search_r1_rollout_log.log_eval_rollout
   --eval-prompt-data "$EVAL_DATASET_NAME" "$EVAL_DATA"
   --eval-input-key prompt
   --eval-label-key reward_model
   # Eval uses raw_reward (0/1 EM) from reward dict.
   --eval-reward-key raw_reward
   --eval-max-response-len 8192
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
   --use-opd
   --opd-type sglang
   --opd-mode split_alpha
   --opd-tool-kl-alpha ${OPD_TOOL_KL_ALPHA}
   --opd-split-alpha-top-p ${OPD_SPLIT_ALPHA_TOP_P}
   --opd-entropy-top-p ${OPD_ENTROPY_TOP_P}
   --opd-reverse-kl-clip ${OPD_REVERSE_KL_CLIP}
   --opd-kl-coef 1.0
   # --opd-advantage-group-normalization
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.2
   --calculate-per-token-loss
   # Enable TIS (off-policy importance sampling correction)
   --use-tis
)
if [ "$OPD_USE_ANSWER_KL" = "true" ]; then
  GRPO_ARGS+=( --opd-use-answer-kl --opd-answer-kl-alpha "${OPD_ANSWER_KL_ALPHA}" )
fi
# Entropy top-p filter requires rollout entropy to be computed.
if awk "BEGIN {exit !($OPD_ENTROPY_TOP_P < 1.0)}"; then
  GRPO_ARGS+=( --use-rollout-entropy )
fi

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

# Colocated: 6 GPUs = 3 training actors (DP=3, TP=2) + 3 rollout engines (one per GPU pair)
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
   --custom-rm-path search_r1_opd.reward_func
   --custom-reward-post-process-path search_r1_opd.post_process_rewards
   --custom-rollout-log-function-path search_r1_rollout_log.log_rollout
   --search-r1-outcome-reward-coef 0.0
   --search-r1-format-score 0.1
   --search-r1-zero-advantage-return-zero
   # Use hop_chain from data as teacher hint (written to sample.metadata["hint"] in _core.py).
   # Teacher sees: rendered_prompt + "\n\nHint: {hop_chain}\n\n" + student response tokens.
   # Token alignment: hint is inserted before <|im_start|>assistant\n so tail resp_len tokens match.
   --search-r1-use-hint
   #--search-r1-inject-source-docs
   # Base teacher RM URL; reward_func will also try PORT+1 for load-balancing.
   --rm-url http://$TEACHER_IP:$TEACHER_PORT_0/generate
   # TIS configuration (see examples/train_infer_mismatch_helper/mis.yaml)
   --custom-config-path examples/train_infer_mismatch_helper/mis.yaml
   --custom-tis-function-path examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp
)
if [ "$OPD_ZERO_POSITIVE_ADVANTAGE" = "true" ] || [ "$OPD_ZERO_POSITIVE_ADVANTAGE" = "True" ]; then
  CUSTOM_ARGS+=( --opd-zero-positive-advantage )
fi
if [ "$OPD_OUTCOME_SELECTIVE_KL" = "true" ] || [ "$OPD_OUTCOME_SELECTIVE_KL" = "True" ]; then
  CUSTOM_ARGS+=( --opd-outcome-selective-kl )
fi
if [ "${SEARCH_R1_HOP_CHAIN_STEPS}" -gt 0 ] 2>/dev/null; then
  CUSTOM_ARGS+=(--search-r1-hop-chain-steps "${SEARCH_R1_HOP_CHAIN_STEPS}")
fi

if [ "$OPD_TEACHER_USE_REF_GT" = "true" ]; then
  CUSTOM_ARGS+=(
    --opd-teacher-use-reference-ground-truth
    --opd-teacher-reference-gt-field "$OPD_TEACHER_REF_GT_FIELD"
  )
fi

# ── Launch Ray cluster on GPU 2-7 (6 GPUs: 3 actors (TP=2) + 3 rollout engines) ─
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head \
    --node-ip-address ${MASTER_ADDR} \
    --num-gpus 6 \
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
    \"PYTORCH_CUDA_ALLOC_CONF\": \"\",
    \"PYTORCH_ALLOC_CONF\": \"\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 6 \
   --num-gpus-per-node 6 \
   --colocate \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${EVAL_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]} \
   ${CUSTOM_ARGS[@]} \
   --search-r1-max-turns 40
