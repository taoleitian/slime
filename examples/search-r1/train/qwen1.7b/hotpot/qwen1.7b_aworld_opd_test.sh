#!/bin/bash

# Search-R1 + On-Policy Distillation (split-alpha OPD):
#   Qwen3-4B student + 2x Qwen3-32B teacher
#   8x B200 (192 GB each) GPU layout:
#     GPU 0-1    →  Teacher sglang servers (Qwen3-32B, TP=1 each)
#     GPU 2-7    →  Student training + rollout colocated (Qwen3-4B, DP=6)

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
export RETRIEVAL_URL="http://localhost:8000/"

TASK_NAME="${TASK_NAME:-Qwen3-4B-self-imitation0.2}"
# ── Paths (PVC at /data, user dir at /data/users/leitian) ─────────────────────
MODEL_DIR=${MODEL_DIR:-/data/users/leitian/models}
DATA_DIR=${DATA_DIR:-/data/users/leitian}
#PROMPT_DATA=${PROMPT_DATA:-$DATA_DIR/asearcher_en_no_math_train/train.parquet}
EVAL_DATA=${EVAL_DATA:-/data/users/leitian/ASearcher-test-data/HotpotQA_rand1000/test_slime_eval.jsonl}
PROMPT_DATA=${PROMPT_DATA:-$DATA_DIR/nq_hotpotqa_train/train_with_hints.jsonl}
EXP_DIR_BASE=${EXP_DIR_BASE:-/data/users/leitian/ckpt/${TASK_NAME}}
CKPT_DIR=${CKPT_DIR:-$EXP_DIR_BASE/ckpt/qwen4b/full_opd}
ROLLOUT_JSONL_DIR=${ROLLOUT_JSONL_DIR:-$EXP_DIR_BASE/rollout}
MEGATRON_LM=${MEGATRON_LM:-/root/Megatron-LM}
SLIME_DIR=${SLIME_DIR:-/root/slime}
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

if [ ! -f "$PROMPT_DATA" ]; then
  echo "ERROR: Prompt data not found: $PROMPT_DATA"
  echo "Set PROMPT_DATA to a valid parquet/jsonl file before launching."
  exit 1
fi

# Teacher mode: ref_gt = inject full reference solution into teacher prompt;
# hint = use dataset hint in prompt (no ref GT). Set to false for hint mode.
OPD_TEACHER_USE_REF_GT=${OPD_TEACHER_USE_REF_GT:-true}
OPD_TEACHER_REF_GT_FIELD=${OPD_TEACHER_REF_GT_FIELD:-ground_truth}
# OPD split-alpha weights:
#   tool alpha   = OPD_TOOL_KL_ALPHA
#   answer alpha = OPD_ANSWER_KL_ALPHA (only when OPD_USE_ANSWER_KL=true)
#   other alpha  = 1 - tool - answer (or 1 - tool when answer disabled)
OPD_TOOL_KL_ALPHA=${OPD_TOOL_KL_ALPHA:-0.4}
OPD_ANSWER_KL_ALPHA=${OPD_ANSWER_KL_ALPHA:-0.2}
# Set to true to treat <answer>...</answer> as separate KL term; false = merge into non-tool
OPD_USE_ANSWER_KL=${OPD_USE_ANSWER_KL:-true}
# OPD alignment debug print (token id + teacher/student logp):
# set to false to disable.
OPD_DEBUG_LOGP_ALIGNMENT=${OPD_DEBUG_LOGP_ALIGNMENT:-true}
OPD_DEBUG_LOGP_MAX_SAMPLES=${OPD_DEBUG_LOGP_MAX_SAMPLES:-2}
OPD_DEBUG_LOGP_MAX_TOKENS=${OPD_DEBUG_LOGP_MAX_TOKENS:-128}
# Unified success handling for OPD:
#   0.0 => zero OPD on successful samples (legacy --zero-opd-adv-on-success behavior)
#   >0  => positive self-imitation-style bonus on successful samples
SUCCESS_SELF_IMITATION_ADV_VALUE=${SUCCESS_SELF_IMITATION_ADV_VALUE:-0.2}

# ── Teacher sglang servers (Qwen3-32B on GPU 0 and 1) ────────────────────────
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

  echo "Starting teacher server $IDX (Qwen3-32B, TP=1 on GPU $IDX, port $PORT)..."
  CUDA_VISIBLE_DEVICES=$IDX python3 -m sglang.launch_server \
      --model-path $MODEL_DIR/Qwen3-4B\
      --host 0.0.0.0 \
      --port $PORT \
      --tp 1 \
      --chunked-prefill-size 4096 \
      --mem-fraction-static 0.85 \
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

# ── Student training on GPU 2-7 (6 GPUs) ─────────────────────────────────────
export CUDA_VISIBLE_DEVICES=2,3,4,5,6,7
export PYTHONBUFFERED=16

HAS_NVLINK=1  # B200 8-GPU nodes have NVSwitch

source "$SLIME_DIR/scripts/models/qwen3-4B.sh"

CKPT_ARGS=(
   --hf-checkpoint $MODEL_DIR/Qwen3-4B
   --ref-load $MODEL_DIR/Qwen3-4B_torch_dist
   --load $CKPT_DIR
   --save $CKPT_DIR
   --save-interval 50
)

ROLLOUT_ARGS=(
   --prompt-data $PROMPT_DATA
   --input-key prompt
   --label-key reward_model
   # Keep a single template path: generate_with_search_qwen3.generate
   # builds chat template explicitly; do not also enable dataset-level template.
   --rollout-shuffle
   --num-rollout 3000
   --rollout-batch-size 66
   --n-samples-per-prompt 8
   --rollout-max-response-len 8192
   --rollout-temperature 1.0
   --rollout-jsonl-dir "$ROLLOUT_JSONL_DIR"
   --global-batch-size 66
   --balance-data
)

EVAL_ARGS=(
   --eval-interval 50
   --skip-eval-before-train
   --eval-prompt-data hotpotqa_val "$EVAL_DATA"
   --eval-input-key prompt
   --eval-label-key reward_model
   # Evaluate on raw (unweighted) reward from RM dict payload.
   --eval-reward-key raw_reward
)

PERF_ARGS=(
   --tensor-model-parallel-size 1
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --use-dynamic-batch-size
   --max-tokens-per-gpu 32768
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-opd
   --opd-type sglang
   --opd-mode split_alpha
   --opd-tool-kl-alpha ${OPD_TOOL_KL_ALPHA}
   --opd-kl-coef 0.2
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
   --calculate-per-token-loss
   #--normalize-advantages

   # Enable TIS (off-policy importance sampling correction)
   --use-tis
   #--use-kl-loss # this is not needed because we are using the custom reward function
)
if [ "$OPD_USE_ANSWER_KL" = "true" ]; then
  GRPO_ARGS+=( --opd-use-answer-kl --opd-answer-kl-alpha "${OPD_ANSWER_KL_ALPHA}" )
fi
if [ "$OPD_DEBUG_LOGP_ALIGNMENT" = "true" ]; then
  GRPO_ARGS+=(
    --opd-debug-logp-alignment
    --opd-debug-logp-max-samples "${OPD_DEBUG_LOGP_MAX_SAMPLES}"
    --opd-debug-logp-max-tokens "${OPD_DEBUG_LOGP_MAX_TOKENS}"
  )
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
   --wandb-project slime-opd-hotpotqa
   --wandb-group ${TASK_NAME}
   --wandb-key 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
)

# Colocated: 6 GPUs = 6 training actors (DP=6) + 6 rollout engines (one per GPU)
SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 1
   --sglang-mem-fraction-static 0.6
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

CUSTOM_ARGS=(
   --custom-generate-function-path generate_with_search_qwen3.generate
   --custom-rm-path search_r1_opd.reward_func
   --custom-reward-post-process-path search_r1_opd.post_process_rewards
   --custom-rollout-log-function-path search_r1_rollout_log.log_rollout
   --search-r1-use-hint
   --search-r1-outcome-reward-coef 0.0
   # Keep format shaping on even when outcome reward is disabled:
   # non-zero-advantage samples with a closed <answer>...</answer> get this reward.
   --search-r1-format-score 0.2
  --self-imitation-adv-on-success
  --success-self-imitation-adv-value "${SUCCESS_SELF_IMITATION_ADV_VALUE}"
   --search-r1-zero-advantage-return-zero
   --search-r1-max-turns 3
   # Base teacher RM URL; reward_func will also try PORT+1 for load-balancing.
   --rm-url http://$TEACHER_IP:$TEACHER_PORT_0/generate
   # TIS configuration (see examples/train_infer_mismatch_helper/mis.yaml)
   --custom-config-path examples/train_infer_mismatch_helper/mis.yaml
   --custom-tis-function-path examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp
)

if [ "$OPD_TEACHER_USE_REF_GT" = "true" ]; then
  CUSTOM_ARGS+=(
    --opd-teacher-use-reference-ground-truth
    --opd-teacher-reference-gt-field "$OPD_TEACHER_REF_GT_FIELD"
  )
fi

# ── Launch Ray cluster on GPU 2-7 (7 GPUs: 7 actors + 7 rollout engines) ─────
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head \
    --node-ip-address ${MASTER_ADDR} \
    --num-gpus 6 \
    --disable-usage-stats \
    --dashboard-host=0.0.0.0 \
    --dashboard-port=8265

cd $SLIME_DIR
WANDB_API_KEY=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
RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"$MEGATRON_LM:$SLIME_DIR/examples/search-r1:$SCRIPT_DIR\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"WANDB_API_KEY\": \"${WANDB_API_KEY}\",
    \"RETRIEVAL_URL\": \"${RETRIEVAL_URL}\",
    \"PYTORCH_CUDA_ALLOC_CONF\": \"\"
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
   ${CUSTOM_ARGS[@]}

