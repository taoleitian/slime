#!/bin/bash

# Search-R1 with GSPO (Group Sequence Policy Optimization) + turn-level reward.
#   GSPO: per-sequence importance ratio (vs GRPO's per-token), better suited for
#   MoE models because sequence-level averaging smooths per-token routing noise.
#   Reference config: tests/test_qwen3_30B_A3B.py (eps-clip 4e-4, kl-coef 0).
#
# Turn-level reward (optional):
#   V(S_k) = mean log P(gold_answer | prefix_k) scored by teacher endpoint(s).
#   Turn advantage pipeline: remaining_space → normalization → post_group_norm.
#
# 8x B200 (192 GB each) GPU layout:
#   GPU 0-1    →  Teacher sglang servers (TP=1 each, for V(S_k) scoring)
#   GPU 2-7    →  Student training + rollout colocated (TP=2, DP=3)
#
# Run inside the training pod (slimerl/slime:v0.2.1).
# The retrieval server runs on a remote machine. Set RETRIEVAL_URL env var.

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

TASK_NAME="${TASK_NAME:-gspo_new}"
PROJECT_NAME="30b_bcplus"
PROMPT_DATA=${PROMPT_DATA:-/root/slime/data/synthetic/multi-doc/3doc/3doc_5hop_pass_openresearcher_drop_allneg.jsonl}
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

# Turn-level reward: credit-assign across tool-calling turns via delta log-prob of gold answer.
# V(S_k) = mean log P(gold_answer | prefix_k) scored by teacher endpoint(s) (--rm-url).
# Pipeline: remaining_space → clip → normalization (no projection/outcome-weighted post transforms)
#   remaining_space:  delta_v_adj = delta_v / (-V(s_t) + epsilon)
#   clip:             delta_v_adj = clip(delta_v_adj, -C, C)
#   normalization:    none | mean | zscore | group_mean
#   post_group_norm:  subtract group mean over all turns × all rollouts of same prompt
# last_delta_r_final: last tool-calling turn uses R_final - V(s_T) instead of V(s_{T+1})-V(s_T)
SEARCH_R1_PER_STEP_TIMEOUT_SECS=${SEARCH_R1_PER_STEP_TIMEOUT_SECS:-240}
SEARCH_R1_USE_TURN_REWARD=${SEARCH_R1_USE_TURN_REWARD:-false}
SEARCH_R1_TURN_ADV_CLIP_NEG_FOR_POSITIVE=${SEARCH_R1_TURN_ADV_CLIP_NEG_FOR_POSITIVE:-false}
SEARCH_R1_TURN_REWARD_ALPHA=${SEARCH_R1_TURN_REWARD_ALPHA:-0.2}
SEARCH_R1_TURN_REWARD_EPSILON=${SEARCH_R1_TURN_REWARD_EPSILON:-0.1}
SEARCH_R1_TURN_ADV_NORMALIZATION=${SEARCH_R1_TURN_ADV_NORMALIZATION:-none}
SEARCH_R1_TURN_ADV_POST_GROUP_NORM=${SEARCH_R1_TURN_ADV_POST_GROUP_NORM:-false}
SEARCH_R1_TURN_ADV_REMAINING_SPACE=${SEARCH_R1_TURN_ADV_REMAINING_SPACE:-true}
SEARCH_R1_TURN_ADV_REMAINING_SPACE_EPSILON=${SEARCH_R1_TURN_ADV_REMAINING_SPACE_EPSILON:-0.001}
# remaining-space formula: linear | log_ratio
SEARCH_R1_TURN_ADV_REMAINING_SPACE_MODE=${SEARCH_R1_TURN_ADV_REMAINING_SPACE_MODE:-log_ratio}
# Extra late-turn emphasis under remaining-space path.
SEARCH_R1_TURN_ADV_REMAINING_SPACE_LATE_TURN_BOOST=${SEARCH_R1_TURN_ADV_REMAINING_SPACE_LATE_TURN_BOOST:-0.0}
SEARCH_R1_TURN_ADV_CLIP=${SEARCH_R1_TURN_ADV_CLIP:-0.0}
SEARCH_R1_TURN_ADV_LAST_DELTA_R_FINAL=${SEARCH_R1_TURN_ADV_LAST_DELTA_R_FINAL:-false}
# k-step look-ahead: A_t = sum_{i=0}^{min(k-1,T-1-t)} beta^i * delta_V(t+i). k=1 → original.
SEARCH_R1_TURN_ADV_K=${SEARCH_R1_TURN_ADV_K:-3}
SEARCH_R1_TURN_ADV_BETA=${SEARCH_R1_TURN_ADV_BETA:-0.8}
SEARCH_R1_TURN_ADV_K_NORMALIZE=${SEARCH_R1_TURN_ADV_K_NORMALIZE:-true}
# terminal outcome fill: out-of-boundary steps use terminal_scale * A_g (GRPO advantage).
SEARCH_R1_TURN_ADV_K_TERMINAL_OUTCOME=${SEARCH_R1_TURN_ADV_K_TERMINAL_OUTCOME:-true}
SEARCH_R1_TURN_ADV_K_TERMINAL_SCALE=${SEARCH_R1_TURN_ADV_K_TERMINAL_SCALE:-2.0}
SEARCH_R1_TURN_ADV_MODE=${SEARCH_R1_TURN_ADV_MODE:-turn_advantages}
# answer-tail mode (turn_advantages only): none | group_norm | group_mean | raw
SEARCH_R1_TURN_ADV_ANSWER_TAIL_MODE=${SEARCH_R1_TURN_ADV_ANSWER_TAIL_MODE:-group_mean}
SEARCH_R1_TURN_ADV_ANSWER_TAIL_SCALE=${SEARCH_R1_TURN_ADV_ANSWER_TAIL_SCALE:-0.05}
SEARCH_R1_TURN_REWARD_GT_FIELD=${SEARCH_R1_TURN_REWARD_GT_FIELD:-ground_truth}

# ── Teacher sglang servers (GPU 0 and 1, for V(S_k) scoring) ─────────────────
TEACHER_IP="127.0.0.1"
TEACHER_PORT_0=13149
TEACHER_PORT_1=13150
# Keep routed experts enabled on teacher endpoints so debug/consistency checks
# can directly verify meta_info.routed_experts from /generate responses.
TEACHER_ENABLE_RETURN_ROUTED_EXPERTS=${TEACHER_ENABLE_RETURN_ROUTED_EXPERTS:-true}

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
	  echo "Starting teacher server $IDX (TP=1 on GPU $IDX, port $PORT)..."
	  TEACHER_EXTRA_ARGS=()
	  if [ "$TEACHER_ENABLE_RETURN_ROUTED_EXPERTS" = "true" ] || [ "$TEACHER_ENABLE_RETURN_ROUTED_EXPERTS" = "True" ]; then
	    TEACHER_EXTRA_ARGS+=(--enable-return-routed-experts)
	  fi
	  CUDA_VISIBLE_DEVICES=$IDX python3 -m sglang.launch_server \
	      --model-path /data/users/leitian/models/Qwen3-30B-A3B-Thinking-2507 \
	      --host 0.0.0.0 \
	      --port $PORT \
	      --tp 1 \
	      --chunked-prefill-size 4096 \
	      --mem-fraction-static 0.7 \
	      --max-running-requests 64 \
	      ${TEACHER_EXTRA_ARGS[@]} \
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

source "$SLIME_DIR/scripts/models/qwen3-30B-A3B-Thinking-2507.sh"
CKPT_ARGS=(
   --hf-checkpoint /data/users/leitian/models/Qwen3-30B-A3B-Thinking-2507
   --ref-load /data/users/leitian/models/Qwen3-30B-A3B-Thinking-2507_torch_dist
   --load $CKPT_DIR
   --save $CKPT_DIR
   --save-interval 50
)

ROLLOUT_ARGS=(
   --prompt-data $PROMPT_DATA
   --input-key prompt
   --label-key reward_model
   --reward-key reward
   --rollout-shuffle
   --num-rollout 1000
   --rollout-batch-size 36
   --n-samples-per-prompt 8
   --rollout-max-response-len 4096
   --rollout-max-context-len 32768
   --rollout-temperature 1.0
   --rollout-top-p 0.95
   --rollout-jsonl-dir "$ROLLOUT_JSONL_DIR"
   --global-batch-size 96
   --balance-data
)

EVAL_ARGS=(
   --eval-interval 25
   --skip-eval-before-train
   --n-samples-per-eval-prompt 1
   --custom-eval-rollout-log-function-path search_r1_rollout_log.log_eval_rollout
   --eval-prompt-data "$EVAL_DATASET_NAME" "$EVAL_DATA"
   --eval-input-key prompt
   --eval-label-key reward_model
   --eval-reward-key raw_reward
   --eval-max-response-len 8192
)

PERF_ARGS=(
   --tensor-model-parallel-size 1
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 2
   --expert-tensor-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 4096
   --log-probs-chunk-size 1024
)

# GSPO config — mirrors tests/test_qwen3_30B_A3B.py (Qwen MoE reference).
# Per-sequence importance ratio → eps-clip ~4e-4 (vs GRPO 0.2). Symmetric clip
# (no eps-clip-high → defaults to eps-clip).
GSPO_ARGS=(
   --advantage-estimator gspo
   #--use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef 0.00
   --eps-clip 1e-3
   # --calculate-per-token-loss
   --use-tis
   --custom-config-path examples/train_infer_mismatch_helper/mis.yaml
   --custom-tis-function-path examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.01
   --adam-beta1 0.9
   --adam-beta2 0.98
   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
)

WANDB_ARGS=(
   --use-wandb
   --wandb-project ${PROJECT_NAME}
   --wandb-group ${TASK_NAME}
   --wandb-key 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
)

# Colocated: 6 GPUs = 3 training actors (DP=3, TP=2) + 3 rollout engines (one per GPU pair)
# R3 requires real routed top-k data from rollout server.
# Force routed MoE runner backend instead of auto/bypassed topk path.
SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 2
   --sglang-ep-size 1
   --sglang-mem-fraction-static 0.35
   --sglang-max-running-requests 256
   # Force student rollout engines to return MoE routed experts.
   # --sglang-enable-return-routed-experts
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   #--accumulate-allreduce-grads-in-fp32
   --grad-reduce-in-bf16
   # --attention-softmax-in-fp32
   --attention-backend flash
   # R3 on student rollout engines (recommended for MoE + GSPO):
   # - `--use-rollout-routing-replay` makes slime request rollout routed experts and
   #   forces train-time forward to reuse the same expert routing → eliminates
   #   MoE-induced train/rollout logprob divergence (drops tis_abs significantly).
   # - `--sglang-enable-return-routed-experts` is forced in SGLANG_ARGS above.
   # - `--use-slime-router` is required for end-to-end routed_experts passthrough.
  #  --use-rollout-routing-replay
  #  --use-slime-router
)

CUSTOM_ARGS=(
   --custom-generate-function-path search_agent.generate
   --custom-rm-path search_agent.reward_func
   --custom-reward-post-process-path search_agent.post_process.post_process_rewards
   --custom-rollout-log-function-path search_r1_rollout_log.log_rollout
   --search-r1-outcome-reward-coef 1.0
   --search-r1-format-score 0.1
   --search-r1-zero-advantage-return-zero
   # --search-r1-use-hint
   # --search-r1-inject-source-docs
)

if [ "${SEARCH_R1_HOP_CHAIN_STEPS}" -gt 0 ] 2>/dev/null; then
  CUSTOM_ARGS+=(--search-r1-hop-chain-steps "${SEARCH_R1_HOP_CHAIN_STEPS}")
fi

if [ "$SEARCH_R1_USE_TURN_REWARD" = "true" ] || [ "$SEARCH_R1_USE_TURN_REWARD" = "True" ]; then
  if awk "BEGIN {exit !($SEARCH_R1_TURN_REWARD_ALPHA > 0.0)}"; then
    CUSTOM_ARGS+=(
      --rm-url http://$TEACHER_IP:$TEACHER_PORT_0/generate
      --search-r1-use-turn-reward
      --search-r1-turn-reward-alpha "${SEARCH_R1_TURN_REWARD_ALPHA}"
      --search-r1-turn-reward-epsilon "${SEARCH_R1_TURN_REWARD_EPSILON}"
      --search-r1-turn-adv-mode "${SEARCH_R1_TURN_ADV_MODE}"
      --search-r1-turn-adv-normalization "${SEARCH_R1_TURN_ADV_NORMALIZATION}"
      --search-r1-turn-adv-remaining-space-epsilon "${SEARCH_R1_TURN_ADV_REMAINING_SPACE_EPSILON}"
      --search-r1-turn-adv-remaining-space-mode "${SEARCH_R1_TURN_ADV_REMAINING_SPACE_MODE}"
      --search-r1-turn-adv-remaining-space-late-turn-boost "${SEARCH_R1_TURN_ADV_REMAINING_SPACE_LATE_TURN_BOOST}"
      --search-r1-turn-adv-clip "${SEARCH_R1_TURN_ADV_CLIP}"
      --search-r1-turn-adv-k "${SEARCH_R1_TURN_ADV_K}"
      --search-r1-turn-adv-beta "${SEARCH_R1_TURN_ADV_BETA}"
      --search-r1-turn-adv-k-terminal-scale "${SEARCH_R1_TURN_ADV_K_TERMINAL_SCALE}"
      --search-r1-turn-adv-answer-tail-mode "${SEARCH_R1_TURN_ADV_ANSWER_TAIL_MODE}"
      --search-r1-turn-adv-answer-tail-scale "${SEARCH_R1_TURN_ADV_ANSWER_TAIL_SCALE}"
      --search-r1-turn-reward-gt-field "${SEARCH_R1_TURN_REWARD_GT_FIELD}"
    )
    if [ "${SEARCH_R1_TURN_ADV_REMAINING_SPACE}" = "true" ] || [ "${SEARCH_R1_TURN_ADV_REMAINING_SPACE}" = "True" ]; then
      CUSTOM_ARGS+=( --search-r1-turn-adv-remaining-space )
    fi
    if [ "${SEARCH_R1_TURN_ADV_LAST_DELTA_R_FINAL}" = "true" ] || [ "${SEARCH_R1_TURN_ADV_LAST_DELTA_R_FINAL}" = "True" ]; then
      CUSTOM_ARGS+=( --search-r1-turn-adv-last-delta-r-final )
    fi
    if [ "${SEARCH_R1_TURN_ADV_K_TERMINAL_OUTCOME}" = "true" ] || [ "${SEARCH_R1_TURN_ADV_K_TERMINAL_OUTCOME}" = "True" ]; then
      CUSTOM_ARGS+=( --search-r1-turn-adv-k-terminal-outcome )
    fi
    if [ "${SEARCH_R1_TURN_ADV_K_NORMALIZE}" = "true" ] || [ "${SEARCH_R1_TURN_ADV_K_NORMALIZE}" = "True" ]; then
      CUSTOM_ARGS+=( --search-r1-turn-adv-k-normalize )
    fi
    if [ "${SEARCH_R1_TURN_ADV_POST_GROUP_NORM}" = "true" ] || [ "${SEARCH_R1_TURN_ADV_POST_GROUP_NORM}" = "True" ]; then
      CUSTOM_ARGS+=( --search-r1-turn-adv-post-group-norm )
    fi
    if [ "$SEARCH_R1_TURN_ADV_CLIP_NEG_FOR_POSITIVE" = "true" ] || [ "$SEARCH_R1_TURN_ADV_CLIP_NEG_FOR_POSITIVE" = "True" ]; then
      CUSTOM_ARGS+=( --search-r1-turn-adv-clip-neg-for-positive )
    fi
  else
    echo "WARN: SEARCH_R1_USE_TURN_REWARD=true but SEARCH_R1_TURN_REWARD_ALPHA=${SEARCH_R1_TURN_REWARD_ALPHA} <= 0; disabling turn reward."
  fi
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
   ${GSPO_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]} \
   ${CUSTOM_ARGS[@]} \
   --search-r1-max-turns 80 \
   --search-r1-per-step-timeout-secs "${SEARCH_R1_PER_STEP_TIMEOUT_SECS}"
