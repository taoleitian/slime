#!/bin/bash

# On-Policy Distillation: Qwen3-8B student + Qwen3-32B teacher
# Adapted for a 4x A6000 (46GB) GPU setup:
#   GPU 0,1  ->  Teacher sglang server (Qwen3-32B, TP=2)
#   GPU 2,3  ->  Student training + rollout colocated (Qwen3-8B, TP=2)
#
# Run prepare-4gpu.sh first to download models and convert to torch_dist.
#
# Usage: bash examples/on_policy_distillation/run-qwen3-8B-opd-4gpu.sh

set -ex
# Load persistent env vars (e.g. WANDB_API_KEY)
source ~/.bashrc 2>/dev/null || true
ray stop --force
sleep 2
# Kill any lingering ray processes
pkill -f "ray::" || true
pkill -f "raylet" || true
# Clean up ray's temp files (session data)
rm -rf /tmp/ray*
MODEL_DIR=/data/models
DATA_DIR=/data
MEGATRON_LM=/home/v-leitiantao/code/Megatron-LM
SLIME_DIR=/home/v-leitiantao/code/slime

# Fix flashinfer JIT: conda puts libcuda.so in lib/stubs/ but linker looks in lib64/stubs/
export LIBRARY_PATH=/home/v-leitiantao/miniconda3/envs/slime/lib/stubs:${LIBRARY_PATH:-}

# ── Teacher sglang server (Qwen3-32B on GPU 0,1) ─────────────────────────────
TEACHER_IP="127.0.0.1"
TEACHER_PORT=13141
LOG_FILE="/tmp/sglang_teacher_$(head /dev/urandom | tr -dc A-Za-z0-9 | head -c 6).log"

CUDA_VISIBLE_DEVICES=0,1 python3 -m sglang.launch_server \
    --model-path $MODEL_DIR/Qwen3-32B \
    --host 0.0.0.0 \
    --port $TEACHER_PORT \
    --tp 2 \
    --chunked-prefill-size 4096 \
    --mem-fraction-static 0.75 \
    > "$LOG_FILE" 2>&1 &

echo "Starting teacher model server (Qwen3-32B, TP=2 on GPU 0,1)..."

until curl -sf http://$TEACHER_IP:$TEACHER_PORT/health_generate > /dev/null; do
    echo "Waiting for teacher model server..."
    tail -n 10 "$LOG_FILE"
    sleep 5
done

curl http://$TEACHER_IP:$TEACHER_PORT/get_model_info
echo "Teacher server is up at $TEACHER_IP:$TEACHER_PORT."
sleep 10

# ── Student training environment ─────────────────────────────────────────────
# Restrict Ray and training to GPU 2,3 only
export CUDA_VISIBLE_DEVICES=2,3

export PYTHONBUFFERED=16

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

source "$SLIME_DIR/scripts/models/qwen3-8B.sh"

CKPT_ARGS=(
   --hf-checkpoint $MODEL_DIR/Qwen3-8B
   --ref-load $MODEL_DIR/Qwen3-8B_torch_dist
   --load $MODEL_DIR/Qwen3-8B_slime/
   --save $MODEL_DIR/Qwen3-8B_slime/
   --save-interval 20
)

ROLLOUT_ARGS=(
   --prompt-data $DATA_DIR/dapo-math-17k/dapo-math-17k.jsonl
   --input-key prompt
   --apply-chat-template
   --rollout-shuffle
   --num-rollout 300
   --rollout-batch-size 16
   --n-samples-per-prompt 4
   --rollout-max-response-len 16384
   --rollout-temperature 1

   --global-batch-size 64
   --balance-data
)

RM_ARGS=(
   --custom-rm-path examples.on_policy_distillation.on_policy_distillation.reward_func
   --custom-reward-post-process-path examples.on_policy_distillation.on_policy_distillation.post_process_rewards
   --rm-url http://$TEACHER_IP:$TEACHER_PORT/generate
)

# Optional OPD teacher hinting: expose ground truth to teacher prompt only.
# Set OPD_TEACHER_USE_REF_GT=true and adjust OPD_TEACHER_REF_GT_FIELD if needed.
OPD_TEACHER_USE_REF_GT=${OPD_TEACHER_USE_REF_GT:-false}
OPD_TEACHER_REF_GT_FIELD=${OPD_TEACHER_REF_GT_FIELD:-ground_truth}
if [ "$OPD_TEACHER_USE_REF_GT" = "true" ]; then
  RM_ARGS+=(
    --opd-teacher-use-reference-ground-truth
    --opd-teacher-reference-gt-field "$OPD_TEACHER_REF_GT_FIELD"
  )
fi

EVAL_ARGS=(
   # --eval-interval 20
   # --eval-prompt-data aime ${DATA_DIR}/aime-2024/aime-2024.jsonl
   # --n-samples-per-eval-prompt 16
   # --eval-max-response-len 16384
   # --eval-top-p 1
)

PERF_ARGS=(
   --tensor-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --use-dynamic-batch-size
   --max-tokens-per-gpu 8192
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-opd
   --opd-type sglang
   --opd-kl-coef 1.0
   --use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)

WANDB_ARGS=(
   --use-wandb
   --wandb-project slime-dev
   --wandb-group qwen3-8B-opd-32B-teacher
   --wandb-key ${WANDB_API_KEY}
)

# Colocated: rollout and training share GPU 2,3
SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 1
   --sglang-mem-fraction-static 0.8
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

# ── Launch Ray cluster on GPU 2,3 ─────────────────────────────────────────────
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head \
    --node-ip-address ${MASTER_ADDR} \
    --num-gpus 2 \
    --disable-usage-stats \
    --dashboard-host=0.0.0.0 \
    --dashboard-port=8265

cd $SLIME_DIR

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"$MEGATRON_LM\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"WANDB_API_KEY\": \"${WANDB_API_KEY}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 2 \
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
   ${RM_ARGS[@]}


#### cleanup after training
pkill -9 sglang
sleep 3
ray stop --force
pkill -9 ray
pkill -9 python
sleep 3
pkill -9 ray
pkill -9 python
