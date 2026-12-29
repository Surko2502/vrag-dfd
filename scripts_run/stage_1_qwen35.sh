#!/usr/bin/env bash
# Stage 1 (Qwen3.5-2B): short-QA visual alignment, same recipe as Stage1 v2 (3B)
# except base model. Uses isolated ms-swift 4.6.2 venv (Qwen3.5 support).
# Usage: bash scripts_run/stage_1_qwen35.sh [extra swift args...]
set -euo pipefail

DATA=${DATA:-/root/autodl-tmp/VRAG-DFD-train}
MODEL=${MODEL:-/root/autodl-tmp/models/Qwen3.5-2B}
OUT=${OUT:-/root/autodl-tmp/output}
VENV=${VENV:-/root/swift462_venv}
DATASET=${DATASET:-datasets/stage1_train_cap8_bal.jsonl}
BS=${BS:-1}
GA=${GA:-8}
EPOCHS=${EPOCHS:-3}
LR=${LR:-5e-5}
MAX_LEN=${MAX_LEN:-2048}
MAX_PIXELS=${MAX_PIXELS:-1003520}
MAX_STEPS=${MAX_STEPS:-0}
SAVE_STEPS=${SAVE_STEPS:-3174}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-1}
SYSTEM_PROMPT=${SYSTEM_PROMPT:-/root/autodl-tmp/r5_work/scripts_run/prompts_stage1.txt}
OUT_NAME=${OUT_NAME:-stage_1_qwen35_output}
SAVE_ONLY_MODEL=${SAVE_ONLY_MODEL:-true}
WORKERS=${WORKERS:-2}

cd "$DATA"
ARGS=()
if [[ "$MAX_STEPS" != "0" ]]; then ARGS+=(--max_steps "$MAX_STEPS"); fi
if [[ -n "$MAX_PIXELS" ]]; then ARGS+=(--max_pixels "$MAX_PIXELS"); fi

"$VENV/bin/swift" sft \
  --model "$MODEL" \
  --model_type qwen3_5 \
  --template qwen3_5 \
  --tuner_type lora \
  --lora_rank 128 \
  --lora_alpha 256 \
  --target_modules all-linear \
  --dataset "$DATASET" \
  --torch_dtype bfloat16 \
  --num_train_epochs "$EPOCHS" \
  --per_device_train_batch_size "$BS" \
  --gradient_accumulation_steps "$GA" \
  --learning_rate "$LR" \
  --weight_decay 0.01 \
  --warmup_ratio 0.05 \
  --freeze_vit false \
  --freeze_aligner false \
  --gradient_checkpointing true \
  --max_length "$MAX_LEN" \
  --eval_strategy no \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit "$SAVE_TOTAL_LIMIT" \
  --save_only_model "$SAVE_ONLY_MODEL" \
  --logging_steps 10 \
  --output_dir "$OUT/$OUT_NAME" \
  --logging_dir "$OUT/${OUT_NAME}_log" \
  --system "$SYSTEM_PROMPT" \
  --enable_thinking false \
  --add_non_thinking_prefix true \
  --dataloader_num_workers "$WORKERS" \
  "${ARGS[@]}" "$@"
