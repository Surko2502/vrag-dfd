#!/usr/bin/env bash
# Stage 2 (Qwen3.5-2B): forensic F-CoT SFT on RAG reports.
# Starts from a Stage1 LoRA adapter; freezes ViT; LoRA Aligner+LLM.
set -euo pipefail
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/dev/shm/hf_cache}

DATA=${DATA:-/root/autodl-tmp/VRAG-DFD-train}
MODEL=${MODEL:-/root/autodl-tmp/models/Qwen3.5-2B}
VENV=${VENV:-/root/swift462_venv}
OUT=${OUT:-/dev/shm/stage2_qwen35_out}
OUT_NAME=${OUT_NAME:-stage2_qwen35_cliplora_pilot}
DATASET=${DATASET:-/dev/shm/datasets/rag_finetune_data_cap8_clip_lora_bal.jsonl}
ADAPTER=${ADAPTER:-/dev/shm/stage1_full_out/stage1_qwen35_full85k_aug_bal_crop_cont/v0-20261226-174618/checkpoint-4230}
SYSTEM_PROMPT=${SYSTEM_PROMPT:-/root/autodl-tmp/r5_work/scripts_run/prompts.txt}
BS=${BS:-1}
GA=${GA:-2}
EPOCHS=${EPOCHS:-2}
LR=${LR:-3e-5}
MAX_LEN=${MAX_LEN:-4096}
MAX_PIXELS=${MAX_PIXELS:-1003520}
MAX_STEPS=${MAX_STEPS:-0}
SAVE_STEPS=${SAVE_STEPS:-1279}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-2}
SAVE_ONLY_MODEL=${SAVE_ONLY_MODEL:-true}
WORKERS=${WORKERS:-4}

cd "$DATA"
ARGS=()
if [[ "$MAX_STEPS" != "0" ]]; then ARGS+=(--max_steps "$MAX_STEPS"); fi
if [[ -n "$MAX_PIXELS" ]]; then ARGS+=(--max_pixels "$MAX_PIXELS"); fi
if [[ -n "$ADAPTER" ]]; then ARGS+=(--adapters "$ADAPTER"); fi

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
  --freeze_vit true \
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
