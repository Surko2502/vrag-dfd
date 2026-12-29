#!/usr/bin/env bash
# Stage 3 RFT SFT on Qwen3.5-2B: init from Stage2 ext5 adapter, 1 epoch mixed RFT+anchors+replay.
set -euo pipefail
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/dev/shm/hf_cache_s3rft}
export TMPDIR=${TMPDIR:-/dev/shm/tmp}
mkdir -p "$HF_DATASETS_CACHE" "$TMPDIR"
DATA=${DATA:-/root/autodl-tmp/VRAG-DFD-train}
MODEL=${MODEL:-/root/autodl-tmp/models/Qwen3.5-2B}
VENV=${VENV:-/root/autodl-tmp/venv35}
OUT=${OUT:-/dev/shm/stage3_rft_out}
OUT_NAME=${OUT_NAME:-stage3_rft_qwen35_ext_fcot}
DATASET=${DATASET:-/dev/shm/stage3/stage3_rft_sft.jsonl}
ADAPTER=${ADAPTER:-/dev/shm/stage2_ext5_out/stage2_qwen35_ext_fcot_5ep/v0-20261229-113456/checkpoint-5000}
BS=${BS:-1}
GA=${GA:-2}
EPOCHS=${EPOCHS:-1}
LR=${LR:-1e-5}
MAX_LEN=${MAX_LEN:-4608}
MAX_PIXELS=${MAX_PIXELS:-1003520}
SAVE_STEPS=${SAVE_STEPS:-1000}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-6}
SAVE_ONLY_MODEL=${SAVE_ONLY_MODEL:-true}
WORKERS=${WORKERS:-4}

cd "$DATA"
ARGS=()
if [[ -n "$ADAPTER" ]]; then ARGS+=(--adapters "$ADAPTER"); fi

exec "$VENV/bin/swift" sft \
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
  --max_pixels "$MAX_PIXELS" \
  --eval_strategy no \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit "$SAVE_TOTAL_LIMIT" \
  --save_only_model "$SAVE_ONLY_MODEL" \
  --logging_steps 10 \
  --output_dir "$OUT/$OUT_NAME" \
  --logging_dir "$OUT/${OUT_NAME}_log" \
  --enable_thinking false \
  --add_non_thinking_prefix true \
  --dataloader_num_workers "$WORKERS" \
  "${ARGS[@]}" "$@"
