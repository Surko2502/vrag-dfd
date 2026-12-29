#!/usr/bin/env bash
# Stage1 Qwen3.5-2B retrain on full 85k + Albumentations (HFlip/ImageCompression/HSV).
# Augmented JPEGs live in /dev/shm/aug_imgs (built by build_aug_dataset.py).
set -euo pipefail
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/dev/shm/hf_cache}
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export DATA=${DATA:-/root/autodl-tmp/VRAG-DFD-train}
export DATASET=${DATASET:-/dev/shm/datasets/stage1_train_full85k_aug.jsonl}
export OUT=${OUT:-/dev/shm/stage1_full_out}
export OUT_NAME=${OUT_NAME:-stage1_qwen35_full85k_aug}
export MODEL=${MODEL:-/root/autodl-tmp/models/Qwen3.5-2B}
export VENV=${VENV:-/root/swift462_venv}
export EPOCHS=${EPOCHS:-1}
export BS=${BS:-1}
export GA=${GA:-8}
export LR=${LR:-5e-5}
export MAX_LEN=${MAX_LEN:-2048}
export MAX_PIXELS=${MAX_PIXELS:-1003520}
export SAVE_STEPS=${SAVE_STEPS:-2660}
export SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-2}
export SAVE_ONLY_MODEL=${SAVE_ONLY_MODEL:-true}
export WORKERS=${WORKERS:-8}
export SYSTEM_PROMPT=${SYSTEM_PROMPT:-/root/autodl-tmp/r5_work/scripts_run/prompts_stage1.txt}
exec bash "$SCRIPT_DIR/stage_1_qwen35.sh" "$@"
