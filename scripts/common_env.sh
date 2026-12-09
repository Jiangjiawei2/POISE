#!/usr/bin/env bash

# Frozen POISE/ALES configuration reported in the paper.
export POISE_USE_ALES="${POISE_USE_ALES:-1}"
export POISE_ALES_WINDOW="${POISE_ALES_WINDOW:-10}"
export POISE_ALES_VAR_THRESHOLD="${POISE_ALES_VAR_THRESHOLD:-1e-3}"
export POISE_ALES_ALPHA="${POISE_ALES_ALPHA:-1e-3}"
export POISE_ALES_PATIENCE="${POISE_ALES_PATIENCE:-20}"
export POISE_ALES_MIN_EPOCHS="${POISE_ALES_MIN_EPOCHS:-30}"
export POISE_USE_EXTRAPOLATION="${POISE_USE_EXTRAPOLATION:-1}"
export POISE_WARM_START="${POISE_WARM_START:-1}"
export POISE_SAVE_PSNR_LOG="${POISE_SAVE_PSNR_LOG:-1}"

GPU_ID="${GPU_ID:-0}"
MODEL_PATH="${MODEL_PATH:-./models/diffusion_prior_256.pt}"
DATA_ROOT="${DATA_ROOT:-./data/celeba}"
DATASET_NAME="${DATASET_NAME:-celeba}"
NUM_IMAGES="${NUM_IMAGES:-1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs}"
SEED="${SEED:-42}"

COMMON_ARGS=(
  --algo POISE
  --gpu "${GPU_ID}"
  --model_path "${MODEL_PATH}"
  --data_root "${DATA_ROOT}"
  --dataset_name "${DATASET_NAME}"
  --num_images "${NUM_IMAGES}"
  --save_dir "${OUTPUT_ROOT}"
  --timestep 10
  --iter_step 3
  --iter 800
  --lr 0.005
  --seed "${SEED}"
)
