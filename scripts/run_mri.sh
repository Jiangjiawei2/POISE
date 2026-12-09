#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

source scripts/common_env.sh

MRI_DATA_ROOT="${MRI_DATA_ROOT:-./data/m4raw}"
START_INDEX="${START_INDEX:-0}"
MRI_ACCELERATION="${MRI_ACCELERATION:-8}"

python sample_condition_mri.py \
  --algo POISE_MRI \
  --gpu "${GPU_ID}" \
  --model_path "${MODEL_PATH}" \
  --data_root "${MRI_DATA_ROOT}" \
  --start_index "${START_INDEX}" \
  --acceleration "${MRI_ACCELERATION}" \
  --num_images "${NUM_IMAGES}" \
  --save_dir "${OUTPUT_ROOT}/mri/${MRI_ACCELERATION}x" \
  --timestep 10 \
  --iter_step 3 \
  --iter 800 \
  --lr 0.005 \
  --noise_type gaussian \
  --noise_scale 0.0 \
  --seed "${SEED}"
