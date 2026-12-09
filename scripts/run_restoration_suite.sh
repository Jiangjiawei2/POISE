#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

source scripts/common_env.sh

TASK_CONFIGS=(
  configs/super_resolution_config.yaml
  configs/super_resolution_8x_config.yaml
  configs/gaussian_deblur_config.yaml
  configs/motion_deblur_config.yaml
  configs/inpainting_config.yaml
  configs/denoising_config.yaml
  configs/phase_retrieval_config.yaml
)

for task_config in "${TASK_CONFIGS[@]}"; do
  python ffhq_sample_condition.py \
    "${COMMON_ARGS[@]}" \
    --task_config "${task_config}" \
    --save_dir "${OUTPUT_ROOT}/$(basename "${task_config}" _config.yaml)" \
    --noise_type gaussian \
    --noise_scale 0.01
done

# Nonlinear deblurring additionally requires models/nonlinear_blur_prior.pth.
python ffhq_sample_condition.py \
  "${COMMON_ARGS[@]}" \
  --task_config configs/nonlinear_deblur_config.yaml \
  --noise_type gaussian \
  --noise_scale 0.01

# Blind image deblurring with jointly optimized kernel and tilt map.
python ffhq_sample_condition.py \
  "${COMMON_ARGS[@]}" \
  --task_config configs/turbulence_config.yaml \
  --method vanilla \
  --scale 1.0 \
  --noise_type gaussian \
  --noise_scale 0.01
