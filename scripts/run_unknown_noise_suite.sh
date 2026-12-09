#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

source scripts/common_env.sh

TASK_CONFIGS=(
  configs/super_resolution_config.yaml
  configs/nonlinear_deblur_config.yaml
)
NOISE_SETTINGS=(
  "gaussian 0.08"
  "gaussian 0.12"
  "impulse 0.03"
  "impulse 0.06"
  "speckle 0.15"
  "speckle 0.20"
)

for task_config in "${TASK_CONFIGS[@]}"; do
  for noise_setting in "${NOISE_SETTINGS[@]}"; do
    read -r noise_type noise_scale <<< "${noise_setting}"
    python ffhq_sample_condition.py \
      "${COMMON_ARGS[@]}" \
      --task_config "${task_config}" \
      --noise_type "${noise_type}" \
      --noise_scale "${noise_scale}"
  done
done
