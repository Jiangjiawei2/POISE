#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

source scripts/common_env.sh

python ffhq_sample_condition.py \
  "${COMMON_ARGS[@]}" \
  --task_config configs/super_resolution_config.yaml \
  --noise_type gaussian \
  --noise_scale 0.01
