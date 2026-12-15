#!/bin/bash
#SBATCH --job-name=pl365_robust_mini
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=04:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
cd "${PROJECT_ROOT}"

run_core() {
  local samples_per_class="$1"
  local subspace_k="$2"
  local out_dir="$3"

  echo "[step3] core robustness samples_per_class=${samples_per_class} subspace_k=${subspace_k}"
  export PROJECT_ROOT
  export SAMPLES_PER_CLASS="${samples_per_class}"
  export SUBSPACE_K="${subspace_k}"
  export SELECT_SEED="42"
  export NOISE_SEED="1234"
  export OUT_DIR="${PROJECT_ROOT}/results/${out_dir}"
  export LAYERS="2,5,11"

  bash scripts/places365_official_sit/slurm_analyze_places365_core_geometry.sh
}

run_core 8 10 places365_core_geometry_spc8_k10
run_core 16 30 places365_core_geometry_spc16_k30
run_core 32 50 places365_core_geometry_spc32_k50

echo "[done] STEP3 core robustness minigrid complete"
