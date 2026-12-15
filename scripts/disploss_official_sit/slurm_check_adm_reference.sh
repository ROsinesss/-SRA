#!/bin/bash
#SBATCH --job-name=check_adm_ref
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
ADM_REF_NPZ="${ADM_REF_NPZ:-${PROJECT_ROOT}/data/adm/VIRTUAL_imagenet256_labeled.npz}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "[path] ADM_REF_NPZ=${ADM_REF_NPZ}"

python -u scripts/disploss_official_sit/check_adm_reference_batch.py \
  --npz "${ADM_REF_NPZ}" \
  --expect_reference
