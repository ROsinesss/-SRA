#!/bin/bash
#SBATCH --job-name=pl365_check
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=02:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
PARQUET_DIR="${PARQUET_DIR:-${PROJECT_ROOT}/data/places365/PLACES365}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python -u scripts/places365_official_sit/check_places365_parquet.py \
  --parquet_dir "${PARQUET_DIR}" \
  --split train \
  --expected_shards 39 \
  --expected_classes 365
