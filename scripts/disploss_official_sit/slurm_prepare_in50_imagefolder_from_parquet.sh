#!/bin/bash
#SBATCH --job-name=prep_in50_ofc
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
PARQUET_DIR="${PARQUET_DIR:-/path/to/home/datasets/imagenet/data}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/data/imagenet50_real_official}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "[path] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[path] PARQUET_DIR=${PARQUET_DIR}"
echo "[path] OUT_DIR=${OUT_DIR}"

python -u scripts/prepare_imagenet50_from_parquet.py \
  --parquet_dir "${PARQUET_DIR}" \
  --output_dir "${OUT_DIR}" \
  --num_classes 50 \
  --seed 42 \
  --force
