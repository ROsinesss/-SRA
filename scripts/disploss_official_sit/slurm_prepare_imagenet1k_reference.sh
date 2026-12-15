#!/bin/bash
#SBATCH --job-name=prep_in1k_ref
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=48:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
PARQUET_DIR="${PARQUET_DIR:-/path/to/home/datasets/imagenet/data}"
REF_DIR="${REF_DIR:-${PROJECT_ROOT}/data/imagenet1k_ref_256}"
MAX_IMAGES="${MAX_IMAGES:-0}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "[path] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[path] PARQUET_DIR=${PARQUET_DIR}"
echo "[path] REF_DIR=${REF_DIR}"
echo "[path] MAX_IMAGES=${MAX_IMAGES}"

python -u scripts/disploss_official_sit/prepare_imagenet1k_reference.py \
  --parquet_dir "${PARQUET_DIR}" \
  --output_dir "${REF_DIR}" \
  --max_images "${MAX_IMAGES}" \
  --size 256

EXPECT_MIN=1000000
if [ "${MAX_IMAGES}" != "0" ]; then
  EXPECT_MIN="${MAX_IMAGES}"
fi

python -u scripts/disploss_official_sit/check_reference_cache.py \
  --ref_dir "${REF_DIR}" \
  --expect_min "${EXPECT_MIN}"
