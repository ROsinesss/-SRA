#!/bin/bash
#SBATCH --job-name=prep_in1k_lat
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=72:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
PARQUET_DIR="${PARQUET_DIR:-/path/to/home/datasets/imagenet/data}"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/imagenet1k_train_latents_official_hflip}"
VAE="${VAE:-${PROJECT_ROOT}/pretrained/sd-vae-ft-ema}"
SPLIT="${SPLIT:-train}"
MAX_IMAGES="${MAX_IMAGES:-0}"
BATCH_SIZE="${BATCH_SIZE:-32}"
PARQUET_BATCH_SIZE="${PARQUET_BATCH_SIZE:-512}"
VAE_DTYPE="${VAE_DTYPE:-fp16}"
VAE_SAMPLE_MODE="${VAE_SAMPLE_MODE:-sample}"
INCLUDE_HFLIP="${INCLUDE_HFLIP:-1}"
FORCE="${FORCE:-0}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "[path] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[path] PARQUET_DIR=${PARQUET_DIR}"
echo "[path] LATENT_DIR=${LATENT_DIR}"
echo "[path] VAE=${VAE}"
echo "[prep] SPLIT=${SPLIT}"
echo "[prep] MAX_IMAGES=${MAX_IMAGES}"
echo "[prep] BATCH_SIZE=${BATCH_SIZE}"
echo "[prep] PARQUET_BATCH_SIZE=${PARQUET_BATCH_SIZE}"
echo "[prep] VAE_DTYPE=${VAE_DTYPE}"
echo "[prep] VAE_SAMPLE_MODE=${VAE_SAMPLE_MODE}"
echo "[prep] INCLUDE_HFLIP=${INCLUDE_HFLIP}"
echo "[prep] FORCE=${FORCE}"

ARGS=(
  --parquet_dir "${PARQUET_DIR}"
  --output_dir "${LATENT_DIR}"
  --split "${SPLIT}"
  --vae "${VAE}"
  --max_images "${MAX_IMAGES}"
  --batch_size "${BATCH_SIZE}"
  --parquet_batch_size "${PARQUET_BATCH_SIZE}"
  --vae_dtype "${VAE_DTYPE}"
  --vae_sample_mode "${VAE_SAMPLE_MODE}"
)

if [ "${INCLUDE_HFLIP}" = "1" ]; then
  ARGS+=(--include_hflip)
fi

if [ "${FORCE}" = "1" ]; then
  ARGS+=(--force)
fi

python -u scripts/disploss_official_sit/prepare_imagenet1k_official_latents.py "${ARGS[@]}"
