#!/bin/bash
#SBATCH --job-name=pl365_lat_smoke
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=08:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
PLACES_ROOT="${PLACES_ROOT:-${PROJECT_ROOT}/data/places365}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip_smoke}"
VAE="${VAE:-${PROJECT_ROOT}/pretrained/sd-vae-ft-ema}"
MAX_IMAGES="${MAX_IMAGES:-10000}"
BATCH_SIZE="${BATCH_SIZE:-32}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python -u scripts/places365_official_sit/prepare_places365_official_latents.py \
  --places_root "${PLACES_ROOT}" \
  --output_dir "${OUT_DIR}" \
  --split train-standard \
  --vae "${VAE}" \
  --batch_size "${BATCH_SIZE}" \
  --max_images "${MAX_IMAGES}" \
  --include_hflip \
  --vae_dtype fp16 \
  --vae_sample_mode sample \
  --force
