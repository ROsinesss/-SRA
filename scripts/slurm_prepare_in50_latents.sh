#!/bin/bash
#SBATCH --job-name=mcr2_in50_prep
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
IMAGENET_DIR="${IMAGENET_DIR:-/path/to/home/datasets/imagenet/data}"
VAE_PATH="${VAE_PATH:-/path/to/mcr2diff_project/pretrained/sd-vae-ft-ema}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

mkdir -p data logs

python -u scripts/preflight_bnu_runtime.py --vae_model "${VAE_PATH}"

if [[ ! -f data/imagenet50_real/class_mapping.json ]]; then
  rm -rf data/imagenet50_real
  if compgen -G "${IMAGENET_DIR}/*.parquet" > /dev/null; then
    python -u scripts/prepare_imagenet50_from_parquet.py \
      --parquet_dir "${IMAGENET_DIR}" \
      --output_dir data/imagenet50_real \
      --seed 42 \
      --num_classes 50
  else
    python -u scripts/prepare_imagenet50_from_folder.py \
      --imagenet_dir "${IMAGENET_DIR}" \
      --output_dir data/imagenet50_real \
      --mode symlink \
      --seed 42 \
      --num_classes 50
  fi
else
  echo "[skip] data/imagenet50_real already exists"
fi

if [[ ! -f data/imagenet_latents_50/latents.npy ]]; then
  python -u scripts/encode_imagenet.py \
    --imagenet_dir data/imagenet50_real \
    --output_dir data/imagenet_latents_50 \
    --vae_model "${VAE_PATH}" \
    --batch_size 64 \
    --num_workers 4 \
    --use_fp16
else
  echo "[skip] data/imagenet_latents_50/latents.npy already exists"
fi
