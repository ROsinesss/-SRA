#!/bin/bash
#SBATCH --job-name=in50_sitB2_50
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=72:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
CONFIG="/path/to/mcr2diff_project/configs/in50_latent_sitB2_baseline_50.yaml"
OUTPUT_DIR="/path/to/mcr2diff_project/results/in50_latent_sitB2_baseline_50"
LATENT_DIR="/path/to/mcr2diff_project/data/imagenet_latents_50"
VAE_PATH="/path/to/mcr2diff_project/pretrained/sd-vae-ft-ema"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

mkdir -p "${OUTPUT_DIR}" "/path/to/mcr2diff_project/results/logs"

echo "[path] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[path] CONFIG=${CONFIG}"
echo "[path] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[path] LATENT_DIR=${LATENT_DIR}"
echo "[path] VAE_PATH=${VAE_PATH}"

test -f "${LATENT_DIR}/latents.npy"
test -f "${LATENT_DIR}/labels.npy"
test -f "${CONFIG}"

python -u train.py \
  --config "${CONFIG}" \
  --output_dir "${OUTPUT_DIR}" \
  --no_wandb
