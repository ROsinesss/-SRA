#!/bin/bash
#SBATCH --job-name=mcr2_in50_train
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=72:00:00

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
CONFIG="${CONFIG:-/path/to/mcr2diff_project/configs/in50_latent_sitB2_baseline_100.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-/path/to/mcr2diff_project/results/in50_latent_sitB2_baseline_100}"
REF_DIR="${REF_DIR:-/path/to/mcr2diff_project/data/imagenet50_real}"
EVAL_ROOT="${EVAL_ROOT:-/path/to/mcr2diff_project/results/eval_in50_latent}"
TAG="${TAG:-$(basename "${OUTPUT_DIR}")}"
NUM_EVAL_SAMPLES="${NUM_EVAL_SAMPLES:-10000}"
VAE_PATH="${VAE_PATH:-/path/to/mcr2diff_project/pretrained/sd-vae-ft-ema}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

mkdir -p "${OUTPUT_DIR}" /path/to/mcr2diff_project/results/logs

echo "[path] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[path] CONFIG=${CONFIG}"
echo "[path] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[path] LATENTS=/path/to/mcr2diff_project/data/imagenet_latents_50"
echo "[path] VAE=${VAE_PATH}"
echo "[path] REF_DIR=${REF_DIR}"
echo "[path] EVAL_ROOT=${EVAL_ROOT}"
echo "[path] TAG=${TAG}"

python -u scripts/preflight_bnu_runtime.py --vae_model "${VAE_PATH}"

python -u train.py \
  --config "${CONFIG}" \
  --output_dir "${OUTPUT_DIR}" \
  --no_wandb

python -u eval_in50_latent.py \
  --config "${CONFIG}" \
  --ckpt "${OUTPUT_DIR}/checkpoint_final.pt" \
  --ref_dir "${REF_DIR}" \
  --num_samples "${NUM_EVAL_SAMPLES}" \
  --batch_size 128 \
  --vae_batch_size 8 \
  --tag "${TAG}" \
  --out_root "${EVAL_ROOT}"
