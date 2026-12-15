#!/bin/bash
#SBATCH --job-name=eval_sitB2_50
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
CONFIG="/path/to/mcr2diff_project/configs/in50_latent_sitB2_baseline_50.yaml"
CKPT="/path/to/mcr2diff_project/results/in50_latent_sitB2_baseline_50/checkpoint_final.pt"
REF_DIR="/path/to/mcr2diff_project/data/imagenet50_real"
EVAL_ROOT="/path/to/mcr2diff_project/results/eval_in50_latent"
TAG="in50_latent_sitB2_baseline_50"
VAE_PATH="/path/to/mcr2diff_project/pretrained/sd-vae-ft-ema"
NUM_EVAL_SAMPLES="${NUM_EVAL_SAMPLES:-10000}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "[path] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[path] CONFIG=${CONFIG}"
echo "[path] CKPT=${CKPT}"
echo "[path] REF_DIR=${REF_DIR}"
echo "[path] EVAL_ROOT=${EVAL_ROOT}"
echo "[path] TAG=${TAG}"
echo "[path] VAE_PATH=${VAE_PATH}"
echo "[path] NUM_EVAL_SAMPLES=${NUM_EVAL_SAMPLES}"

test -f "${CONFIG}"
test -f "${CKPT}"
test -d "${REF_DIR}"
test -d "${VAE_PATH}"

python -u scripts/preflight_bnu_runtime.py --vae_model "${VAE_PATH}"

python -u eval_in50_latent.py \
  --config "${CONFIG}" \
  --ckpt "${CKPT}" \
  --ref_dir "${REF_DIR}" \
  --num_samples "${NUM_EVAL_SAMPLES}" \
  --batch_size 128 \
  --vae_batch_size 8 \
  --tag "${TAG}" \
  --out_root "${EVAL_ROOT}"
