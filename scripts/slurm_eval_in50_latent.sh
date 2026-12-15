#!/bin/bash
#SBATCH --job-name=mcr2_in50_eval
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
CONFIG="${CONFIG:-/path/to/mcr2diff_project/configs/in50_latent_sitB2_baseline_50.yaml}"
CKPT="${CKPT:-/path/to/mcr2diff_project/results/in50_latent_sitB2_baseline_50/checkpoint_final.pt}"
REF_DIR="${REF_DIR:-/path/to/mcr2diff_project/data/imagenet50_real}"
TAG="${TAG:-in50_latent_sitB2_baseline_50}"
EVAL_ROOT="${EVAL_ROOT:-/path/to/mcr2diff_project/results/eval_in50_latent}"
NUM_EVAL_SAMPLES="${NUM_EVAL_SAMPLES:-10000}"
VAE_PATH="${VAE_PATH:-/path/to/mcr2diff_project/pretrained/sd-vae-ft-ema}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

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
