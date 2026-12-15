#!/bin/bash
#SBATCH --job-name=in1k_b2_base_smoke
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=08:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/imagenet1k_train_latents_official_hflip}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results/imagenet1k_sitB2_baseline_official80_smoke}"
MAX_STEPS="${MAX_STEPS:-2000}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-8}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-32}"
AMP_DTYPE="${AMP_DTYPE:-none}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python -u scripts/disploss_official_sit/train_imagenet1k_baseline_cached_latents.py \
  --latent_dir "${LATENT_DIR}" \
  --out_dir "${OUT_DIR}" \
  --max_steps "${MAX_STEPS}" \
  --micro_batch_size "${MICRO_BATCH_SIZE}" \
  --grad_accum_steps "${GRAD_ACCUM_STEPS}" \
  --lr 1e-4 \
  --weight_decay 0 \
  --ema_decay 0.9999 \
  --log_every 50 \
  --ckpt_every 1000 \
  --seed 0 \
  --amp_dtype "${AMP_DTYPE}"
