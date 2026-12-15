#!/bin/bash
#SBATCH --job-name=pl365_bc050_10k
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_budget_rho050_lmax003_layer2_10k_cached_hflip}"
INIT_CKPT="${INIT_CKPT:-${PROJECT_ROOT}/pretrained/disploss_checkpoints/sit_b2_disploss.pt}"
MODEL_NAME="${MODEL_NAME:-SiT-B/2}"
MAX_STEPS="${MAX_STEPS:-10000}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-8}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-32}"
LR="${LR:-2e-5}"
FEATURE_LAYER="${FEATURE_LAYER:-2}"
AMP_DTYPE="${AMP_DTYPE:-none}"
RESUME="${RESUME:-}"

BUDGET_RATIO="${BUDGET_RATIO:-0.50}"
LAMBDA_MAX="${LAMBDA_MAX:-0.03}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

ARGS=(
  --latent_dir "${LATENT_DIR}"
  --out_dir "${OUT_DIR}"
  --init_ckpt "${INIT_CKPT}"
  --model_name "${MODEL_NAME}"
  --max_steps "${MAX_STEPS}"
  --micro_batch_size "${MICRO_BATCH_SIZE}"
  --grad_accum_steps "${GRAD_ACCUM_STEPS}"
  --lr "${LR}"
  --weight_decay 0
  --ema_decay 0.9999
  --log_every 100
  --ckpt_every 10000
  --seed 0
  --amp_dtype "${AMP_DTYPE}"
  --loss_type mcrr
  --reg_lambda 0.0
  --feature_layer "${FEATURE_LAYER}"
  --pool_mode avg
  --mcrr_eps 0.5
  --mcrr_ema_beta 0.99
  --mcrr_budget_mode loss_ratio
  --mcrr_budget_ratio "${BUDGET_RATIO}"
  --mcrr_lambda_max "${LAMBDA_MAX}"
)

if [ -n "${RESUME}" ]; then
  ARGS+=(--resume "${RESUME}")
fi

python -u scripts/places365_official_sit/train_places365_finetune_cached_latents.py "${ARGS[@]}"
