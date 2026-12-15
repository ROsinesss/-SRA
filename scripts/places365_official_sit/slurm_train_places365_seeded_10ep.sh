#!/bin/bash
#SBATCH --job-name=pl365_seeded_train
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=72:00:00

set -euo pipefail

fail() {
  echo "[error] $*" >&2
  exit 2
}

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
METHOD="${METHOD:-}"
SEED="${SEED:-}"
REG_LAMBDA="${REG_LAMBDA:-0}"
FEATURE_LAYER="${FEATURE_LAYER:-2}"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
INIT_CKPT="${INIT_CKPT:-${PROJECT_ROOT}/pretrained/disploss_checkpoints/sit_b2_disploss.pt}"
MODEL_NAME="${MODEL_NAME:-SiT-B/2}"
MAX_STEPS="${MAX_STEPS:-70440}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-8}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-32}"
LR="${LR:-2e-5}"
AMP_DTYPE="${AMP_DTYPE:-none}"
RESUME="${RESUME:-}"
OUT_DIR="${OUT_DIR:-}"
DRY_RUN="${DRY_RUN:-0}"

case "${METHOD}" in
  baseline)
    RUN_KEY="places365_main_baseline_seed${SEED}"
    ;;
  mcrr)
    [[ "${REG_LAMBDA}" =~ ^[0-9]+([.][0-9]+)?$ ]] || fail "REG_LAMBDA must be non-negative numeric"
    lambda_tag="${REG_LAMBDA/./}"
    RUN_KEY="places365_main_mcrr_lam${lambda_tag}_seed${SEED}"
    ;;
  disperse)
    [[ "${REG_LAMBDA}" =~ ^[0-9]+([.][0-9]+)?$ ]] || fail "REG_LAMBDA must be non-negative numeric"
    lambda_tag="${REG_LAMBDA/./}"
    RUN_KEY="places365_main_disperse_lam${lambda_tag}_seed${SEED}"
    ;;
  *)
    fail "METHOD must be baseline, mcrr, or disperse"
    ;;
esac

[[ "${SEED}" =~ ^[0-9]+$ ]] || fail "SEED must be a non-negative integer"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results/${RUN_KEY}}"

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
  --seed "${SEED}"
  --amp_dtype "${AMP_DTYPE}"
)

if [ "${METHOD}" = "mcrr" ]; then
  ARGS+=(
    --loss_type mcrr
    --reg_lambda "${REG_LAMBDA}"
    --feature_layer "${FEATURE_LAYER}"
    --pool_mode avg
    --mcrr_eps 0.5
    --mcrr_ema_beta 0.99
  )
elif [ "${METHOD}" = "disperse" ]; then
  ARGS+=(
    --loss_type disperse
    --reg_lambda "${REG_LAMBDA}"
    --feature_layer "${FEATURE_LAYER}"
    --pool_mode flatten
  )
fi

if [ -n "${RESUME}" ]; then
  ARGS+=(--resume "${RESUME}")
fi

echo "[run] key=${RUN_KEY} method=${METHOD} train_seed=${SEED}"
echo "[run] out_dir=${OUT_DIR} init_ckpt=${INIT_CKPT} max_steps=${MAX_STEPS}"
printf '[cmd] python -u scripts/places365_official_sit/train_places365_finetune_cached_latents.py'
printf ' %q' "${ARGS[@]}"
printf '\n'

if [ "${DRY_RUN}" = "1" ]; then
  exit 0
fi

[ -d "${LATENT_DIR}" ] || fail "latent directory not found: ${LATENT_DIR}"
[ -f "${INIT_CKPT}" ] || fail "initial checkpoint not found: ${INIT_CKPT}"
if [ -n "${RESUME}" ]; then
  [ -f "${RESUME}" ] || fail "resume checkpoint not found: ${RESUME}"
elif [ -d "${OUT_DIR}" ] && [ -n "$(find "${OUT_DIR}" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]; then
  fail "OUT_DIR is non-empty; set RESUME or choose a new directory: ${OUT_DIR}"
fi

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED="${SEED}"

python -u scripts/places365_official_sit/train_places365_finetune_cached_latents.py "${ARGS[@]}"
