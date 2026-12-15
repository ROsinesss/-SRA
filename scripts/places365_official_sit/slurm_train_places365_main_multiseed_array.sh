#!/bin/bash
#SBATCH --job-name=pl365_main_seeds
#SBATCH -p dgx
#SBATCH -o slurm-%A_%a.out
#SBATCH -e slurm-%A_%a.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=72:00:00
#SBATCH --array=0-5%2

set -euo pipefail

fail() {
  echo "[error] $*" >&2
  exit 2
}

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
INIT_CKPT="${INIT_CKPT:-${PROJECT_ROOT}/pretrained/disploss_checkpoints/sit_b2_disploss.pt}"
TRAINER="${PROJECT_ROOT}/scripts/places365_official_sit/train_places365_finetune_cached_latents.py"
MODEL_NAME="${MODEL_NAME:-SiT-B/2}"
MAX_STEPS="${MAX_STEPS:-70440}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-8}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-32}"
LR="${LR:-2e-5}"
AMP_DTYPE="${AMP_DTYPE:-none}"
FEATURE_LAYER="${FEATURE_LAYER:-2}"

TASK_ID="${SLURM_ARRAY_TASK_ID:-}"
case "${TASK_ID}" in
  0) METHOD="baseline"; SEED=1; REG_LAMBDA=0; RUN_KEY="places365_main_baseline_seed1" ;;
  1) METHOD="baseline"; SEED=2; REG_LAMBDA=0; RUN_KEY="places365_main_baseline_seed2" ;;
  2) METHOD="mcrr"; SEED=1; REG_LAMBDA=0.01; RUN_KEY="places365_main_mcrr_lam001_seed1" ;;
  3) METHOD="mcrr"; SEED=2; REG_LAMBDA=0.01; RUN_KEY="places365_main_mcrr_lam001_seed2" ;;
  4) METHOD="mcrr"; SEED=1; REG_LAMBDA=0.03; RUN_KEY="places365_main_mcrr_lam003_seed1" ;;
  5) METHOD="mcrr"; SEED=2; REG_LAMBDA=0.03; RUN_KEY="places365_main_mcrr_lam003_seed2" ;;
  *) fail "SLURM_ARRAY_TASK_ID must be in 0..5; got '${TASK_ID}'" ;;
esac

OUT_DIR="${PROJECT_ROOT}/results/${RUN_KEY}"

[ -d "${LATENT_DIR}" ] || fail "latent directory not found: ${LATENT_DIR}"
[ -f "${INIT_CKPT}" ] || fail "initial checkpoint not found: ${INIT_CKPT}"
[ -f "${TRAINER}" ] || fail "training entrypoint not found: ${TRAINER}"
if [ -d "${OUT_DIR}" ] && [ -n "$(find "${OUT_DIR}" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]; then
  fail "OUT_DIR is non-empty; refusing to overwrite: ${OUT_DIR}"
fi

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED="${SEED}"

echo "[array] job=${SLURM_ARRAY_JOB_ID:-unknown} task=${TASK_ID}"
echo "[run] key=${RUN_KEY} method=${METHOD} train_seed=${SEED} reg_lambda=${REG_LAMBDA}"
echo "[run] out_dir=${OUT_DIR} max_steps=${MAX_STEPS}"
python --version
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader || true
sha256sum "${TRAINER}" || true

if ! grep -q 'sampler_state' "${TRAINER}"; then
  echo "[warn] trainer lacks exact RNG/sampler resume support; a fresh uninterrupted run is valid, but do not claim an old-style resume is trajectory-exact" >&2
fi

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
fi

printf '[cmd] python -u %q' "${TRAINER}"
printf ' %q' "${ARGS[@]}"
printf '\n'

python -u "${TRAINER}" "${ARGS[@]}"
