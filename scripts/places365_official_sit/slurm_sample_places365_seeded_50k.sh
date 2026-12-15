#!/bin/bash
#SBATCH --job-name=pl365_seeded_sample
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
RUN_KEY="${RUN_KEY:-}"
TRAIN_SEED="${TRAIN_SEED:-}"
SAMPLE_SEED="${SAMPLE_SEED:-42}"
EXP_DIR="${EXP_DIR:-${PROJECT_ROOT}/results/${RUN_KEY}}"
CKPT="${CKPT:-${EXP_DIR}/checkpoint_final.pt}"
CONFIG="${CONFIG:-scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/results/eval_${RUN_KEY}}"
TAG="${TAG:-${RUN_KEY}_cfg15_50k_sampseed${SAMPLE_SEED}}"
NUM_SAMPLES="${NUM_SAMPLES:-50000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
VAE_BATCH_SIZE="${VAE_BATCH_SIZE:-1}"
VAE_DTYPE="${VAE_DTYPE:-fp16}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"

[ -n "${RUN_KEY}" ] || fail "RUN_KEY is required"
[[ "${TRAIN_SEED}" =~ ^[0-9]+$ ]] || fail "TRAIN_SEED must be a non-negative integer"
[[ "${SAMPLE_SEED}" =~ ^[0-9]+$ ]] || fail "SAMPLE_SEED must be a non-negative integer"

ARGS=(
  --config "${CONFIG}"
  --ckpt "${CKPT}"
  --out_root "${OUT_ROOT}"
  --tag "${TAG}"
  --num_samples "${NUM_SAMPLES}"
  --batch_size "${BATCH_SIZE}"
  --vae_batch_size "${VAE_BATCH_SIZE}"
  --vae_dtype "${VAE_DTYPE}"
  --seed "${SAMPLE_SEED}"
  --cfg_scale 1.5
  --num_steps 250
  --label_mode random
  --official_time
  --forward_time
  --cfg_channels 3
  --skip_fid
  --adm_eval_hint
)

if [ "${FORCE}" = "1" ]; then
  ARGS+=(--force)
fi

echo "[run] key=${RUN_KEY} train_seed=${TRAIN_SEED} sample_seed=${SAMPLE_SEED}"
printf '[cmd] python -u scripts/disploss_official_sit/sample_official_sit_npz.py'
printf ' %q' "${ARGS[@]}"
printf '\n'

if [ "${DRY_RUN}" = "1" ]; then
  exit 0
fi

[ -f "${CKPT}" ] || fail "checkpoint not found: ${CKPT}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED="${SAMPLE_SEED}"

python -u scripts/disploss_official_sit/sample_official_sit_npz.py "${ARGS[@]}"
