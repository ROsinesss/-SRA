#!/bin/bash
#SBATCH --job-name=pl365_seeded_geom
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

fail() {
  echo "[error] $*" >&2
  exit 2
}

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
RUN_KEY="${RUN_KEY:-}"
EXP_DIR="${EXP_DIR:-${PROJECT_ROOT}/results/${RUN_KEY}}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results/${RUN_KEY}_geometry}"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
INIT_CKPT="${INIT_CKPT:-${PROJECT_ROOT}/pretrained/disploss_checkpoints/sit_b2_disploss.pt}"
MODEL_NAME="${MODEL_NAME:-SiT-B/2}"
LAYERS="${LAYERS:-2,5,11}"
TIMESTEPS="${TIMESTEPS:-0,0.05,0.1,0.25,0.5,0.75,0.999}"
STEPS="${STEPS:-10000,30000,50000,70440}"
FINAL_STEP="${FINAL_STEP:-70440}"
SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-16}"
MAX_CLASSES="${MAX_CLASSES:-}"
BATCH_SIZE="${BATCH_SIZE:-128}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"
SUBSPACE_K="${SUBSPACE_K:-30}"
SELECT_SEED="${SELECT_SEED:-42}"
NOISE_SEED="${NOISE_SEED:-1234}"
DRY_RUN="${DRY_RUN:-0}"

[[ "${RUN_KEY}" =~ ^[A-Za-z0-9_.-]+$ ]] || fail "RUN_KEY is required and must be path-safe"

checkpoint_for_step() {
  local step="$1"
  local step7
  printf -v step7 "%07d" "${step}"
  if [ "${step}" = "${FINAL_STEP}" ]; then
    echo "${EXP_DIR}/checkpoint_final.pt"
  else
    echo "${EXP_DIR}/checkpoints/${step7}.pt"
  fi
}

ARGS=(
  --latent_dir "${LATENT_DIR}"
  --out_dir "${OUT_DIR}"
  --model_name "${MODEL_NAME}"
  --layers "${LAYERS}"
  --timesteps "${TIMESTEPS}"
  --samples_per_class "${SAMPLES_PER_CLASS}"
  --batch_size "${BATCH_SIZE}"
  --subspace_k "${SUBSPACE_K}"
  --seed "${SELECT_SEED}"
  --noise_seed "${NOISE_SEED}"
  --amp_dtype "${AMP_DTYPE}"
  --checkpoint "init_checkpoint=${INIT_CKPT}"
)

IFS=',' read -r -a STEP_LIST <<< "${STEPS}"
for step in "${STEP_LIST[@]}"; do
  [[ "${step}" =~ ^[0-9]+$ ]] || fail "invalid geometry step: ${step}"
  printf -v step7 "%07d" "${step}"
  ckpt="$(checkpoint_for_step "${step}")"
  ARGS+=(--checkpoint "${RUN_KEY}_s${step7}=${ckpt}")
done

if [ -n "${MAX_CLASSES}" ]; then
  ARGS+=(--max_classes "${MAX_CLASSES}")
fi

echo "[run] key=${RUN_KEY} select_seed=${SELECT_SEED} noise_seed=${NOISE_SEED}"
printf '[cmd] python -u scripts/places365_official_sit/analyze_places365_core_geometry.py'
printf ' %q' "${ARGS[@]}"
printf '\n'

if [ "${DRY_RUN}" = "1" ]; then
  exit 0
fi

[ -d "${LATENT_DIR}" ] || fail "latent directory not found: ${LATENT_DIR}"
[ -f "${INIT_CKPT}" ] || fail "initial checkpoint not found: ${INIT_CKPT}"
for step in "${STEP_LIST[@]}"; do
  ckpt="$(checkpoint_for_step "${step}")"
  [ -f "${ckpt}" ] || fail "checkpoint not found: ${ckpt}"
done

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED="${SELECT_SEED}"

python -u scripts/places365_official_sit/analyze_places365_core_geometry.py "${ARGS[@]}"
