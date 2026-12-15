#!/bin/bash
#SBATCH --job-name=pl365_seeded_curve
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
DISPLAY_NAME="${DISPLAY_NAME:-${RUN_KEY}}"
EXP_DIR="${EXP_DIR:-${PROJECT_ROOT}/results/${RUN_KEY}}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/results/${RUN_KEY}_fid_curve_adm}"
STEPS="${STEPS:-10000,30000,50000,final}"
FINAL_STEP="${FINAL_STEP:-70440}"
NUM_SAMPLES="${NUM_SAMPLES:-10000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
VAE_BATCH_SIZE="${VAE_BATCH_SIZE:-1}"
VAE_DTYPE="${VAE_DTYPE:-fp16}"
FID_BATCH_SIZE="${FID_BATCH_SIZE:-1}"
SAMPLE_SEED="${SAMPLE_SEED:-42}"
FORCE_SAMPLE="${FORCE_SAMPLE:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"
DRY_RUN="${DRY_RUN:-0}"

[[ "${RUN_KEY}" =~ ^[A-Za-z0-9_.-]+$ ]] || fail "RUN_KEY is required and must be path-safe"
[[ "${SAMPLE_SEED}" =~ ^[0-9]+$ ]] || fail "SAMPLE_SEED must be a non-negative integer"

ARGS=(
  --project_root "${PROJECT_ROOT}"
  --out_root "${OUT_ROOT}"
  --experiment "${RUN_KEY}=${EXP_DIR}"
  --display_name "${RUN_KEY}=${DISPLAY_NAME}"
  --methods "${RUN_KEY}"
  --steps "${STEPS}"
  --final_step "${FINAL_STEP}"
  --num_samples "${NUM_SAMPLES}"
  --batch_size "${BATCH_SIZE}"
  --vae_batch_size "${VAE_BATCH_SIZE}"
  --vae_dtype "${VAE_DTYPE}"
  --fid_batch_size "${FID_BATCH_SIZE}"
  --seed "${SAMPLE_SEED}"
  --cfg_scale 1.5
  --num_steps 250
)

if [ "${FORCE_SAMPLE}" = "1" ]; then
  ARGS+=(--force_sample)
fi
if [ "${FORCE_EVAL}" = "1" ]; then
  ARGS+=(--force_eval)
fi

echo "[run] key=${RUN_KEY} sample_seed=${SAMPLE_SEED} steps=${STEPS}"
printf '[cmd] python -u scripts/places365_official_sit/evaluate_places365_fid_curve.py'
printf ' %q' "${ARGS[@]}"
printf '\n'

if [ "${DRY_RUN}" = "1" ]; then
  exit 0
fi

[ -d "${EXP_DIR}" ] || fail "experiment directory not found: ${EXP_DIR}"

source activate mcr2diff
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
if [ -f "${CONDA_PREFIX}/lib/libstdc++.so.6" ]; then
  export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED="${SAMPLE_SEED}"

python -u scripts/places365_official_sit/evaluate_places365_fid_curve.py "${ARGS[@]}"
