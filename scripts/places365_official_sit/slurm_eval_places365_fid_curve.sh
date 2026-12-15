#!/bin/bash
#SBATCH --job-name=fidcurve_pl365
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=72:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/results/places365_fid_curve_adm}"
METHODS="${METHODS:-baseline,disperse,mcrr}"
STEPS="${STEPS:-10000,20000,30000,40000,50000,60000,70000,final}"
NUM_SAMPLES="${NUM_SAMPLES:-10000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
VAE_BATCH_SIZE="${VAE_BATCH_SIZE:-1}"
VAE_DTYPE="${VAE_DTYPE:-fp16}"
FID_BATCH_SIZE="${FID_BATCH_SIZE:-1}"
SEED="${SEED:-42}"
CFG_SCALE="${CFG_SCALE:-1.5}"
NUM_STEPS="${NUM_STEPS:-250}"
FORCE_SAMPLE="${FORCE_SAMPLE:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"
PLOT_ONLY="${PLOT_ONLY:-0}"

source activate mcr2diff
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
if [ -f "${CONDA_PREFIX}/lib/libstdc++.so.6" ]; then
  export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

ARGS=(
  --project_root "${PROJECT_ROOT}"
  --out_root "${OUT_ROOT}"
  --methods "${METHODS}"
  --steps "${STEPS}"
  --num_samples "${NUM_SAMPLES}"
  --batch_size "${BATCH_SIZE}"
  --vae_batch_size "${VAE_BATCH_SIZE}"
  --vae_dtype "${VAE_DTYPE}"
  --fid_batch_size "${FID_BATCH_SIZE}"
  --seed "${SEED}"
  --cfg_scale "${CFG_SCALE}"
  --num_steps "${NUM_STEPS}"
)

if [ "${FORCE_SAMPLE}" = "1" ]; then
  ARGS+=(--force_sample)
fi
if [ "${FORCE_EVAL}" = "1" ]; then
  ARGS+=(--force_eval)
fi
if [ "${PLOT_ONLY}" = "1" ]; then
  ARGS+=(--plot_only)
fi

python -u scripts/places365_official_sit/evaluate_places365_fid_curve.py "${ARGS[@]}"
