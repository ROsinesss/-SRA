#!/bin/bash
#SBATCH --job-name=pl365_sd_v2
#SBATCH -p dgx
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
MCR2DIFF_ENV="${MCR2DIFF_ENV:-/path/to/home/.conda/envs/mcr2diff}"
cd "${PROJECT_ROOT}"
export PATH="${MCR2DIFF_ENV}/bin:${PATH}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export LD_LIBRARY_PATH="${MCR2DIFF_ENV}/lib:${LD_LIBRARY_PATH:-}"
if [ -f "${MCR2DIFF_ENV}/lib/libstdc++.so.6" ]; then
    export LD_PRELOAD="${MCR2DIFF_ENV}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
PY="${MCR2DIFF_ENV}/bin/python"
SCRIPT=scripts/places365_official_sit/run_self_distill_dynamics.py
ARMS="${ARMS:-sra_h2 residual_h8 residual_h6}"
STAGE="${STAGE:-all}"
for ARM in ${ARMS}; do
    case "${ARM}" in
        sra_h2|residual_h8|residual_h6) ;;
        *) echo "[error] Invalid arm: ${ARM}" >&2; exit 2 ;;
    esac
done
echo "[job] ${SLURM_JOB_ID:-interactive}: fast EMA, residual target, arms=${ARMS}"
# Validate all selected inputs and execute all GPU smoke paths before full training.
if [ "${STAGE}" = all ]; then
    for ARM in ${ARMS}; do
        "$PY" -u "$SCRIPT" --arm "${ARM}" --stage smoke
    done
fi
for ARM in ${ARMS}; do
    "$PY" -u "$SCRIPT" --arm "${ARM}" --stage "${STAGE}"
done
if [ "${STAGE}" = all ] && [ "${ARMS}" = "sra_h2 residual_h8 residual_h6" ]; then
    "$PY" -u "$SCRIPT" --stage aggregate
fi
echo '[done] selected stages complete; all checkpoints retained'
