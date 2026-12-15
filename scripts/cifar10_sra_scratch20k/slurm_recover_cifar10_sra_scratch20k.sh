#!/bin/bash
# Diagnostic retry only: no change to the signed experiment recipe or sources.
#SBATCH --job-name=cf_recover_5k
#SBATCH -p dgx
#SBATCH -o slurm-cifar-recover-%j.out
#SBATCH -e slurm-cifar-recover-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
MCR2DIFF_ENV="${MCR2DIFF_ENV:-/path/to/home/.conda/envs/mcr2diff}"
PHASE="${PHASE:-train}"
STEP="${STEP:-5000}"
RUN_KEY="${RUN_KEY:-cifar10_sra_scratch20k_v1}"
case "${PHASE}" in train|eval|collect) ;; *) echo '[error] invalid recovery PHASE' >&2; exit 2 ;; esac
case "${STEP}" in 5000|10000|20000) ;; *) echo '[error] invalid recovery STEP' >&2; exit 2 ;; esac
cd "${PROJECT_ROOT}"
export PATH="${MCR2DIFF_ENV}/bin:${PATH}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1 WANDB_MODE=disabled CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONFAULTHANDLER=1
export LD_LIBRARY_PATH="${MCR2DIFF_ENV}/lib:${LD_LIBRARY_PATH:-}"
if [ -f "${MCR2DIFF_ENV}/lib/libstdc++.so.6" ]; then
    export LD_PRELOAD="${MCR2DIFF_ENV}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
echo "[recovery] job=${SLURM_JOB_ID:-interactive} phase=${PHASE} step=${STEP} run=${RUN_KEY}"
echo '[policy] logging-only wrapper; same signed experiment, data, optimizer and RNG restore'
echo '[policy] no deletion, no installation, no changes to losses, model or sealed sources'
"${MCR2DIFF_ENV}/bin/python" -u scripts/cifar10_sra_scratch20k/recover_with_logs.py \
    --phase "${PHASE}" --step "${STEP}" --run-key "${RUN_KEY}"
