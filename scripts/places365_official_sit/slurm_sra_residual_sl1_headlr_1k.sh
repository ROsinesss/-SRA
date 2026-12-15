#!/bin/bash
#SBATCH --job-name=sra_res_sl1
#SBATCH -p dgx
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
MCR2DIFF_ENV="${MCR2DIFF_ENV:-/path/to/home/.conda/envs/mcr2diff}"
PHASE="${PHASE:-train}"
case "${PHASE}" in train|eval|collect|precheck|smoke|all) ;; *) echo '[error] invalid PHASE' >&2; exit 2 ;; esac
cd "${PROJECT_ROOT}"
export PATH="${MCR2DIFF_ENV}/bin:${PATH}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1 WANDB_MODE=disabled CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export LD_LIBRARY_PATH="${MCR2DIFF_ENV}/lib:${LD_LIBRARY_PATH:-}"
if [ -f "${MCR2DIFF_ENV}/lib/libstdc++.so.6" ]; then
    export LD_PRELOAD="${MCR2DIFF_ENV}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
echo "[job] ${SLURM_JOB_ID:-interactive}: residual Smooth-L1 missing cell, phase=${PHASE}"
echo '[plan] ONE residual_top64 reloads common50K raw+Adam and adds1000 updates; controls read-only'
echo '[runtime] backboneLR2e-5/headLR1e-4; residual SmoothL1beta.05 lambda.2/warmup200'
echo '[source] original checkpoint Adam LR2e-5 retained as provenance; moments/counters preserved, NOT reset'
echo '[fixed] teacherEMA.99/evalEMA.99; one training fork then two serial raw/EMA10K evaluations'
"${MCR2DIFF_ENV}/bin/python" -u experiments/sra_residual_sl1_headlr_1k/run.py \
    --phase "${PHASE}" --run-key "${RUN_KEY:-places365_sra_residual_sl1_headlr_1k_v1}"






