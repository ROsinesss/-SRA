#!/bin/bash
#SBATCH --job-name=cifar_scratch20k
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
STEP="${STEP:-5000}"
RUN_KEY="${RUN_KEY:-cifar10_sra_scratch20k_v1}"
case "${PHASE}" in train|eval|collect|all|precheck) ;; *) echo '[error] invalid PHASE' >&2; exit 2 ;; esac
case "${STEP}" in 5000|10000|20000) ;; *) echo '[error] invalid STEP' >&2; exit 2 ;; esac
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
echo "[job] ${SLURM_JOB_ID:-interactive} phase=${PHASE} milestone=${STEP} run=${RUN_KEY}"
echo '[plan] same random initialization; three RGB SiT-S/2 arms, no pretrained checkpoint or VAE'
echo '[fixed] main/headLR1e-4; lambda.2; first1K off + next1K ramp; teacher/evalEMA.99'
echo '[policy] no benchmark/download/install/cleanup; keep all checkpoints and samples'
"${MCR2DIFF_ENV}/bin/python" -u experiments/cifar10_sra_scratch20k/run.py \
    --phase "${PHASE}" --step "${STEP}" --run-key "${RUN_KEY}"
