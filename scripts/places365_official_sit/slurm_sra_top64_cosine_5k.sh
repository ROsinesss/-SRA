#!/bin/bash
#SBATCH --job-name=top64_cosine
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
MILESTONE="${MILESTONE:-3000}"
case "${MILESTONE}" in 3000|5000) ;; *) echo '[error] MILESTONE must be3000 or5000' >&2; exit 2 ;; esac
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
echo "[job] ${SLURM_JOB_ID:-interactive}: original Top64 continuation to global${MILESTONE}"
echo '[plan] verify old controls -> complete source restore/GPU smoke -> single Top64 training ->2 raw/EMA10K evaluations ->evidence'
echo '[schedule] lambda .2 at1000 -> .1 at3000 ->0 at5000, one global half-cosine; no restart at3000'
"${MCR2DIFF_ENV}/bin/python" -u experiments/sra_top64_cosine_5k/run.py \
    --stage "${STAGE:-all}" --milestone "${MILESTONE}" \
    --run-key "${RUN_KEY:-places365_sra_top64_cosine_5k_v1}"
