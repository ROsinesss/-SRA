#!/bin/bash
#SBATCH --job-name=pl365_fixedT1k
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
SCRIPT=scripts/places365_official_sit/run_frozen_teacher_1k.py
echo "[job] ${SLURM_JOB_ID:-interactive}: pretrained student1K, fixed50K teacher h10->h6, raw/Top64"
"$PY" -u "$SCRIPT" --stage precheck
for ARM in baseline raw_h10 top64_h10; do
    "$PY" -u "$SCRIPT" --arm "${ARM}" --stage smoke
done
"$PY" -u "$SCRIPT" --stage calibrate
for ARM in baseline raw_h10 top64_h10; do
    "$PY" -u "$SCRIPT" --arm "${ARM}" --stage all
done
"$PY" -u "$SCRIPT" --stage collect
echo '[done] all three arms evaluated; old files and final/resume weights retained'
