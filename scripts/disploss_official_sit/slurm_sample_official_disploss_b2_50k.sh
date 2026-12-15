#!/bin/bash
#SBATCH --job-name=sample_b2_50k
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=72:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"

cd "${PROJECT_ROOT}"

export NUM_SAMPLES="${NUM_SAMPLES:-50000}"
export TAG="${TAG:-official_sit_b2_50k_forward}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export VAE_BATCH_SIZE="${VAE_BATCH_SIZE:-1}"
export VAE_DTYPE="${VAE_DTYPE:-fp16}"
export FORCE="${FORCE:-0}"

echo "[50k] NUM_SAMPLES=${NUM_SAMPLES}"
echo "[50k] TAG=${TAG}"
echo "[50k] BATCH_SIZE=${BATCH_SIZE}"
echo "[50k] VAE_BATCH_SIZE=${VAE_BATCH_SIZE}"
echo "[50k] VAE_DTYPE=${VAE_DTYPE}"
echo "[50k] FORCE=${FORCE}"

bash scripts/disploss_official_sit/slurm_sample_official_disploss_b2.sh
