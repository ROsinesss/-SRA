#!/bin/bash
#SBATCH --job-name=pl365_disp_pack
#SBATCH -p dgx
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
HASH_CHECKPOINTS="${HASH_CHECKPOINTS:-sha256}"
HASH_SAMPLES="${HASH_SAMPLES:-none}"

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python -u scripts/places365_official_sit/collect_places365_disperse_multiseed_evidence.py \
  --project-root "${PROJECT_ROOT}" \
  --hash-checkpoints "${HASH_CHECKPOINTS}" \
  --hash-samples "${HASH_SAMPLES}"

