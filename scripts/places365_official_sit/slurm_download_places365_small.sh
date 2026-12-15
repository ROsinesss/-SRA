#!/bin/bash
#SBATCH --job-name=pl365_down
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=72:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data/places365}"
SPLITS="${SPLITS:-train-standard}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python -u scripts/places365_official_sit/download_places365_small.py \
  --root "${DATA_ROOT}" \
  --splits ${SPLITS}
