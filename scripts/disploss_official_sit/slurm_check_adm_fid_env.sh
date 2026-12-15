#!/bin/bash
#SBATCH --job-name=check_adm_fid
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:10:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python -u scripts/disploss_official_sit/check_adm_fid_env.py
