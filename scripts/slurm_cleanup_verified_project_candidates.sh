#!/bin/bash
#SBATCH --job-name=mcr_verified_clean
#SBATCH -p dgx
#SBATCH -o slurm-verified-clean-%j.out
#SBATCH -e slurm-verified-clean-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=12:00:00

set -euo pipefail
PROJECT_ROOT=/path/to/mcr2diff_project
PYTHON=/path/to/home/.conda/envs/mcr2diff/bin/python
export PYTHONUNBUFFERED=1
if [ ! -x "${PYTHON}" ]; then
    echo '[error] Existing mcr2diff Python is unavailable; nothing deleted.' >&2
    exit 2
fi
cd "${PROJECT_ROOT}"
echo '[scope] Verify approved retired PNG, proven smoke, and reproducible curve-sample candidates.'
echo '[keep] Formal models, core50K, all metadata/data, current CIFAR, missing-source curve samples.'
echo '[notice] This permanently deletes only validated candidates; it does not create payload backups.'
echo '[notice] Other Slurm jobs or changed evidence cause a refusal. Do not run manual experiments concurrently.'
"${PYTHON}" scripts/cleanup_project_candidates.py run --root "${PROJECT_ROOT}" \
    --confirm CLEAN_VERIFIED_PROJECT_CANDIDATES
echo '[done] Inspect the report and actual GPFS quota before resuming training. No training was submitted.'
