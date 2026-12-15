#!/bin/bash
#SBATCH --job-name=mcr_value_audit
#SBATCH -p dgx
#SBATCH -o slurm-project-audit-%j.out
#SBATCH -e slurm-project-audit-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=08:00:00

# Read-only full-project metadata audit. No GPU request or cleanup action.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
MCR2DIFF_ENV="${MCR2DIFF_ENV:-/path/to/home/.conda/envs/mcr2diff}"
PYTHON="${MCR2DIFF_ENV}/bin/python"
if [ ! -x "${PYTHON}" ]; then
    echo "[error] Missing existing Python: ${PYTHON}" >&2
    exit 2
fi
cd "${PROJECT_ROOT}"
export PYTHONUNBUFFERED=1
echo "[job] ${SLURM_JOB_ID:-interactive} CPU-only project metadata audit"
echo "[root] ${PROJECT_ROOT}"
echo '[policy] No file deletion/moving, no model/image loading, no payload hashes, no network/install.'
echo '[notice] A full inventory must visit file metadata. Eight hours is a scheduling cap, not a runtime estimate.'
"${PYTHON}" -u scripts/audit_project_research_storage.py \
    --root "${PROJECT_ROOT}" --progress-seconds 10 --top 100
echo '[done] Inventory only. Download the printed report archive; no cleanup or training was submitted.'
