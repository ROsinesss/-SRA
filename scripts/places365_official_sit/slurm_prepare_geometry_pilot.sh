#!/bin/bash
#SBATCH --job-name=pl365_geo_data
#SBATCH -p dgx
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
set -euo pipefail
MCR2DIFF_ENV="${MCR2DIFF_ENV:-/path/to/home/.conda/envs/mcr2diff}"
PYTHON_BIN="${MCR2DIFF_ENV}/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "[error] Environment Python not executable: ${PYTHON_BIN}" >&2
  exit 2
fi
export PATH="${MCR2DIFF_ENV}/bin:${PATH}"
cd "${PROJECT_ROOT:-/path/to/mcr2diff_project}"
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
echo "[python] ${PYTHON_BIN}"
"${PYTHON_BIN}" -u scripts/places365_official_sit/run_places365_geometry_pilot.py --stage prepare
