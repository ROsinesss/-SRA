#!/bin/bash
#SBATCH --job-name=pl365_geo_pilot
#SBATCH -p dgx
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=36:00:00

set -euo pipefail
# Upload archive, extract, then submit with sbatch. all = smoke/train/eval/collect.
STAGE="${STAGE:-smoke}"
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
RUN_KEY="${RUN_KEY:-places365_geometry_pilot_v2}"
METHODS="${METHODS:-baseline,repa,relation}"

MCR2DIFF_ENV="${MCR2DIFF_ENV:-/path/to/home/.conda/envs/mcr2diff}"
PYTHON_BIN="${MCR2DIFF_ENV}/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "[error] Environment Python not executable: ${PYTHON_BIN}" >&2
  exit 2
fi
export PATH="${MCR2DIFF_ENV}/bin:${PATH}"
echo "[python] ${PYTHON_BIN}"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONHASHSEED=0
export LD_LIBRARY_PATH="${MCR2DIFF_ENV}/lib:${LD_LIBRARY_PATH:-}"
if [ -f "${MCR2DIFF_ENV}/lib/libstdc++.so.6" ]; then
  export LD_PRELOAD="${MCR2DIFF_ENV}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
stages=("${STAGE}")
if [[ "${STAGE}" == "all" ]]; then
  stages=(smoke train eval collect)
fi
for stage in "${stages[@]}"; do
echo "[stage] ${stage} run_key=${RUN_KEY} job=${SLURM_JOB_ID:-manual}"
"${PYTHON_BIN}" -u scripts/places365_official_sit/run_places365_geometry_pilot.py \
  --stage "${stage}" --root "${PROJECT_ROOT}" --run-key "${RUN_KEY}" \
  --methods "${METHODS}" --layer 2 --seed 0 --steps 1000 \
  --micro-batch 8 --accum 32 --amp none \
  --repa-coeff 0.5 --relation-coeff 1.0 --eval-weights model
done
