#!/bin/bash
#SBATCH --job-name=pl365_ref
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
VAL_TAR="${VAL_TAR:-${PROJECT_ROOT}/data/places365/val_256.tar}"
OUT_NPZ="${OUT_NPZ:-${PROJECT_ROOT}/data/adm/places365_val256_adm_reference.npz}"
INCEPTION_GRAPH="${INCEPTION_GRAPH:-${PROJECT_ROOT}/data/adm/classify_image_graph_def.pb}"
BATCH_SIZE="${BATCH_SIZE:-1}"

source activate mcr2diff
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
if [ -f "${CONDA_PREFIX}/lib/libstdc++.so.6" ]; then
  export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python -u scripts/places365_official_sit/prepare_places365_val_adm_reference.py \
  --val_tar "${VAL_TAR}" \
  --out_npz "${OUT_NPZ}" \
  --inception_graph "${INCEPTION_GRAPH}" \
  --batch_size "${BATCH_SIZE}"

echo "[done] Places365 ADM reference:"
ls -lh "${OUT_NPZ}"
