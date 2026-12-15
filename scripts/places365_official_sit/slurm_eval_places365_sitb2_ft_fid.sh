#!/bin/bash
#SBATCH --job-name=fid_pl365_ft
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
SAMPLE_NPZ="${SAMPLE_NPZ:-${PROJECT_ROOT}/results/eval_places365_sitB2_ft_from_disploss_10ep/samples_places365_sitB2_ft_from_disploss_10ep_cfg15_50k.npz}"
REF_NPZ="${REF_NPZ:-${PROJECT_ROOT}/data/adm/places365_val256_adm_reference.npz}"
INCEPTION_GRAPH="${INCEPTION_GRAPH:-${PROJECT_ROOT}/data/adm/classify_image_graph_def.pb}"
OUT_JSON="${OUT_JSON:-${SAMPLE_NPZ%.npz}.places365_val_adm_metrics.json}"
BATCH_SIZE="${BATCH_SIZE:-1}"

source activate mcr2diff
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
if [ -f "${CONDA_PREFIX}/lib/libstdc++.so.6" ]; then
  export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "[path] SAMPLE_NPZ=${SAMPLE_NPZ}"
echo "[path] REF_NPZ=${REF_NPZ}"
echo "[path] INCEPTION_GRAPH=${INCEPTION_GRAPH}"
echo "[path] OUT_JSON=${OUT_JSON}"
echo "[eval] BATCH_SIZE=${BATCH_SIZE}"

if [ ! -f "${SAMPLE_NPZ}" ]; then
  echo "[error] sample npz not found: ${SAMPLE_NPZ}"
  exit 1
fi
if [ ! -f "${REF_NPZ}" ]; then
  echo "[error] Places365 reference npz not found: ${REF_NPZ}"
  echo "[hint] run scripts/places365_official_sit/slurm_prepare_places365_val_adm_reference.sh first"
  exit 1
fi

python -u scripts/disploss_official_sit/eval_adm_fid_official.py \
  --sample_npz "${SAMPLE_NPZ}" \
  --ref_npz "${REF_NPZ}" \
  --inception_graph "${INCEPTION_GRAPH}" \
  --out_json "${OUT_JSON}" \
  --batch_size "${BATCH_SIZE}"

echo "[done] Places365-val ADM official-style metrics:"
cat "${OUT_JSON}"
