#!/bin/bash
#SBATCH --job-name=adm_fid_off
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
EVAL_DIR="${EVAL_DIR:-${PROJECT_ROOT}/results/eval_disploss_official_sit_b2}"
SAMPLE_TAG="${SAMPLE_TAG:-}"
SAMPLE_NPZ="${SAMPLE_NPZ:-}"
if [ -z "${SAMPLE_NPZ}" ]; then
  if [ -z "${SAMPLE_TAG}" ]; then
    if [ -f "${EVAL_DIR}/samples_official_sit_b2_50k_forward.npz" ]; then
      SAMPLE_TAG="official_sit_b2_50k_forward"
    elif [ -f "${EVAL_DIR}/samples_official_sit_b2_50k.npz" ]; then
      SAMPLE_TAG="official_sit_b2_50k"
    elif [ -f "${EVAL_DIR}/samples_official_sit_b2_forward_tiny64.npz" ]; then
      SAMPLE_TAG="official_sit_b2_forward_tiny64"
    elif [ -f "${EVAL_DIR}/samples_official_sit_b2_smoke_1k.npz" ]; then
      SAMPLE_TAG="official_sit_b2_smoke_1k"
    elif [ -f "${EVAL_DIR}/samples_official_sit_b2_tiny64.npz" ]; then
      SAMPLE_TAG="official_sit_b2_tiny64"
    else
      SAMPLE_TAG="official_sit_b2_50k"
    fi
  fi
  SAMPLE_NPZ="${EVAL_DIR}/samples_${SAMPLE_TAG}.npz"
fi
REF_NPZ="${REF_NPZ:-${PROJECT_ROOT}/data/adm/VIRTUAL_imagenet256_labeled.npz}"
INCEPTION_GRAPH="${INCEPTION_GRAPH:-${PROJECT_ROOT}/data/adm/classify_image_graph_def.pb}"
OUT_JSON="${OUT_JSON:-${SAMPLE_NPZ%.npz}.adm_official_metrics.json}"
BATCH_SIZE="${BATCH_SIZE:-1}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "[path] SAMPLE_NPZ=${SAMPLE_NPZ}"
echo "[path] SAMPLE_TAG=${SAMPLE_TAG:-n/a}"
echo "[path] REF_NPZ=${REF_NPZ}"
echo "[path] INCEPTION_GRAPH=${INCEPTION_GRAPH}"
echo "[path] OUT_JSON=${OUT_JSON}"
echo "[eval] BATCH_SIZE=${BATCH_SIZE}"

if [ ! -f "${SAMPLE_NPZ}" ]; then
  echo "[error] sample npz not found: ${SAMPLE_NPZ}"
  echo "[hint] existing npz files:"
  ls -lh "${EVAL_DIR}/"*.npz 2>/dev/null || true
  exit 1
fi

python -u scripts/disploss_official_sit/eval_adm_fid_official.py \
  --sample_npz "${SAMPLE_NPZ}" \
  --ref_npz "${REF_NPZ}" \
  --inception_graph "${INCEPTION_GRAPH}" \
  --out_json "${OUT_JSON}" \
  --batch_size "${BATCH_SIZE}"

echo "[done] ADM official-style metrics:"
cat "${OUT_JSON}"
