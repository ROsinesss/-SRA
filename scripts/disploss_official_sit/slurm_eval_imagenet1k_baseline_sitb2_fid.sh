#!/bin/bash
#SBATCH --job-name=fid_b2_base
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=48:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
SAMPLE_NPZ="${SAMPLE_NPZ:-${PROJECT_ROOT}/results/eval_imagenet1k_sitB2_baseline_official80/samples_imagenet1k_sitB2_baseline_official80_cfg15_50k.npz}"
REF_NPZ="${REF_NPZ:-${PROJECT_ROOT}/data/adm/VIRTUAL_imagenet256_labeled.npz}"
INCEPTION_GRAPH="${INCEPTION_GRAPH:-${PROJECT_ROOT}/data/adm/classify_image_graph_def.pb}"
OUT_JSON="${OUT_JSON:-${SAMPLE_NPZ%.npz}.adm_official_metrics.json}"
BATCH_SIZE="${BATCH_SIZE:-1}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python -u scripts/disploss_official_sit/eval_adm_fid_official.py \
  --sample_npz "${SAMPLE_NPZ}" \
  --ref_npz "${REF_NPZ}" \
  --inception_graph "${INCEPTION_GRAPH}" \
  --out_json "${OUT_JSON}" \
  --batch_size "${BATCH_SIZE}"

echo "[done] baseline ADM official-style metrics:"
cat "${OUT_JSON}"
