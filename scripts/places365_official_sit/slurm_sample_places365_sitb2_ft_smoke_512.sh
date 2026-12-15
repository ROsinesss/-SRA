#!/bin/bash
#SBATCH --job-name=sample_pl365_512
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=04:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
CONFIG="${PROJECT_ROOT}/scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml"
CKPT="${PROJECT_ROOT}/results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoint_final.pt"
OUT_ROOT="${PROJECT_ROOT}/results/eval_places365_sitB2_ft_from_disploss_10ep_smoke"
TAG="places365_ft10ep_smoke_512"
NUM_SAMPLES=512
BATCH_SIZE=8
VAE_BATCH_SIZE=1
VAE_DTYPE="fp16"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python -u scripts/disploss_official_sit/sample_official_sit_npz.py \
  --config "${CONFIG}" \
  --ckpt "${CKPT}" \
  --out_root "${OUT_ROOT}" \
  --tag "${TAG}" \
  --num_samples "${NUM_SAMPLES}" \
  --batch_size "${BATCH_SIZE}" \
  --vae_batch_size "${VAE_BATCH_SIZE}" \
  --vae_dtype "${VAE_DTYPE}" \
  --seed 42 \
  --cfg_scale 1.5 \
  --num_steps 250 \
  --label_mode random \
  --official_time \
  --forward_time \
  --cfg_channels 3 \
  --skip_fid \
  --adm_eval_hint

python -u scripts/places365_official_sit/make_sample_grid.py \
  --sample_dir "${OUT_ROOT}/samples_${TAG}" \
  --out "${OUT_ROOT}/grid_${TAG}.png" \
  --cols 8 \
  --rows 8 \
  --thumb_size 128

echo "[done] sample_dir=${OUT_ROOT}/samples_${TAG}"
echo "[done] grid=${OUT_ROOT}/grid_${TAG}.png"
echo "[done] npz=${OUT_ROOT}/samples_${TAG}.npz"
