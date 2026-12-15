#!/bin/bash
#SBATCH --job-name=pl365_geom_smoke
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=02:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results/places365_core_geometry_smoke}"
MODEL_NAME="${MODEL_NAME:-SiT-B/2}"
LAYERS="${LAYERS:-2}"
TIMESTEPS="${TIMESTEPS:-0,0.5,0.999}"
SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-2}"
MAX_CLASSES="${MAX_CLASSES:-32}"
BATCH_SIZE="${BATCH_SIZE:-64}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"

INIT_CKPT="${INIT_CKPT:-${PROJECT_ROOT}/pretrained/disploss_checkpoints/sit_b2_disploss.pt}"
BASE_CKPT="${BASE_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoint_final.pt}"
DISPERSE_CKPT="${DISPERSE_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip/checkpoint_final.pt}"
MCRR001_CKPT="${MCRR001_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip/checkpoint_final.pt}"
MCRR003_CKPT="${MCRR003_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip/checkpoint_final.pt}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python -u scripts/places365_official_sit/analyze_places365_core_geometry.py \
  --latent_dir "${LATENT_DIR}" \
  --out_dir "${OUT_DIR}" \
  --model_name "${MODEL_NAME}" \
  --layers "${LAYERS}" \
  --timesteps "${TIMESTEPS}" \
  --samples_per_class "${SAMPLES_PER_CLASS}" \
  --max_classes "${MAX_CLASSES}" \
  --batch_size "${BATCH_SIZE}" \
  --amp_dtype "${AMP_DTYPE}" \
  --checkpoint "init_disploss_imagenet=${INIT_CKPT}" \
  --checkpoint "places_baseline=${BASE_CKPT}" \
  --checkpoint "places_disperse_lam025=${DISPERSE_CKPT}" \
  --checkpoint "places_mcrr_lam001=${MCRR001_CKPT}" \
  --checkpoint "places_mcrr_lam003_overreg=${MCRR003_CKPT}"
