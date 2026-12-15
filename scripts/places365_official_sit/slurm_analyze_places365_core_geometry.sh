#!/bin/bash
#SBATCH --job-name=pl365_geom_core
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results/places365_core_geometry_analysis}"
MODEL_NAME="${MODEL_NAME:-SiT-B/2}"

# Full core package: regularized layer, middle layer, and near-output layer.
LAYERS="${LAYERS:-2,5,11}"

# Official SiT time: t=0 is noise, t=1 is data.
TIMESTEPS="${TIMESTEPS:-0,0.05,0.1,0.25,0.5,0.75,0.999}"

# 16 per class gives 5,840 balanced Places365 latents.
SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-16}"
MAX_CLASSES="${MAX_CLASSES:-}"
BATCH_SIZE="${BATCH_SIZE:-128}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"
SUBSPACE_K="${SUBSPACE_K:-30}"
SELECT_SEED="${SELECT_SEED:-42}"
NOISE_SEED="${NOISE_SEED:-1234}"

INIT_CKPT="${INIT_CKPT:-${PROJECT_ROOT}/pretrained/disploss_checkpoints/sit_b2_disploss.pt}"
BASE_CKPT="${BASE_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoint_final.pt}"
DISPERSE_CKPT="${DISPERSE_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip/checkpoint_final.pt}"
MCRR001_CKPT="${MCRR001_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip/checkpoint_final.pt}"
MCRR003_CKPT="${MCRR003_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip/checkpoint_final.pt}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

ARGS=(
  --latent_dir "${LATENT_DIR}"
  --out_dir "${OUT_DIR}"
  --model_name "${MODEL_NAME}"
  --layers "${LAYERS}"
  --timesteps "${TIMESTEPS}"
  --samples_per_class "${SAMPLES_PER_CLASS}"
  --batch_size "${BATCH_SIZE}"
  --subspace_k "${SUBSPACE_K}"
  --seed "${SELECT_SEED}"
  --noise_seed "${NOISE_SEED}"
  --amp_dtype "${AMP_DTYPE}"
  --checkpoint "init_disploss_imagenet=${INIT_CKPT}"
  --checkpoint "places_baseline=${BASE_CKPT}"
  --checkpoint "places_disperse_lam025=${DISPERSE_CKPT}"
  --checkpoint "places_mcrr_lam001=${MCRR001_CKPT}"
  --checkpoint "places_mcrr_lam003_overreg=${MCRR003_CKPT}"
)

if [ -n "${MAX_CLASSES}" ]; then
  ARGS+=(--max_classes "${MAX_CLASSES}")
fi

python -u scripts/places365_official_sit/analyze_places365_core_geometry.py "${ARGS[@]}"
