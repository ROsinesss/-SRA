#!/bin/bash
#SBATCH --job-name=pl365_bcgeom10
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=06:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/places365_train_latents_official_hflip}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results/places365_budget_mcrr_10k_geometry}"
MODEL_NAME="${MODEL_NAME:-SiT-B/2}"
LAYERS="${LAYERS:-2}"
TIMESTEPS="${TIMESTEPS:-0,0.05,0.1,0.25,0.5,0.75,0.999}"
SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-16}"
MAX_CLASSES="${MAX_CLASSES:-}"
BATCH_SIZE="${BATCH_SIZE:-128}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"

INIT_CKPT="${INIT_CKPT:-${PROJECT_ROOT}/pretrained/disploss_checkpoints/sit_b2_disploss.pt}"
BASE10K_CKPT="${BASE10K_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0010000.pt}"
MCRR00110K_CKPT="${MCRR00110K_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam001_layer2_10ep_cached_hflip/checkpoints/0010000.pt}"
MCRR00310K_CKPT="${MCRR00310K_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_lam003_layer2_10ep_cached_hflip/checkpoints/0010000.pt}"
BC025_CKPT="${BC025_CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_mcrr_budget_rho025_lmax003_layer2_10k_cached_hflip/checkpoint_final.pt}"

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
  --amp_dtype "${AMP_DTYPE}"
  --checkpoint "init_disploss_imagenet=${INIT_CKPT}"
  --checkpoint "baseline_10k=${BASE10K_CKPT}"
  --checkpoint "fixed_mcrr001_10k=${MCRR00110K_CKPT}"
  --checkpoint "fixed_mcrr003_10k=${MCRR00310K_CKPT}"
  --checkpoint "budget_mcrr_rho025_10k=${BC025_CKPT}"
)

if [ -n "${MAX_CLASSES}" ]; then
  ARGS+=(--max_classes "${MAX_CLASSES}")
fi

python -u scripts/places365_official_sit/analyze_places365_core_geometry.py "${ARGS[@]}"
