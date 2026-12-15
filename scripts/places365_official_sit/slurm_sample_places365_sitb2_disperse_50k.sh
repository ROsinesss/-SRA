#!/bin/bash
#SBATCH --job-name=samp_pl365_disp
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=72:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
CONFIG="${CONFIG:-scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml}"
CKPT="${CKPT:-${PROJECT_ROOT}/results/places365_sitB2_ft_disperse_lam025_layer2_10ep_cached_hflip/checkpoint_final.pt}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/results/eval_places365_sitB2_ft_disperse_lam025_layer2_10ep}"
TAG="${TAG:-places365_sitB2_ft_disperse_lam025_layer2_10ep_cfg15_50k}"
NUM_SAMPLES="${NUM_SAMPLES:-50000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
VAE_BATCH_SIZE="${VAE_BATCH_SIZE:-1}"
VAE_DTYPE="${VAE_DTYPE:-fp16}"
FORCE="${FORCE:-0}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

ARGS=(
  --config "${CONFIG}"
  --ckpt "${CKPT}"
  --out_root "${OUT_ROOT}"
  --tag "${TAG}"
  --num_samples "${NUM_SAMPLES}"
  --batch_size "${BATCH_SIZE}"
  --vae_batch_size "${VAE_BATCH_SIZE}"
  --vae_dtype "${VAE_DTYPE}"
  --seed 42
  --cfg_scale 1.5
  --num_steps 250
  --label_mode random
  --official_time
  --forward_time
  --cfg_channels 3
  --skip_fid
  --adm_eval_hint
)

if [ "${FORCE}" = "1" ]; then
  ARGS+=(--force)
fi

python -u scripts/disploss_official_sit/sample_official_sit_npz.py "${ARGS[@]}"
