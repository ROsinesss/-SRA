#!/bin/bash
#SBATCH --job-name=enc_in50_ofc
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=24:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
IMAGE_DIR="${IMAGE_DIR:-${PROJECT_ROOT}/data/imagenet50_real}"
LATENT_DIR="${LATENT_DIR:-${PROJECT_ROOT}/data/imagenet_latents_50}"
VAE_PATH="${PROJECT_ROOT}/pretrained/sd-vae-ft-ema"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "[path] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[path] IMAGE_DIR=${IMAGE_DIR}"
echo "[path] LATENT_DIR=${LATENT_DIR}"
echo "[path] VAE_PATH=${VAE_PATH}"

test -d "${IMAGE_DIR}"
python -u scripts/preflight_bnu_runtime.py --vae_model "${VAE_PATH}"

if [[ -f "${LATENT_DIR}/latents.npy" && -f "${LATENT_DIR}/labels.npy" ]]; then
  echo "[skip] cached latents already exist under ${LATENT_DIR}"
else
  python -u scripts/encode_imagenet.py \
    --imagenet_dir "${IMAGE_DIR}" \
    --output_dir "${LATENT_DIR}" \
    --vae_model "${VAE_PATH}" \
    --batch_size 64 \
    --num_workers 4 \
    --use_fp16
fi
