#!/bin/bash
#SBATCH --job-name=disp_single
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=96:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
EXP_ROOT="${PROJECT_ROOT}/scripts/disploss_paper_repro"
RESULT_ROOT="${PROJECT_ROOT}/results/disploss_paper_repro"
EVAL_ROOT="${PROJECT_ROOT}/results/eval_disploss_paper_repro"
VAE_PATH="${PROJECT_ROOT}/pretrained/sd-vae-ft-ema"
REF_DIR="${PROJECT_ROOT}/data/imagenet50_real"
LATENT_DIR="${PROJECT_ROOT}/data/imagenet_latents_50"

RUN_NAME="${RUN_NAME:-disploss_lam025_long}"
NUM_EVAL_SAMPLES="${NUM_EVAL_SAMPLES:-10000}"

case "${RUN_NAME}" in
  baseline)
    CONFIG="${EXP_ROOT}/configs/in50_latent_sitB2_baseline_80.yaml"
    TAG="in50_sitB2_baseline_80"
    ;;
  disploss_lam025)
    CONFIG="${EXP_ROOT}/configs/in50_latent_sitB2_disploss_flatten_l2_lam025_80.yaml"
    TAG="in50_sitB2_disploss_flatten_l2_lam025_80"
    ;;
  baseline_long)
    CONFIG="${EXP_ROOT}/configs/in50_latent_sitB2_baseline_400.yaml"
    TAG="in50_sitB2_baseline_400"
    ;;
  disploss_lam025_long)
    CONFIG="${EXP_ROOT}/configs/in50_latent_sitB2_disploss_flatten_l2_lam025_400.yaml"
    TAG="in50_sitB2_disploss_flatten_l2_lam025_400"
    ;;
  disploss_lam05)
    CONFIG="${EXP_ROOT}/configs/in50_latent_sitB2_disploss_flatten_l2_lam05_80.yaml"
    TAG="in50_sitB2_disploss_flatten_l2_lam05_80"
    ;;
  *)
    echo "[error] unknown RUN_NAME=${RUN_NAME}"
    echo "        valid: baseline, disploss_lam025, baseline_long, disploss_lam025_long, disploss_lam05"
    exit 2
    ;;
esac

OUTPUT_DIR="${RESULT_ROOT}/${RUN_NAME}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

mkdir -p "${OUTPUT_DIR}" "${EVAL_ROOT}" "${PROJECT_ROOT}/results/logs"

echo "[run] RUN_NAME=${RUN_NAME}"
echo "[run] CONFIG=${CONFIG}"
echo "[run] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[run] TAG=${TAG}"
echo "[run] NUM_EVAL_SAMPLES=${NUM_EVAL_SAMPLES}"
echo "[path] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[path] LATENT_DIR=${LATENT_DIR}"
echo "[path] REF_DIR=${REF_DIR}"
echo "[path] VAE_PATH=${VAE_PATH}"
echo "[path] EVAL_ROOT=${EVAL_ROOT}"

test -f "${CONFIG}"
test -f "${LATENT_DIR}/latents.npy"
test -f "${LATENT_DIR}/labels.npy"
test -d "${REF_DIR}"
test -d "${VAE_PATH}"

python -u scripts/preflight_bnu_runtime.py --vae_model "${VAE_PATH}"

if [ -f "${OUTPUT_DIR}/checkpoint_final.pt" ]; then
  echo "[train] checkpoint_final.pt exists, skip training: ${OUTPUT_DIR}"
else
  python -u train.py \
    --config "${CONFIG}" \
    --output_dir "${OUTPUT_DIR}" \
    --no_wandb
fi

python -u scripts/disploss_paper_repro/sample_adm_npz.py \
  --config "${CONFIG}" \
  --ckpt "${OUTPUT_DIR}/checkpoint_final.pt" \
  --out_root "${EVAL_ROOT}" \
  --tag "${TAG}" \
  --ref_dir "${REF_DIR}" \
  --num_samples "${NUM_EVAL_SAMPLES}" \
  --batch_size 128 \
  --vae_batch_size 8 \
  --label_mode random \
  --adm_eval_hint
