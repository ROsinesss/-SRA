#!/bin/bash
#SBATCH --job-name=eval_disp_b2
#SBATCH -p dgx
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=48:00:00

set -euo pipefail

PROJECT_ROOT="/path/to/mcr2diff_project"
CONFIG="${CONFIG:-scripts/disploss_official_sit/configs/imagenet256_sitB2_official_eval.yaml}"
CKPT="${CKPT:-pretrained/disploss_checkpoints/sit_b2_disploss.pt}"
OUT_ROOT="${OUT_ROOT:-results/eval_disploss_official_sit_b2}"
TAG="${TAG:-official_sit_b2_smoke_1k}"
NUM_SAMPLES="${NUM_SAMPLES:-1000}"
BATCH_SIZE="${BATCH_SIZE:-16}"
VAE_BATCH_SIZE="${VAE_BATCH_SIZE:-2}"
SEED="${SEED:-42}"
CFG_SCALE="${CFG_SCALE:-1.5}"
NUM_STEPS="${NUM_STEPS:-250}"
FORCE="${FORCE:-0}"

source activate mcr2diff
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "[path] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[eval] CONFIG=${CONFIG}"
echo "[eval] CKPT=${CKPT}"
echo "[eval] OUT_ROOT=${OUT_ROOT}"
echo "[eval] TAG=${TAG}"
echo "[eval] NUM_SAMPLES=${NUM_SAMPLES}"
echo "[eval] BATCH_SIZE=${BATCH_SIZE}"
echo "[eval] VAE_BATCH_SIZE=${VAE_BATCH_SIZE}"
echo "[eval] CFG_SCALE=${CFG_SCALE}"
echo "[eval] NUM_STEPS=${NUM_STEPS}"

if [ "${FORCE}" = "1" ]; then
  python -u scripts/disploss_official_sit/sample_official_sit_npz.py \
    --config "${CONFIG}" \
    --ckpt "${CKPT}" \
    --out_root "${OUT_ROOT}" \
    --tag "${TAG}" \
    --num_samples "${NUM_SAMPLES}" \
    --batch_size "${BATCH_SIZE}" \
    --vae_batch_size "${VAE_BATCH_SIZE}" \
    --seed "${SEED}" \
    --cfg_scale "${CFG_SCALE}" \
    --num_steps "${NUM_STEPS}" \
    --official_time \
    --skip_fid \
    --adm_eval_hint \
    --force
else
  python -u scripts/disploss_official_sit/sample_official_sit_npz.py \
    --config "${CONFIG}" \
    --ckpt "${CKPT}" \
    --out_root "${OUT_ROOT}" \
    --tag "${TAG}" \
    --num_samples "${NUM_SAMPLES}" \
    --batch_size "${BATCH_SIZE}" \
    --vae_batch_size "${VAE_BATCH_SIZE}" \
    --seed "${SEED}" \
    --cfg_scale "${CFG_SCALE}" \
    --num_steps "${NUM_STEPS}" \
    --official_time \
    --skip_fid \
    --adm_eval_hint
fi

python -u scripts/disploss_official_sit/check_adm_reference_batch.py \
  --npz "${OUT_ROOT}/samples_${TAG}.npz" \
  --expect_samples
