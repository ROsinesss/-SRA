#!/bin/bash
#SBATCH --job-name=pl365_main_eval50k
#SBATCH -p dgx
#SBATCH -o slurm-%A_%a.out
#SBATCH -e slurm-%A_%a.err
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --time=72:00:00
#SBATCH --array=0-5%2

set -euo pipefail

fail() {
  echo "[error] $*" >&2
  exit 2 
}

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
CONFIG="${CONFIG:-${PROJECT_ROOT}/scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml}"
REF_NPZ="${REF_NPZ:-${PROJECT_ROOT}/data/adm/places365_val256_adm_reference.npz}"
INCEPTION_GRAPH="${INCEPTION_GRAPH:-${PROJECT_ROOT}/data/adm/classify_image_graph_def.pb}"
SAMPLE_SEED="${SAMPLE_SEED:-42}"
NUM_SAMPLES="${NUM_SAMPLES:-50000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
VAE_BATCH_SIZE="${VAE_BATCH_SIZE:-1}"
VAE_DTYPE="${VAE_DTYPE:-fp16}"
FID_BATCH_SIZE="${FID_BATCH_SIZE:-1}"

TASK_ID="${SLURM_ARRAY_TASK_ID:-}"
case "${TASK_ID}" in
  0) TRAIN_SEED=1; RUN_KEY="places365_main_baseline_seed1" ;;
  1) TRAIN_SEED=2; RUN_KEY="places365_main_baseline_seed2" ;;
  2) TRAIN_SEED=1; RUN_KEY="places365_main_mcrr_lam001_seed1" ;;
  3) TRAIN_SEED=2; RUN_KEY="places365_main_mcrr_lam001_seed2" ;;
  4) TRAIN_SEED=1; RUN_KEY="places365_main_mcrr_lam003_seed1" ;;
  5) TRAIN_SEED=2; RUN_KEY="places365_main_mcrr_lam003_seed2" ;;
  *) fail "SLURM_ARRAY_TASK_ID must be in 0..5; got '${TASK_ID}'" ;;
esac

EXP_DIR="${PROJECT_ROOT}/results/${RUN_KEY}"
CKPT="${EXP_DIR}/checkpoint_final.pt"
OUT_ROOT="${PROJECT_ROOT}/results/eval_${RUN_KEY}"
TAG="${RUN_KEY}_cfg15_50k_sampseed${SAMPLE_SEED}"
SAMPLE_NPZ="${OUT_ROOT}/samples_${TAG}.npz"
OUT_JSON="${SAMPLE_NPZ%.npz}.places365_val_adm_metrics.json"

[ -f "${CKPT}" ] || fail "final checkpoint not found: ${CKPT}"
[ -f "${CONFIG}" ] || fail "sampling config not found: ${CONFIG}"
[ -f "${REF_NPZ}" ] || fail "Places365 ADM reference not found: ${REF_NPZ}"
[ -f "${INCEPTION_GRAPH}" ] || fail "Inception graph not found: ${INCEPTION_GRAPH}"

source activate mcr2diff
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
if [ -f "${CONDA_PREFIX}/lib/libstdc++.so.6" ]; then
  export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED="${SAMPLE_SEED}"

echo "[array] job=${SLURM_ARRAY_JOB_ID:-unknown} task=${TASK_ID}"
echo "[eval] key=${RUN_KEY} train_seed=${TRAIN_SEED} sample_seed=${SAMPLE_SEED}"
echo "[eval] checkpoint=${CKPT}"

if [ -f "${SAMPLE_NPZ}" ]; then
  echo "[skip] final 50K sample already exists: ${SAMPLE_NPZ}"
else
  python -u scripts/disploss_official_sit/sample_official_sit_npz.py \
    --config "${CONFIG}" \
    --ckpt "${CKPT}" \
    --out_root "${OUT_ROOT}" \
    --tag "${TAG}" \
    --num_samples "${NUM_SAMPLES}" \
    --batch_size "${BATCH_SIZE}" \
    --vae_batch_size "${VAE_BATCH_SIZE}" \
    --vae_dtype "${VAE_DTYPE}" \
    --seed "${SAMPLE_SEED}" \
    --cfg_scale 1.5 \
    --num_steps 250 \
    --label_mode random \
    --official_time \
    --forward_time \
    --cfg_channels 3 \
    --skip_fid \
    --adm_eval_hint
fi

[ -f "${SAMPLE_NPZ}" ] || fail "sampling completed without expected NPZ: ${SAMPLE_NPZ}"

if [ -f "${OUT_JSON}" ]; then
  echo "[skip] ADM metrics already exist: ${OUT_JSON}"
else
  python -u scripts/disploss_official_sit/eval_adm_fid_official.py \
    --sample_npz "${SAMPLE_NPZ}" \
    --ref_npz "${REF_NPZ}" \
    --inception_graph "${INCEPTION_GRAPH}" \
    --out_json "${OUT_JSON}" \
    --batch_size "${FID_BATCH_SIZE}"
fi

echo "[done] final 50K metrics: ${OUT_JSON}"
cat "${OUT_JSON}"
